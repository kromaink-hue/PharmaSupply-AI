"""Cohérence des entrées, du résiduel saisonnier et des expériences 15."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.testing import assert_allclose

from pharmasupply.pharmademand.experiences_gru13 import ArchitectureGRU, contexte, donnees_cas
from pharmasupply.pharmademand.optimisation_gru15 import (
    BASE,
    GRUOptimise,
    baseline_saisonniere,
    charger_lots,
    entrainer,
    lire_sources,
    predire,
    selectionner,
)
from pharmasupply.pharmademand.premiers_modeles import retour_boites

ROOT = Path(__file__).resolve().parents[1]


def test_architecture_identique_et_embedding():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    reference = ArchitectureGRU(22, "G3DR").eval()
    torch.manual_seed(42)
    nouveau = GRUOptimise(22, BASE).eval()
    for k, v in reference.state_dict().items():
        assert torch.equal(v, nouveau.state_dict()[k])
    entrees = (torch.zeros(4, 12, 22), torch.zeros(4, 5), torch.arange(4), torch.zeros(4, 2))
    assert torch.equal(reference(*entrees), nouveau(*entrees))
    embedding = GRUOptimise(22, BASE | {"embedding": 4, "dropout": .1})
    assert embedding(*entrees).shape == (4, 1)
    assert embedding.gru.dropout == .1 and embedding.embedding.weight.shape == (16, 4)


def test_ablation_conserve_masques_et_cohortes():
    d, lots, noms = charger_lots(ROOT, ("essentielle", 12, 1, 3), BASE | {"familles": "sentinelles"}, 42)
    tenseurs = lots["train"].dataset.tensors
    assert len(noms) == 16
    assert torch.equal(tenseurs[0][:, :, :8], d["train"]["X"][:, :, :8])
    assert torch.equal(tenseurs[0][:, :, 8:], d["train"]["X"][:, :, 11:19])
    assert torch.equal(tenseurs[1], d["train"]["future_calendar"])
    assert torch.equal(tenseurs[4], d["train"]["y"])


def test_residuel_echelles_et_disponibilite():
    for h in [1, 3, 6]:
        d = donnees_cas(str(ROOT), ("essentielle", 12, h, 3))
        b = baseline_saisonniere(d["validation"], d["meta_validation"]).numpy().ravel()
        ids = d["validation"]["atc3_id"].numpy()
        pre = contexte(str(ROOT))[0]["pretraitements"]
        valeurs, _ = retour_boites(b, ids, pre)
        ancien = pd.read_parquet(lire_sources(ROOT)[11] / "previsions_validation.parquet")
        ancien = ancien.query("modele == 'Naïf saisonnier' and configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3")
        reference = ancien.set_index("sample_id").loc[d["validation"]["sample_id"].numpy()]
        assert_allclose(valeurs, reference.prediction_boites, rtol=2e-6)
        delta = np.full(len(ids), .1)
        _, finale = retour_boites(b + delta, ids, pre)
        echelles = {v: pre["scalers_y_par_atc3"][k].scale_[0] for k, v in pre["atc3_id"].items()}
        assert_allclose(finale - valeurs, (valeurs + 1) * np.expm1(delta * np.array([echelles[i] for i in ids])), rtol=1e-10)
    faux = {k: v.clone() for k, v in d["validation"].items()}
    faux["mask_unavailable"][:, 5, 0] = True
    with pytest.raises(ValueError):
        baseline_saisonniere(faux, d["meta_validation"])


def test_selection_sur_plusieurs_horizons():
    exemples = []
    for nom, scores in {"P0": [10, 10, 10], "isolé": [1, 11, 11], "régulier": [9, 9, 9]}.items():
        for h, s in zip([1, 3, 6], scores):
            exemples.append({"essai": nom, "configuration": "essentielle", "fenetre": 12, "retard_medicam": 3,
                "seed": 42, "horizon": h, "WAPE": s, "WAPE_moyen_classes": s, "secondes": 1})
    assert selectionner(exemples)[0] == "régulier"
    assert selectionner(exemples, ["P0", "isolé"])[0] == "P0"


@pytest.fixture(scope="module")
def resultats15():
    p = ROOT / "data/metadata/optimisation_gru15_export_courant.json"
    if not p.exists():
        pytest.skip("Les expériences 15 ne sont pas terminées")
    dossier = ROOT / json.loads(p.read_text(encoding="utf-8"))["dossier"]
    return dossier, pd.read_parquet(dossier / "index_essais.parquet")


def test_metriques_et_cohortes_identiques(resultats15):
    from pharmasupply.pharmademand.experiences_gru13 import CLES, mesures
    dossier, index = resultats15
    p = pd.read_parquet(dossier / "previsions_validation.parquet")
    assert p.jeu.eq("validation").all() and p.cible_mois.between("2022-05-01", "2023-04-01").all()
    anciennes = pd.read_parquet(lire_sources(ROOT)[11] / "previsions_validation.parquet").query("modele == 'MLP'")
    scores = index.set_index(CLES + ["essai", "seed"])
    for clef, table in p.groupby(CLES + ["essai", "seed"]):
        reference = anciennes.loc[(anciennes[CLES] == pd.Series(dict(zip(CLES, clef[:4])))).all(axis=1)]
        colonnes = ["sample_id", "atc3", "cible_mois", "observe_boites"]
        pd.testing.assert_frame_equal(table[colonnes].sort_values("sample_id").reset_index(drop=True),
            reference[colonnes].sort_values("sample_id").reset_index(drop=True), check_dtype=False)
        assert_allclose(mesures(table), scores.loc[clef, ["MAE", "RMSE", "WAPE"]].to_numpy(float), rtol=1e-12)
        assert_allclose(table.groupby("atc3").apply(mesures).WAPE.mean(), scores.loc[clef, "WAPE_moyen_classes"], rtol=1e-12)
    m = json.loads((dossier / "manifeste.json").read_text(encoding="utf-8"))
    assert not m["test_utilise"] and not m["scalers_reajustes"]
    assert index.loc[index.essai.eq(m["reglage_retenu"]) & index.seed.eq(42)].shape[0] == 36
    assert pd.read_parquet(dossier / "stabilite.parquet").graines.eq(3).all()


def test_modeles_recharges_et_reprise(resultats15, monkeypatch):
    dossier, index = resultats15
    predictions = pd.read_parquet(dossier / "previsions_validation.parquet")
    for r in index.query("reutilise == False and horizon == 1 and seed == 42").drop_duplicates("essai").itertuples():
        poids = torch.load(Path(r.dossier) / "modele.pt", map_location="cpu", weights_only=True)
        d, lots, noms = charger_lots(ROOT, (r.configuration, r.fenetre, r.horizon, r.retard_medicam), poids["spec"], r.seed)
        modele = GRUOptimise(len(noms), poids["spec"])
        modele.load_state_dict(poids["state_dict"])
        z = predire(modele, lots["validation"])
        boites, _ = retour_boites(z, d["validation"]["atc3_id"].numpy(), contexte(str(ROOT))[0]["pretraitements"])
        attendu = predictions.query("essai == @r.essai and configuration == @r.configuration and fenetre == @r.fenetre and horizon == 1 and retard_medicam == @r.retard_medicam and seed == 42")
        attendu = attendu.set_index("sample_id").loc[d["validation"]["sample_id"].numpy()]
        assert_allclose(boites, attendu.prediction_boites, rtol=1e-12)
        assert_allclose(np.mean((z - d["validation"]["y"].numpy().ravel()) ** 2), r.val_mse, rtol=1e-7)
    r = index.query("reutilise == False").iloc[0]
    p = Path(r.dossier)
    fiche = json.loads((p / "termine.json").read_text(encoding="utf-8"))
    date = (p / "modele.pt").stat().st_mtime_ns
    def interdit(*args, **kwargs):
        raise AssertionError("Aucun nouvel entraînement attendu")
    monkeypatch.setattr(torch.optim, "Adam", interdit)
    assert entrainer(str(ROOT), str(dossier), (r.configuration, r.fenetre, r.horizon, r.retard_medicam),
        r.essai, fiche["spec"], int(r.seed), fiche["signature"]) == fiche
    assert (p / "modele.pt").stat().st_mtime_ns == date
