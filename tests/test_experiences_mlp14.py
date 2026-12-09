"""Vérifications ciblées des variantes MLP et de la sélection progressive."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.testing import assert_allclose

from pharmasupply.pharmademand.experiences_gru13 import CLES, contexte, donnees_cas, mesures
from pharmasupply.pharmademand.experiences_mlp14 import (
    ARCHITECTURES,
    creer_mlp,
    entrainer,
    selectionner,
    vectoriser,
)
from pharmasupply.pharmademand.premiers_modeles import retour_boites

ROOT = Path(__file__).resolve().parents[1]


def test_architectures_et_selection_reguliere():
    for nom, cachees in ARCHITECTURES.items():
        modele = creer_mlp(287, nom)
        assert sum(isinstance(c, torch.nn.Linear) for c in modele) == len(cachees) + 1
        assert sum(isinstance(c, torch.nn.Dropout) for c in modele) == (2 if nom == "M4" else 0)
        assert modele(torch.zeros(2, 287)).shape == (2, 1)
    donnees = []
    for nom, valeurs in {"M1": [10, 10, 10], "M2": [1, 11, 11], "M3": [9, 9, 9], "M4": [9, 9, 20]}.items():
        for h, v in zip([1, 3, 6], valeurs):
            donnees.append({"architecture": nom, "horizon": h, "WAPE": v, "WAPE_moyen_classes": v,
                            "configuration": "essentielle", "fenetre": 12, "retard_medicam": 3, "parametres": 100})
    assert selectionner(donnees)[0] == "M3"


@pytest.fixture(scope="module")
def resultats():
    p = ROOT / "data/metadata/architectures_mlp14_export_courant.json"
    if not p.exists():
        pytest.skip("Exécuter le script 14")
    d = ROOT / json.loads(p.read_text(encoding="utf-8"))["dossier"]
    return d, pd.read_parquet(d / "index_essais.parquet")


def test_couverture_cohortes_et_metriques(resultats):
    d, index = resultats
    m = json.loads((d / "manifeste.json").read_text(encoding="utf-8"))
    assert index.reutilise.sum() == 36 and not m["test_utilise"]
    pilote = index.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3")
    assert len(pilote) == 12
    assert m["nouveaux_entrainements"] == (9 if m["architecture_retenue"] == "M1" else 42)
    assert index.loc[index.architecture.eq(m["architecture_retenue"])].shape[0] == 36
    predictions = pd.read_parquet(d / "previsions_validation.parquet")
    assert predictions.jeu.eq("validation").all()
    assert predictions.cible_mois.between("2022-05-01", "2023-04-01").all()
    scores = index.set_index(CLES + ["architecture"])
    for clef, table in predictions.groupby(CLES + ["architecture"]):
        assert table.sample_id.is_unique and table.atc3.nunique() == 16
        assert_allclose(mesures(table), scores.loc[clef, ["MAE", "RMSE", "WAPE"]].to_numpy(float), rtol=1e-12)
        assert_allclose(table.groupby("atc3").apply(mesures).WAPE.mean(), scores.loc[clef, "WAPE_moyen_classes"], rtol=1e-12)
    source13 = ROOT / json.loads((ROOT / "data/metadata/architectures_gru13_export_courant.json").read_text(encoding="utf-8"))["dossier"]
    gru = pd.read_parquet(source13 / "previsions_validation.parquet").query("seed == 42 and architecture in ['G3DR', 'C3G']")
    mlp = predictions.query("architecture == 'M1'")
    for clef, table in gru.groupby(CLES + ["architecture"]):
        reference = mlp.loc[(mlp[CLES] == pd.Series(dict(zip(CLES, clef[:-1])))).all(axis=1)]
        colonnes = ["sample_id", "atc3", "cible_mois", "observe_boites"]
        pd.testing.assert_frame_equal(table[colonnes].sort_values("sample_id").reset_index(drop=True),
            reference[colonnes].sort_values("sample_id").reset_index(drop=True), check_dtype=False)


def test_modeles_recharges_et_entrees_identiques(resultats):
    d, index = resultats
    torch.set_num_threads(2)
    lot = donnees_cas(str(ROOT), ("essentielle", 12, 1, 3))["validation"]
    x = vectoriser(lot)
    assert_allclose(x[:, :264], lot["X"].flatten(start_dim=1))
    assert_allclose(x[:, -2], lot["horizon"])
    predictions = pd.read_parquet(d / "previsions_validation.parquet")
    for ligne in index.query("configuration == 'essentielle' and fenetre == 12 and horizon == 1 and retard_medicam == 3").itertuples():
        fichier = Path(ligne.modele_original) if ligne.reutilise else Path(ligne.dossier) / "modele.pt"
        poids = torch.load(fichier, map_location="cpu", weights_only=True)
        modele = creer_mlp(287, ligne.architecture)
        modele.load_state_dict(poids["state_dict"])
        modele.eval()
        with torch.no_grad():
            z = modele(x).numpy().ravel()
        boites, _ = retour_boites(z, lot["atc3_id"].numpy(), contexte(str(ROOT))[0]["pretraitements"])
        attendu = predictions.loc[predictions.architecture.eq(ligne.architecture)
            & (predictions[CLES] == pd.Series(dict(zip(CLES, ("essentielle", 12, 1, 3))))).all(axis=1)]
        attendu = attendu.set_index("sample_id").loc[lot["sample_id"].numpy()]
        assert_allclose(boites, attendu.prediction_boites, rtol=3e-6, atol=1e-3)
        assert_allclose(np.mean((z - lot["y"].numpy().ravel()) ** 2), ligne.val_mse, rtol=2e-6)


def test_reprise_sans_nouvel_optimiseur(resultats, monkeypatch):
    _, index = resultats
    r = index.loc[~index.reutilise].iloc[0]
    p = Path(r.dossier)
    fiche = json.loads((p / "termine.json").read_text(encoding="utf-8"))
    date = (p / "modele.pt").stat().st_mtime_ns
    def interdit(*args, **kwargs):
        raise AssertionError("Aucun nouvel apprentissage attendu")
    monkeypatch.setattr(torch.optim, "Adam", interdit)
    assert entrainer(ROOT, p.parent.parent, tuple(r[c] for c in CLES), r.architecture, fiche["signature"]) == fiche
    assert (p / "modele.pt").stat().st_mtime_ns == date
