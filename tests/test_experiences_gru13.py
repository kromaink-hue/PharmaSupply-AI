"""Cohérence des variantes, des reprises et des résultats du notebook 13."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from numpy.testing import assert_allclose

from pharmasupply.pharmademand.experiences_gru13 import (
    ARCHITECTURES,
    CLES,
    ArchitectureGRU,
    contexte,
    donnees_cas,
    entrainer,
    loader,
    mesures,
    predire,
)
from pharmasupply.pharmademand.premiers_modeles import retour_boites

ROOT = Path(__file__).resolve().parents[1]


def test_variantes_et_convolution_causale():
    torch.set_num_threads(1)
    assert len(ARCHITECTURES) == 8
    for canaux in [22, 34]:
        x = torch.randn(2, 12, canaux)
        for nom, spec in ARCHITECTURES.items():
            modele = ArchitectureGRU(canaux, nom).eval()
            assert modele.gru.num_layers == spec["couches"]
            assert modele.gru.hidden_size == 64 and modele.gru.dropout == spec["dropout"]
            assert modele(x, torch.zeros(2, 5), torch.tensor([0, 14]), torch.ones(2, 2)).shape == (2, 1)
        modele = ArchitectureGRU(canaux, "C3G")
        modifie = x.clone()
        modifie[:, 6:] += 1000
        avant = modele.conv(torch.nn.functional.pad(x.transpose(1, 2), (2, 0)))
        apres = modele.conv(torch.nn.functional.pad(modifie.transpose(1, 2), (2, 0)))
        assert_allclose(avant[:, :, :6].detach(), apres[:, :, :6].detach(), rtol=0, atol=0)


@pytest.fixture(scope="module")
def resultats13():
    p = ROOT / "data/metadata/architectures_gru13_export_courant.json"
    if not p.exists():
        pytest.skip("Les trois phases ne sont pas encore terminées")
    d = ROOT / json.loads(p.read_text(encoding="utf-8"))["dossier"]
    return d, pd.read_parquet(d / "index_essais.parquet")


def test_couverture_des_phases_et_stabilite(resultats13):
    d, index = resultats13
    finalistes = json.loads((d / "finalistes.json").read_text(encoding="utf-8"))["architectures"]
    assert len(finalistes) == 3
    phase1 = index.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 and seed == 42")
    assert len(phase1) == 24 and phase1.groupby("architecture").horizon.nunique().eq(3).all()
    assert index.query("seed == 42 and architecture in @finalistes").groupby("architecture").size().eq(36).all()
    stable = pd.read_parquet(d / "stabilite_synthese.parquet")
    assert stable.graines.eq(3).all()
    assert not index.duplicated(CLES + ["architecture", "seed"]).any()
    assert index.reutilise.sum() == 36
    assert index.epochs_effectuees.le(100).all()


def test_metriques_exactes_et_cohortes(resultats13):
    d, index = resultats13
    predictions = pd.read_parquet(d / "previsions_validation.parquet")
    assert predictions.jeu.eq("validation").all()
    assert predictions.cible_mois.between("2022-05-01", "2023-04-01").all()
    index = index.set_index(CLES + ["architecture", "seed"])
    for clef, table in predictions.groupby(CLES + ["architecture", "seed"]):
        assert table.sample_id.is_unique and table.atc3.nunique() == 16
        scores = mesures(table)
        assert_allclose(scores.to_numpy(), index.loc[clef, ["MAE", "RMSE", "WAPE"]].to_numpy(float), rtol=1e-12)
        macro = table.groupby("atc3").apply(mesures).WAPE.mean()
        assert_allclose(macro, index.loc[clef, "WAPE_moyen_classes"], rtol=1e-12)
    for _, groupe in predictions.groupby(CLES):
        listes = groupe.groupby(["architecture", "seed"]).sample_id.apply(lambda s: frozenset(s))
        assert len(set(listes)) == 1


def test_reprise_sans_reentrainement(resultats13, monkeypatch):
    _, index = resultats13
    ligne = index.loc[~index.reutilise].iloc[0]
    dossier = Path(ligne.dossier)
    fiche = json.loads((dossier / "termine.json").read_text(encoding="utf-8"))
    date = (dossier / "modele.pt").stat().st_mtime_ns
    def interdit(*args, **kwargs):
        raise AssertionError("La reprise ne doit pas reconstruire l'optimiseur")
    monkeypatch.setattr(torch.optim, "Adam", interdit)
    resultat = entrainer(str(ROOT), str(dossier.parent.parent), tuple(ligne[c] for c in CLES),
                         ligne.architecture, int(ligne.seed), fiche["signature"])
    assert resultat == fiche and (dossier / "modele.pt").stat().st_mtime_ns == date


def test_poids_sauvegardes_reproduisent_les_previsions(resultats13):
    d, index = resultats13
    valeurs = ("essentielle", 12, 1, 3)
    lot = donnees_cas(str(ROOT), valeurs)["validation"]
    previsions = pd.read_parquet(d / "previsions_validation.parquet")
    selection = index.query("configuration == 'essentielle' and fenetre == 12 and horizon == 1 and retard_medicam == 3 and seed == 42")
    for ligne in selection.itertuples():
        fichier = Path(ligne.modele_original) if ligne.reutilise else Path(ligne.dossier) / "modele.pt"
        poids = torch.load(fichier, map_location="cpu", weights_only=True)
        modele = ArchitectureGRU(poids["input_size"], ligne.architecture)
        modele.load_state_dict(poids["state_dict"])
        prediction = predire(modele, loader(lot, 42))
        boites, _ = retour_boites(prediction, lot["atc3_id"].numpy(), contexte(str(ROOT))[0]["pretraitements"])
        attendu = previsions.loc[
            previsions.architecture.eq(ligne.architecture) & previsions.seed.eq(42)
            & (previsions[CLES] == pd.Series(dict(zip(CLES, valeurs)))).all(axis=1)
        ].set_index("sample_id").loc[lot["sample_id"].numpy()]
        assert_allclose(boites, attendu.prediction_boites.to_numpy(), rtol=2e-6, atol=1e-3)
        assert_allclose(((prediction - lot["y"].numpy().ravel()) ** 2).mean(), ligne.val_mse, rtol=2e-6)
