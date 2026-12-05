"""Vérifications hors notebook de la sélection et des GRU enregistrés."""

import ast
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.metrics import mean_absolute_error, mean_squared_error

from pharmasupply.pharmademand.gru_base import charger_references12
from pharmasupply.pharmademand.premiers_modeles import charger_cas, retour_boites

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def donnees12():
    pointeur = ROOT / "data/metadata/gru_base_export_courant.json"
    if not pointeur.exists():
        pytest.skip("Exécuter le notebook 12 pour produire les modèles d'intégration")
    sortie = ROOT / json.loads(pointeur.read_text(encoding="utf-8"))["dossier"]
    manifeste = json.loads((sortie / "manifeste_gru_base.json").read_text(encoding="utf-8"))
    references = charger_references12(ROOT)
    torch.set_num_threads(manifeste["reglages"]["threads_cpu"])
    notebook = json.loads((ROOT / "notebooks/12_entrainement_gru_base.ipynb").read_text(encoding="utf-8"))
    fonctions = {
        "__name__": "notebook12_test", "torch": torch, "nn": torch.nn,
        "np": np, "pd": pd, "copy": copy, "time": time,
        "TensorDataset": torch.utils.data.TensorDataset, "DataLoader": torch.utils.data.DataLoader,
        "mean_absolute_error": mean_absolute_error, "mean_squared_error": mean_squared_error,
        "reglages": manifeste["reglages"],
    }
    for cellule in notebook["cells"]:
        if cellule["cell_type"] == "code":
            definitions = [n for n in ast.parse("".join(cellule["source"])).body
                           if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            # Charger les définitions locales seules, sans exécuter l'entraînement.
            exec(compile(ast.Module(body=definitions, type_ignores=[]), "notebook12_definitions", "exec"), fonctions)  # noqa: S102
    return {
        "sortie": sortie, "manifeste": manifeste, "references": references,
        "fonctions": fonctions, "architecture": pd.read_parquet(sortie / "comparaison_architectures.parquet"),
        "modeles": pd.read_parquet(sortie / "index_modeles.parquet"),
        "candidats": pd.read_parquet(sortie / "index_architectures.parquet"),
        "previsions": pd.read_parquet(sortie / "previsions_gru_validation.parquet"),
        "pilotes": pd.read_parquet(sortie / "previsions_architectures.parquet"),
        "metriques": pd.read_parquet(sortie / "metriques_comparaison.parquet"),
        "classes": pd.read_parquet(sortie / "metriques_par_atc3.parquet"),
        "lots": pd.read_parquet(references["dossier"] / "index_sequences.parquet"),
        "meta": pd.read_parquet(references["dossier"] / "metadonnees_fenetres.parquet"),
    }


def test_trois_architectures_reelles_et_choix_selon_wape(donnees12):
    d = donnees12
    a = d["architecture"]
    assert set(a.hidden_size) == {16, 32, 64}
    assert a.set_index("hidden_size").parametres.to_dict() == {16: 1960, 32: 5432, 64: 16984}
    meilleur = a.sort_values(["WAPE", "parametres", "secondes"]).iloc[0]
    assert int(meilleur.hidden_size) == d["manifeste"]["hidden_size_retenu"]
    assert len(d["modeles"]) == 36
    assert d["modeles"].hidden_size.eq(meilleur.hidden_size).all()
    uniques = set(d["modeles"].fichier) | set(d["candidats"].fichier)
    assert len(uniques) == 38 and d["manifeste"]["pilote_reutilise"]
    choix = d["modeles"].query("configuration == 'essentielle' and fenetre == 12 and horizon == 1 and retard_medicam == 3").iloc[0]
    assert choix.fichier == d["candidats"].set_index("hidden_size").loc[meilleur.hidden_size, "fichier"]
    for taille, table in d["pilotes"].groupby("hidden_size"):
        erreurs = table.observe_boites.to_numpy() - table.prediction_boites.to_numpy()
        wape = 100 * np.abs(erreurs).sum() / table.observe_boites.sum()
        assert_allclose(a.set_index("hidden_size").loc[taille, "WAPE"], wape, rtol=1e-12)
        assert len(table) == 192 and table.sample_id.is_unique


def test_cohortes_et_publications_sans_test(donnees12):
    d = donnees12
    p = d["previsions"]
    assert len(p) == 5568 and not p.duplicated(["cas_id", "sample_id"]).any()
    assert p.jeu.eq("validation").all()
    assert p.cible_mois.between("2022-05-01", "2023-04-01").all()
    assert p.origine.ge(pd.Timestamp(d["manifeste"]["gel_train_conventionnel"])).all()
    assert p.available_at_cible_scenario.le(pd.Timestamp(d["manifeste"]["gel_validation_conventionnel"])).all()
    colonnes = ["cas_id", "sample_id", "atc3", "cible_mois", "observe_boites"]
    attendu = d["references"]["previsions11"][colonnes].drop_duplicates().sort_values(["cas_id", "sample_id"])
    observe = p[colonnes].sort_values(["cas_id", "sample_id"])
    assert_array_equal(observe.to_numpy(), attendu.to_numpy())
    m = d["manifeste"]
    assert not m["test_charge"] and not m["test_evalue"]
    assert not m["modeles11_reentraines"] and not m["pretraitements_reajustes"]
    assert not m["gru_consolide_developpe"] and not m["pharmasentinel_developpe"] and not m["chronos_entraine"]
    for modele in m["modeles_retenus"] + m["architectures"]:
        assert set(modele["fichiers_entree"]) == {"train", "validation"}
        assert all("test_" not in r["chemin"] for r in modele["fichiers_entree"].values())
        assert pd.Timestamp(modele["cibles_train"][1]) <= pd.Timestamp("2021-12-01")


def test_dataloader_conserve_mois_masques_et_meme_melange(donnees12):
    d = donnees12
    cas = d["modeles"].iloc[0]
    donnees = charger_cas(d["references"]["dossier"], d["lots"], d["meta"], cas)
    loader = d["fonctions"]["creer_loader"]
    premier = next(iter(loader(donnees["train"], melanger=True)))
    second = next(iter(loader(donnees["train"], melanger=True)))
    for a, b in zip(premier, second):
        assert_array_equal(a.numpy(), b.numpy())
    lot = donnees["validation"]
    sequences = torch.cat([batch[0] for batch in loader(lot)])
    assert_array_equal(sequences.numpy(), lot["X"].numpy())
    valeurs = lot["mask_missing_original"].shape[-1]
    masque = lot["mask_missing_original"] | lot["mask_unavailable"]
    assert_array_equal(sequences[:, :, valeurs:].numpy(), masque.numpy().astype(np.float32))
    assert not sequences[:, :, 0][lot["mask_unavailable"][:, :, 0]].any()


def test_tous_gru_recharges_et_poids_early_stopping(donnees12):
    d = donnees12
    classe, loader, predire = [d["fonctions"][k] for k in ["GRUBase", "creer_loader", "predire_gru"]]
    uniques = pd.concat([d["modeles"], d["candidats"]]).drop_duplicates("fichier")
    for cas in uniques.itertuples():
        checkpoint = torch.load(d["sortie"] / cas.fichier, map_location="cpu", weights_only=True)
        modele = classe(checkpoint["input_size"], checkpoint["hidden_size"])
        modele.load_state_dict(checkpoint["state_dict"])
        assert modele.gru.batch_first and modele.gru.num_layers == 1 and not modele.gru.bidirectional
        assert modele.sortie.in_features == checkpoint["hidden_size"] + 23
        assert modele.sortie.out_features == 1
        donnees = charger_cas(d["references"]["dossier"], d["lots"], d["meta"], cas)
        lot = donnees["validation"]
        assert modele.gru.input_size == lot["X"].shape[-1]
        normalise = predire(modele, loader(lot))
        boites, brutes = retour_boites(normalise, lot["atc3_id"].numpy(), d["references"]["pretraitements"])
        source = d["pilotes"] if cas.role == "comparaison_architectures" else d["previsions"]
        attendu = source.loc[source.modele_id.eq(cas.modele_id)].set_index("sample_id").loc[lot["sample_id"].numpy()]
        assert_allclose(boites, attendu.prediction_boites.to_numpy(), rtol=2e-6, atol=1e-3)
        assert_allclose(brutes, attendu.prediction_brute_boites.to_numpy(), rtol=2e-6, atol=1e-3)
        assert_array_equal(lot["y_boites"].numpy().ravel(), attendu.observe_boites.to_numpy())
        historique = pd.read_parquet(d["sortie"] / "apprentissages" / (cas.modele_id + ".parquet"))
        assert checkpoint["meilleure_epoque"] == historique.loc[historique.val_mse.idxmin(), "epoque"]
        assert 1 <= cas.epoque_retenue <= cas.epochs_effectuees <= 100
        assert_allclose(np.mean((normalise - lot["y"].numpy().ravel()) ** 2), historique.val_mse.min(), rtol=2e-6)
        assert (d["sortie"] / "apprentissages" / (cas.modele_id + ".png")).exists()


def test_metriques_et_gains_par_classe_sans_melanger_scenarios(donnees12):
    d = donnees12
    clefs = ["configuration", "fenetre", "horizon", "retard_medicam"]
    for table, groupes in [(d["metriques"], clefs + ["modele"]),
                           (d["classes"], clefs + ["modele", "atc3"])]:
        scores = table.set_index(groupes)
        gru = d["previsions"].assign(modele="GRU")
        for clef, observations in gru.groupby(groupes):
            ligne = scores.loc[clef]
            erreurs = observations.observe_boites.to_numpy() - observations.prediction_boites.to_numpy()
            assert_allclose(ligne.MAE, np.abs(erreurs).mean(), rtol=1e-12)
            assert_allclose(ligne.RMSE, np.sqrt(np.square(erreurs).mean()), rtol=1e-12)
            assert_allclose(ligne.WAPE, 100 * np.abs(erreurs).sum() / observations.observe_boites.sum(), rtol=1e-12)
        if "atc3" not in groupes:
            source11 = pd.read_parquet(d["references"]["source11"] / "metriques_globales.parquet").set_index(groupes)
            autres = table.loc[~table.modele.eq("GRU")].set_index(groupes).sort_index()
            assert_allclose(autres[["MAE", "RMSE", "WAPE"]], source11.loc[autres.index, ["MAE", "RMSE", "WAPE"]], rtol=1e-12)
    for fichier, n in [("gains_par_cas.parquet", 108), ("gains_par_atc3.parquet", 1728)]:
        gains = pd.read_parquet(d["sortie"] / fichier)
        assert len(gains) == n
        assert_allclose(gains.gain_WAPE_points, gains.WAPE_reference - gains.WAPE_GRU, rtol=1e-12, atol=1e-12)
    assert d["metriques"].groupby("horizon").mois_cibles.first().to_dict() == {1: 12., 3: 10., 6: 7.}
