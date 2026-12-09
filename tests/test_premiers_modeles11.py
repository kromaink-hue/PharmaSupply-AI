"""Vérifications discrètes des comparaisons et des modèles du notebook 11."""

import ast
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits

from pharmasupply.pharmademand.notebook10 import charger_preparation10
from pharmasupply.pharmademand.premiers_modeles import charger_cas, retour_boites

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def donnees11():
    pointeur = ROOT / "data/metadata/premiers_modeles_export_courant.json"
    if not pointeur.exists():
        pytest.skip("Exécuter le notebook 11 pour produire les résultats d'intégration")
    sortie = ROOT / json.loads(pointeur.read_text(encoding="utf-8"))["dossier"]
    manifeste = json.loads((sortie / "manifeste_modeles.json").read_text(encoding="utf-8"))
    entree = ROOT / manifeste["source10"]
    preparation = charger_preparation10(ROOT)
    notebook = json.loads((ROOT / "notebooks/11_premiers_modeles_prevision.ipynb").read_text(encoding="utf-8"))
    # Charger les fonctions pédagogiques seules, sans relancer l'apprentissage.
    fonctions = {
        "np": np, "pd": pd, "torch": torch, "nn": torch.nn, "copy": copy,
        "Ridge": Ridge, "threadpool_limits": threadpool_limits,
        "mean_absolute_error": mean_absolute_error, "mean_squared_error": mean_squared_error,
        "reglages": manifeste["reglages"],
    }
    for cellule in notebook["cells"]:
        if cellule["cell_type"] == "code":
            arbres = [n for n in ast.parse("".join(cellule["source"])).body if isinstance(n, ast.FunctionDef)]
            # Fonctions du notebook local, sans exécuter ses cellules d'entraînement.
            exec(compile(ast.Module(body=arbres, type_ignores=[]), "notebook11_fonctions", "exec"), fonctions)  # noqa: S102
    return {
        "sortie": sortie, "entree": entree, "manifeste": manifeste,
        "previsions": pd.read_parquet(sortie / "previsions_validation.parquet"),
        "metriques": pd.read_parquet(sortie / "metriques_globales.parquet"),
        "classes": pd.read_parquet(sortie / "metriques_par_atc3.parquet"),
        "modeles": pd.read_parquet(sortie / "index_modeles.parquet"),
        "lots": pd.read_parquet(entree / "index_sequences.parquet"),
        "meta": pd.read_parquet(entree / "metadonnees_fenetres.parquet"),
        "pretraitements": preparation["pretraitements"], "source09": preparation["source09"],
        "fonctions": fonctions,
    }


def test_comparaison_sur_memes_exemples_sans_test(donnees11):
    d = donnees11
    p = d["previsions"]
    assert len(d["modeles"]) == 36 and len(p) == 16704
    assert not p.duplicated(["cas_id", "modele", "sample_id"]).any()
    assert p.jeu.eq("validation").all()
    assert p.cible_mois.between("2022-05-01", "2023-04-01").all()
    assert not d["manifeste"]["test_charge_pour_modeles"] and not d["manifeste"]["test_evalue"]
    for cas_id, groupe in p.groupby("cas_id"):
        ensembles = {nom: set(t.sample_id) for nom, t in groupe.groupby("modele")}
        assert len(ensembles) == 3 and len({frozenset(s) for s in ensembles.values()}) == 1
        assert groupe.groupby("sample_id").observe_boites.nunique().eq(1).all()
        assert groupe.atc3.nunique() == 16
    for cas in d["manifeste"]["cas"]:
        assert set(cas["fichiers_entree"]) == {"train", "validation"}
        assert all("test_" not in f["chemin"] for f in cas["fichiers_entree"].values())
        assert pd.Timestamp(cas["dates_cibles_train"][1]) <= pd.Timestamp("2021-12-01")
    assert not p.projection_zero.any()  # La borne prédéfinie n'a pas modifié ces résultats.


def test_naive_exacte_et_disponible_a_origine(donnees11):
    d = donnees11
    naive = d["previsions"].loc[lambda t: t.modele.eq("Naïf saisonnier")]
    assert not naive.repli_naive.any()
    reference = naive.cible_mois - pd.DateOffset(years=1)
    assert_array_equal(naive.mois_reference_naive.to_numpy(), reference.to_numpy())
    assert naive.mois_reference_naive.le(naive.dernier_mois_medicam).all()
    assert pd.to_datetime(naive.available_at_reference_naive, utc=True).le(naive.origine).all()
    volumes = pd.read_parquet(
        d["source09"] / "base_historique_commune.parquet", columns=["periode", "atc3", "nombre_boites"],
        filters=[("periode", "<=", reference.max())],
    ).set_index(["periode", "atc3"]).nombre_boites
    attendu = volumes.reindex(pd.MultiIndex.from_arrays([reference, naive.atc3]))
    assert_array_equal(naive.prediction_boites.to_numpy(), attendu.to_numpy())


def test_repli_naif_n_utilise_jamais_reference_future(donnees11):
    fonction = donnees11["fonctions"]["naive_saisonniere"]
    meta = pd.DataFrame({
        "cible_mois": pd.to_datetime(["2023-01-01", "2023-02-01"]),
        "dernier_mois_medicam": pd.to_datetime(["2021-09-01", "2021-09-01"]),
        "atc3": ["R06A", "R06A"], "retard_medicam": [3, 3],
    })
    index = pd.MultiIndex.from_tuples([(pd.Timestamp("2021-09-01"), "R06A"),
                                     (pd.Timestamp("2022-01-01"), "R06A")])
    volumes = pd.Series([100, 999999], index=index)
    resultat = fonction(meta, volumes)
    assert resultat.repli.all()
    assert_array_equal(resultat.prediction_boites.to_numpy(), [100, 100])
    assert resultat.mois_utilise.eq(pd.Timestamp("2021-09-01")).all()


def test_metriques_en_boites_par_classe_et_scenario(donnees11):
    d = donnees11
    clefs = ["modele", "configuration", "fenetre", "horizon", "retard_medicam"]
    for metriques, groupes in [(d["metriques"], clefs), (d["classes"], clefs + ["atc3"])]:
        index = metriques.set_index(groupes)
        for clef, table in d["previsions"].groupby(groupes):
            ligne = index.loc[clef]
            erreurs = table.observe_boites.to_numpy() - table.prediction_boites.to_numpy()
            assert_allclose(ligne.MAE, np.abs(erreurs).mean(), rtol=1e-12)
            assert_allclose(ligne.RMSE, np.sqrt(np.square(erreurs).mean()), rtol=1e-12)
            assert_allclose(ligne.WAPE, 100 * np.abs(erreurs).sum() / table.observe_boites.sum(), rtol=1e-12)
            assert ligne.exemples == len(table)
    assert d["metriques"].groupby("horizon").mois_cibles.first().to_dict() == {1: 12., 3: 10., 6: 7.}


def test_modeles_recharges_reproduisent_les_previsions(donnees11):
    d = donnees11
    torch.set_num_threads(2)
    vectoriser, creer_mlp = d["fonctions"]["vectoriser"], d["fonctions"]["creer_mlp"]
    for cas in d["modeles"].itertuples():
        donnees = charger_cas(d["entree"], d["lots"], d["meta"], cas)
        lot = donnees["validation"]
        x = vectoriser(lot)
        f = lot["X"].shape[1] * lot["X"].shape[2]
        assert_array_equal(x[:, :f].numpy(), lot["X"].flatten(start_dim=1).numpy())
        assert_array_equal(x[:, f:f+5].numpy(), lot["future_calendar"].numpy())
        assert_array_equal(x[:, f+5:f+21].argmax(dim=1).numpy(), lot["atc3_id"].numpy())
        assert_array_equal(x[:, -2].numpy(), lot["horizon"].numpy())
        assert_array_equal(x[:, -1].numpy(), lot["horizon_from_last_observed"].numpy())
        assert x.shape[1] == cas.entrees
        ridge = joblib.load(d["sortie"] / cas.ridge)
        checkpoint = torch.load(d["sortie"] / cas.mlp, map_location="cpu", weights_only=True)
        mlp = creer_mlp(checkpoint["entrees"])
        mlp.load_state_dict(checkpoint["state_dict"])
        mlp.eval()
        with torch.no_grad(), threadpool_limits(limits=2):
            predictions = {"Ridge": ridge.predict(x.numpy()), "MLP": mlp(x).numpy().ravel()}
        for nom, prediction in predictions.items():
            boites, brutes = retour_boites(prediction, lot["atc3_id"].numpy(), d["pretraitements"])
            sauve = d["previsions"].loc[
                d["previsions"].cas_id.eq(cas.cas_id) & d["previsions"].modele.eq(nom)
            ].set_index("sample_id")
            sauve = sauve.loc[lot["sample_id"].numpy()]
            assert_allclose(boites, sauve.prediction_boites.to_numpy(), rtol=3e-6, atol=1e-3)
            assert_allclose(brutes, sauve.prediction_brute_boites.to_numpy(), rtol=3e-6, atol=1e-3)
            assert_array_equal(lot["y_boites"].numpy().ravel(), sauve.observe_boites.to_numpy())
        historique = pd.read_parquet(d["sortie"] / "apprentissages" / (cas.cas_id + ".parquet"))
        assert checkpoint["meilleure_epoque"] == historique.loc[historique.val_mse.idxmin(), "epoque"]
        assert 1 <= cas.meilleure_epoque <= cas.epochs_effectuees <= 60
