"""Vérifications hors notebook de la préparation temporelle du notebook 10."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.preprocessing import RobustScaler, StandardScaler

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def donnees():
    pointeur = ROOT / "data/metadata/preparation_modeles_export_courant.json"
    if not pointeur.exists():
        pytest.skip("Exécuter le notebook 10 pour produire les données d’intégration")
    reference = json.loads(pointeur.read_text(encoding="utf-8"))
    dossier = ROOT / reference["dossier"]
    manifeste = json.loads((dossier / "manifeste_preparation.json").read_text(encoding="utf-8"))
    entree = ROOT / manifeste["reference09"]["dossier"]
    base = pd.read_parquet(entree / "base_historique_commune.parquet")
    mois = pd.DatetimeIndex(sorted(base.periode.unique())).as_unit("ns")
    objets = joblib.load(dossier / "pretraitements.joblib")
    classes = sorted(objets["atc3_id"], key=objets["atc3_id"].get)
    cible = base.pivot(index="periode", columns="atc3", values="nombre_boites").reindex(
        index=mois, columns=classes
    )
    return {
        "dossier": dossier,
        "entree": entree,
        "manifeste": manifeste,
        "parametres": json.loads((dossier / "parametres_preparation.json").read_text(encoding="utf-8")),
        "schema": json.loads((dossier / "schema_tenseurs.json").read_text(encoding="utf-8")),
        "objets": objets,
        "classes": classes,
        "mois": mois,
        "cible": cible,
        "externes": base.drop_duplicates("periode").set_index("periode").reindex(mois),
        "exemples": pd.read_parquet(dossier / "metadonnees_fenetres.parquet"),
        "index": pd.read_parquet(dossier / "index_sequences.parquet"),
    }


def test_origines_cibles_et_publications(donnees):
    exemples = donnees["exemples"]
    mois = donnees["mois"]
    parametres = donnees["parametres"]
    assert parametres["horizons"] == [1, 3, 6]
    assert parametres["fenetres"] == [12, 24]
    assert parametres["retards_medicam"] == [2, 3, 4]
    assert exemples.sample_id.is_unique
    assert exemples.groupby("jeu").atc3.nunique().eq(16).all()
    for jeu, groupe in exemples.groupby("jeu"):
        if jeu == "train":
            assert groupe.cible_mois.le(pd.Timestamp("2021-12-01")).all()
            assert groupe.available_at_cible_scenario.le(pd.Timestamp(parametres["gel_train"])).all()
        elif jeu == "validation":
            assert groupe.cible_mois.between("2022-05-01", "2023-04-01").all()
            assert groupe.origine.ge(pd.Timestamp(parametres["gel_train"])).all()
            assert groupe.available_at_cible_scenario.le(pd.Timestamp(parametres["gel_validation"])).all()
        else:
            assert groupe.cible_mois.between("2023-09-01", "2026-07-01").all()
            assert groupe.origine.ge(pd.Timestamp(parametres["gel_validation"])).all()
    ensembles = {nom: set(groupe.cible_mois) for nom, groupe in exemples.groupby("jeu")}
    assert not ensembles["train"] & ensembles["validation"]
    assert not ensembles["train"] & ensembles["test"]
    assert not ensembles["validation"] & ensembles["test"]
    assert_array_equal(exemples.indice_cible - exemples.indice_origine, exemples.horizon)
    assert_array_equal(exemples.horizon_from_last_observed, exemples.horizon + exemples.retard_medicam)
    assert_array_equal(mois[exemples.indice_cible].to_numpy(), exemples.cible_mois.to_numpy())
    for retard in [2, 3, 4]:
        groupe = exemples.loc[exemples.retard_medicam.eq(retard)]
        assert_array_equal(
            mois[groupe.indice_origine.to_numpy() - retard].to_numpy(),
            groupe.dernier_mois_medicam.to_numpy(),
        )


def test_scalers_ajustes_sur_les_entrees_train_seulement(donnees):
    exemples = donnees["exemples"]
    train = exemples.loc[exemples.jeu.eq("train")]
    historiques = sorted({
        i
        for r in train[["indice_origine", "fenetre"]].drop_duplicates().itertuples()
        for i in range(r.indice_origine - r.fenetre + 1, r.indice_origine + 1)
    })
    futurs_calendaires = sorted(set(historiques) | set(train.indice_cible))
    objets = donnees["objets"]
    calendrier = donnees["parametres"]["calendrier_futur"]
    source = donnees["externes"]
    # Altérer uniquement les périodes réservées ne doit changer aucun paramètre appris.
    modifie = source.copy()
    modifie.loc[modifie.index > "2021-12-01", list(objets["plan_x"])] = 1e12
    for variable, methode in objets["plan_x"].items():
        indices = futurs_calendaires if variable in calendrier else historiques
        x = source.iloc[indices][variable].dropna().to_numpy(dtype=float).reshape(-1, 1)
        autre = modifie.iloc[indices][variable].dropna().to_numpy(dtype=float).reshape(-1, 1)
        assert_array_equal(x, autre)
        if methode == "identite":
            assert objets["scalers_x"][variable] is None
            continue
        if methode == "log1p_robust":
            x = np.log1p(x)
        attendu = (StandardScaler() if methode == "standard" else RobustScaler()).fit(x)
        obtenu = objets["scalers_x"][variable]
        assert_allclose(obtenu.scale_, attendu.scale_, rtol=1e-12, atol=1e-12)
        centre = "mean_" if methode == "standard" else "center_"
        assert_allclose(getattr(obtenu, centre), getattr(attendu, centre), rtol=1e-12, atol=1e-12)
        if methode == "standard":
            assert int(obtenu.n_samples_seen_) == len(x)
    cible = donnees["cible"]
    for classe, scaler in objets["scalers_y_par_atc3"].items():
        y = cible.loc["2012-01-01":"2021-12-01", classe].to_numpy(dtype=float).reshape(-1, 1)
        attendu = StandardScaler().fit(np.log1p(y))
        assert_allclose(scaler.mean_, attendu.mean_, rtol=1e-12, atol=1e-12)
        assert_allclose(scaler.scale_, attendu.scale_, rtol=1e-12, atol=1e-12)
        assert int(scaler.n_samples_seen_) == 120
        retour = np.expm1(scaler.inverse_transform(scaler.transform(np.log1p(y))))
        assert_allclose(retour, y, rtol=1e-12, atol=1e-5)
    for nom, imputer in objets["imputers_techniques"].items():
        assert imputer.strategy == "constant"
        assert imputer.fill_value == 0
        assert_array_equal(imputer.statistics_, np.zeros(len(objets["configurations"][nom]) + 1))


def test_tenseurs_masques_et_cibles_alignes(donnees):
    objets = donnees["objets"]
    exemples = donnees["exemples"].set_index("sample_id")
    source = donnees["externes"]
    cible = donnees["cible"].to_numpy(dtype=np.int64)
    classes = donnees["classes"]
    normalise_y = np.column_stack([
        objets["scalers_y_par_atc3"][c].transform(np.log1p(cible[:, i]).reshape(-1, 1))[:, 0]
        for i, c in enumerate(classes)
    ])
    normalise_x = {}
    for v, methode in objets["plan_x"].items():
        z = source[v].to_numpy(dtype=float).reshape(-1, 1)
        if methode == "log1p_robust":
            z = np.log1p(z)
        if methode != "identite":
            z = objets["scalers_x"][v].transform(z)
        normalise_x[v] = z[:, 0]
    index = donnees["index"]
    assert len(index) == 108
    for lot in index.itertuples():
        paquet = torch.load(donnees["dossier"] / lot.fichier, map_location="cpu", weights_only=True)
        cadre = exemples.loc[paquet["sample_id"].numpy()]
        colonnes = objets["configurations"][lot.configuration]
        f = len(colonnes) + 1
        n = len(cadre)
        assert list(paquet["X"].shape) == [n, lot.fenetre, 2 * f]
        assert list(paquet["y"].shape) == [n, 1]
        assert list(paquet["future_calendar"].shape) == [n, 5]
        assert paquet["X"].dtype == torch.float32 and paquet["y"].dtype == torch.float32
        assert paquet["atc3_id"].dtype == torch.int64
        assert torch.isfinite(paquet["X"]).all() and torch.isfinite(paquet["y"]).all()
        assert not paquet["mask_imputed_observation"].any()
        hist = cadre.indice_origine.to_numpy()[:, None] - lot.fenetre + 1 + np.arange(lot.fenetre)
        cibles = cadre.indice_cible.to_numpy()
        ids = cadre.atc3_id.to_numpy()
        attendu_y = cible[cibles, ids]
        assert_array_equal(paquet["y_boites"].numpy()[:, 0], attendu_y)
        assert_allclose(paquet["y"].numpy()[:, 0], normalise_y[cibles, ids], rtol=2e-6, atol=2e-6)
        attendu_med_masque = hist > (cadre.indice_origine.to_numpy()[:, None] - lot.retard_medicam)
        assert_array_equal(paquet["mask_unavailable"].numpy()[:, :, 0], attendu_med_masque)
        assert not paquet["mask_missing_original"].numpy()[:, :, 0].any()
        assert not paquet["mask_unavailable"].numpy()[:, :, 1:].any()
        attendu_med = np.where(attendu_med_masque, 0, normalise_y[hist, ids[:, None]])
        assert_allclose(paquet["X"].numpy()[:, :, 0], attendu_med, rtol=2e-6, atol=2e-6)
        for j, variable in enumerate(colonnes, 1):
            original_manquant = source[variable].isna().to_numpy()[hist]
            assert_array_equal(paquet["mask_missing_original"].numpy()[:, :, j], original_manquant)
            attendu_x = np.nan_to_num(normalise_x[variable][hist], nan=0)
            assert_allclose(paquet["X"].numpy()[:, :, j], attendu_x, rtol=2e-6, atol=2e-6)
        masque = paquet["mask_missing_original"] | paquet["mask_unavailable"]
        assert_array_equal(paquet["X"].numpy()[:, :, f:], masque.numpy().astype(np.float32))
        assert not paquet["mask_future_calendar"].any()
        for j, variable in enumerate(donnees["parametres"]["calendrier_futur"]):
            assert_allclose(paquet["future_calendar"].numpy()[:, j], normalise_x[variable][cibles], rtol=2e-6, atol=2e-6)


def test_conventions_et_absences_structurelles_preservees(donnees):
    params = donnees["parametres"]
    assert params["dates_officielles_reconstituees"] is False
    assert params["vintages_historiques_reconstitues"] is False
    assert params["modele_entraine"] is False
    assert params["backtesting_modele"] is False
    assert params["pharmasentinel_developpe"] is False
    assert params["ponderation_developpee"] is False
    for jeu in ["train", "validation", "test"]:
        t = pd.read_parquet(donnees["dossier"] / "series_preparees" / f"etendue_{jeu}.parquet")
        pollens = [c for c in t if c.startswith("rnsa__")]
        pollution = [c for c in t if c.startswith("geodair__")]
        assert t.loc[t.periode >= "2025-01-01", pollens].isna().all().all()
        assert t.loc[t.periode < "2013-01-01", pollution].isna().all().all()
        assert t.y_boites.notna().all()
    schema09 = json.loads((donnees["entree"] / "schema_base.json").read_text(encoding="utf-8"))
    commun = schema09["modeles"]["gru_base"]["variables_historiques_candidates"]
    assert commun == schema09["modeles"]["gru_consolide"]["variables_historiques_candidates"]
    for configuration in params["configurations"].values():
        assert set(configuration).issubset(commun)
    assert not (donnees["dossier"] / "signaux_module2.parquet").exists()
