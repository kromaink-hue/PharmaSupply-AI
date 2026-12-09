"""Évaluation finale : choix gelés, inférence fidèle et disponibilité des entrées."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from pharmasupply.pharmademand.evaluation17 import (
    charger_test,
    entrees_chronos,
    mesurer,
    predire_natif,
    verifier_selection,
)
from pharmasupply.pharmademand.experiences_gru13 import CLES, donnees_cas
from pharmasupply.pharmademand.notebook10 import charger_preparation10
from pharmasupply.pharmademand.premiers_modeles import empreinte

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evaluation():
    p = ROOT / "data/metadata/evaluation17_export_courant.json"
    if not p.exists():
        pytest.skip("Évaluation 17 non exécutée")
    d = ROOT / json.loads(p.read_text(encoding="utf-8"))["dossier"]
    s = json.loads((d / "selection_gelee.json").read_text(encoding="utf-8"))
    return d, s


def test_choix_validation_et_poids_inchanges(evaluation):
    d, selection = evaluation
    verifier_selection(ROOT, selection)
    validation = pd.read_parquet(ROOT / selection["source16"] / "execution_gpu/comparaisons.parquet")
    for c in selection["choix"]:
        t = validation.loc[validation.modele.eq(c["modele"]) & validation.horizon.eq(c["horizon"])]
        meilleur = t.sort_values(["WAPE", "fenetre"]).iloc[0]
        assert int(meilleur.fenetre) == c["fenetre"]
        assert_allclose(meilleur.WAPE, c["WAPE_validation"], rtol=1e-12)
    m = json.loads((d / "manifeste.json").read_text(encoding="utf-8"))
    assert empreinte(d / "selection_gelee.json") == m["selection_sha256"]
    assert not m["entrainement_execute"] and not m["scalers_reajustes"] and not m["optimisation_executee"]


def test_inference_reproduit_validation_sauvegardee(evaluation):
    _, s = evaluation
    prep = charger_preparation10(ROOT)
    avant = pd.read_parquet(ROOT / s["source16"] / "execution_gpu/previsions_validation.parquet")
    for c in s["choix"]:
        if c["modele"] not in ["GRU B16", "MLP M1"]:
            continue
        donnees = donnees_cas(str(ROOT), tuple(c[k] for k in CLES))
        t = predire_natif(ROOT, s, c, donnees["validation"], donnees["meta_validation"], prep, None)
        ref = avant.loc[avant.modele.eq(c["modele"]) & avant.horizon.eq(c["horizon"]) & avant.fenetre.eq(c["fenetre"])]
        ref = ref.set_index("sample_id").loc[t.sample_id]
        assert_allclose(t.prediction_boites, ref.prediction_boites, rtol=3e-6, atol=.01)


def test_cohortes_et_metriques_du_test(evaluation):
    d, _ = evaluation
    p = pd.read_parquet(d / "previsions_test.parquet")
    scores = pd.read_parquet(d / "metriques_test.parquet").set_index(["horizon", "modele"])
    assert p.jeu.eq("test").all() and np.isfinite(p.prediction_boites).all()
    assert p.cible_mois.between("2023-09-01", "2026-07-01").all()
    nombres = {1: 560, 3: 528, 6: 480}
    for (h, nom), t in p.groupby(["horizon", "modele"]):
        assert len(t) == nombres[h] and t.atc3.nunique() == 16 and t.cohorte_id.is_unique
        assert_allclose(mesurer(t), scores.loc[(h, nom), mesurer(t).index].to_numpy(float), rtol=1e-12)
        assert_allclose(scores.loc[(h, nom), "MSE"], scores.loc[(h, nom), "RMSE"] ** 2, rtol=1e-12)
        ref = p.loc[p.horizon.eq(h) & p.modele.eq("Naïve saisonnière")].set_index("cohorte_id").sort_index()
        t = t.set_index("cohorte_id").sort_index()
        assert t.index.equals(ref.index) and np.array_equal(t.observe_boites, ref.observe_boites)


def test_chronos_ne_recoit_aucune_mesure_future(evaluation):
    _, s = evaluation
    prep = charger_preparation10(ROOT)
    cas = [c for c in s["choix"] if c["modele"] == "Chronos LoRA"]
    lots, metas = {}, []
    for c in cas:
        lot, meta, _ = charger_test(ROOT, s, c)
        lots[c["horizon"]] = (lot, meta)
        metas.append(meta.loc[meta.origine_mois.eq(meta.origine_mois.min())])
    base = pd.read_parquet(ROOT / s["source09"] / "base_historique_commune.parquet")
    cal, cov = prep["parametres"]["calendrier_futur"], prep["parametres"]["configurations"]["essentielle"]
    avant, desc, _ = entrees_chronos(base, lots, metas, cal, cov)
    origine = desc.origine_mois.iloc[0]
    faux = base.copy()
    faux.loc[faux.periode.gt(origine - pd.DateOffset(months=3)), "nombre_boites"] = 999_999_999
    faux.loc[faux.periode.gt(origine), [k for k in cov if k not in cal]] = 999_999_999
    apres, _, _ = entrees_chronos(faux, lots, metas, cal, cov)
    for a, b in zip(avant, apres):
        np.testing.assert_equal(a["target"], b["target"])
        assert np.isnan(a["target"][-3:]).all()
        assert set(a["future_covariates"]) == set(cal)
        for k in cov:
            np.testing.assert_equal(a["past_covariates"][k], b["past_covariates"][k])
        for k in cal:
            np.testing.assert_equal(a["future_covariates"][k], b["future_covariates"][k])


def test_naive_exacte_et_disponible(evaluation):
    d, s = evaluation
    p = pd.read_parquet(d / "previsions_test.parquet").query("modele == 'Naïve saisonnière'")
    base = pd.read_parquet(ROOT / s["source09"] / "base_historique_commune.parquet").set_index(["periode", "atc3"])
    reference = p.cible_mois - pd.DateOffset(years=1)
    attendu = base.nombre_boites.reindex(pd.MultiIndex.from_arrays([reference, p.atc3])).to_numpy()
    assert np.array_equal(attendu, p.prediction_boites)
    assert p.available_at_reference_naive.le(p.origine).all()
    assert p.mois_reference_naive.le(p.dernier_mois_medicam).all()


def test_resultats_termines_relus_sans_nouvelle_inference(evaluation, monkeypatch):
    import pharmasupply.pharmademand.evaluation17 as module
    d, _ = evaluation

    def interdit(*args, **kwargs):
        raise AssertionError("Les résultats terminés doivent être réutilisés")

    monkeypatch.setattr(module, "charger_chronos", interdit)
    monkeypatch.setattr(module, "charger_test", interdit)
    assert module.executer(ROOT, d) == d
