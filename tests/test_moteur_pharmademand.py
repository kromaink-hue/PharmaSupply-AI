"""Contrat d'inférence V1, disponibilité, repli et reproduction historique."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pharmasupply.pharmademand.chronos16 import empreinte
from pharmasupply.pharmademand.donnees_moteur import (
    ConfigurationError,
    DataAvailabilityError,
    EngineConfig,
    ForecastData,
)
from pharmasupply.pharmademand.moteur import PharmaDemandEngine

ROOT = Path(__file__).resolve().parents[1]


class PredictionFixe:
    def __init__(self, valeurs=(100., 200., 300.)):
        self.valeurs = valeurs

    def predict(self, p):
        return [np.tile(self.valeurs, (1, max(p.horizons), 1)) for _ in p.classes]


class PredictionEnPanne:
    def predict(self, p):
        raise RuntimeError("panne simulée")


@pytest.fixture(scope="module")
def config():
    return EngineConfig.load(ROOT)


@pytest.fixture(scope="module")
def data(config):
    return ForecastData(config)


def test_schema_entraine_immuable(config, tmp_path):
    copie = config.values
    copie["covariates"].append("indicateur_nouveau")
    assert "indicateur_nouveau" not in config.values["covariates"]
    p = tmp_path / "config.json"
    p.write_text(json.dumps(copie), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Covariables"):
        EngineConfig.load(ROOT, p)
    copie = config.values
    bundle = ROOT / copie["training_bundle"]
    param = json.loads((bundle / "parametres.json").read_text(encoding="utf-8"))
    copie.update(profile="etendue", covariates=param["configurations"]["etendue"])
    p.write_text(json.dumps(copie), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="profil"):
        EngineConfig.load(ROOT, p)
    copie = config.values
    copie["context_length"] = 24
    p.write_text(json.dumps(copie), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="checkpoint"):
        EngineConfig.load(ROOT, p)


def test_limites_origines_et_distances(data):
    now = "2026-11-08T12:00:00Z"
    assert data.limits(now=now)["origine_max"] == "2026-06"
    assert data.limits(horizons=[1], now=now)["origine_max"] == "2026-10"
    p = data.prepare("2026-06", now=now)
    assert len(p.inputs) == 16 and len(p.naive) == 48
    assert p.last_known == pd.Timestamp("2026-03-01")
    assert sorted(p.naive.cible_mois.unique()) == [pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-01")]
    for e in p.inputs:
        assert len(e["target"]) == 12 and np.isnan(e["target"][-3:]).all()
        assert np.isfinite(e["target"][:-3]).all()
        assert set(e["future_covariates"]) == set(data.config.values["known_future_covariates"])
    assert p.naive.available_at_reference_naive.le(p.origin_at).all()
    actuel = data.prepare("2026-10", horizons=[1], now=now)
    assert actuel.last_known == pd.Timestamp("2026-07-01")
    assert actuel.naive.cible_mois.eq(pd.Timestamp("2026-11-01")).all()


@pytest.mark.parametrize("origine", ["2026-13", "2026-06-30", "2026-07", "2027-01", "2012-11"])
def test_origine_incompatible_signalee(data, origine):
    with pytest.raises(DataAvailabilityError):
        data.prepare(origine, now="2026-11-08T12:00:00Z")


@pytest.mark.parametrize("classes,horizons", [(["R06"], [1]), (["R06A", "R06A"], [1]), ([], [1]), (["R06A"], [2]), (["R06A"], [True]), (["R06A"], [1, 1])])
def test_selection_invalide(data, classes, horizons):
    with pytest.raises(DataAvailabilityError):
        data.prepare("2026-06", classes, horizons)


def test_aucune_valeur_future_injectee(config):
    a, b = ForecastData(config), ForecastData(config)
    origine, cutoff = pd.Timestamp("2023-08-01"), pd.Timestamp("2023-05-01")
    dates = b.series.index.get_level_values("periode")
    b.series.loc[dates > cutoff, "nombre_boites"] = 999_999_999
    exo = [k for k in config.values["covariates"] if k not in config.values["known_future_covariates"]]
    b.series.loc[dates > origine, exo] = 999_999_999
    pa, pb = a.prepare("2023-08"), b.prepare("2023-08")
    for x, y in zip(pa.inputs, pb.inputs):
        np.testing.assert_equal(x["target"], y["target"])
        for k in x["past_covariates"]:
            np.testing.assert_equal(x["past_covariates"][k], y["past_covariates"][k])
        for k in x["future_covariates"]:
            np.testing.assert_equal(x["future_covariates"][k], y["future_covariates"][k])


def test_consommation_connue_manquante_refusee(config):
    d = ForecastData(config)
    d.series.loc[("R06A", pd.Timestamp("2026-03-01")), "nombre_boites"] = np.nan
    with pytest.raises(DataAvailabilityError, match="Consommations R06A"):
        d.prepare("2026-06", classes=["R06A"])


def test_chronos_reste_principal_sans_selection_par_scores():
    moteur = PharmaDemandEngine(ROOT, predictor=PredictionFixe())
    r = moteur.forecast("2026-06", classes=["R06A"])
    assert r.forecasts.prevision_boites.eq(200).all()
    assert r.forecasts.statut_inference.eq("chronos_ok").all()
    assert r.forecasts.prevision_naive.gt(200).all()
    assert not r.provenance["selection_selon_scores_test"]
    assert r.forecasts.horizon_from_last_observed.tolist() == [4, 6, 9]


def test_repli_saisonnier_sans_quantiles_inventes():
    r = PharmaDemandEngine(ROOT, predictor=PredictionEnPanne()).forecast("2026-06", classes=["R06A"])
    assert r.forecasts.statut_inference.eq("repli_saisonnier").all()
    np.testing.assert_equal(r.forecasts.prevision_boites.to_numpy(), r.forecasts.prevision_naive.to_numpy())
    assert r.forecasts[["prevision_mediane", "p10", "p90"]].isna().all().all()
    assert r.forecasts.raison_repli.str.contains("panne simulée").all()
    assert r.forecasts.modele_id.eq("naive-saisonniere").all() and r.forecasts.adaptateur_version.isna().all()


@pytest.mark.parametrize("quantiles,raison", [((1, np.nan, 3), "quantiles_non_finis"), ((3, 2, 4), "quantiles_croises")])
def test_quantiles_invalides_declenchent_repli(quantiles, raison):
    r = PharmaDemandEngine(ROOT, predictor=PredictionFixe(quantiles)).forecast("2026-06", classes=["R06A"])
    assert r.forecasts.statut_inference.eq("repli_saisonnier").all()
    assert r.forecasts.raison_repli.eq(raison).all()


def test_previsions_non_negatives():
    r = PharmaDemandEngine(ROOT, predictor=PredictionFixe((-3, -2, -1))).forecast("2026-06", classes=["R06A"])
    assert r.forecasts[["prevision_boites", "prevision_mediane", "p10", "p90"]].eq(0).all().all()
    assert all("projection_zero" in a for a in r.forecasts.anomalies)
    assert not r.forecasts.quantiles_calibres.any()


def test_adaptateur_altere_declenche_repli(monkeypatch):
    import pharmasupply.pharmademand.moteur as module
    moteur = PharmaDemandEngine(ROOT)
    vrai = module.empreinte
    monkeypatch.setattr(module, "empreinte", lambda p: "faux" if Path(p).name == "adapter_model.safetensors" else vrai(p))
    r = moteur.forecast("2026-06", classes=["R06A"])
    assert r.forecasts.statut_inference.eq("repli_saisonnier").all()
    assert "empreinte invalide" in r.provenance["erreur_modele"]


def test_exports_tracables_et_sans_ecrasement(tmp_path):
    r = PharmaDemandEngine(ROOT, predictor=PredictionEnPanne()).forecast("2026-06", classes=["R06A"])
    d = r.export(tmp_path / "prevision")
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert not m["entrainement_execute"] and not m["scalers_reajustes"]
    assert all(empreinte(d / f) == h for f, h in m["fichiers"].items())
    j = json.loads((d / "previsions.json").read_text(encoding="utf-8"))
    assert len(j) == 3 and j[0]["p10"] is None and j[0]["prevision_mediane"] is None
    assert not any(x["quantiles_calibres"] for x in j)
    contexte = pd.read_parquet(d / "contexte_utilise.parquet")
    assert contexte.nombre_boites.tail(3).isna().all()
    with pytest.raises(FileExistsError):
        r.export(d)


@pytest.fixture(scope="module")
def moteur_reel():
    pytest.importorskip("chronos")
    return PharmaDemandEngine(ROOT)


@pytest.mark.parametrize("origine,horizons", [("2023-08", [1, 3, 6]), ("2026-06", [1])])
def test_reproduction_previsions_notebook17(moteur_reel, origine, horizons):
    r = moteur_reel.forecast(origine, horizons=horizons)
    assert len(r.forecasts) == 16 * len(horizons)
    assert r.forecasts.statut_inference.eq("chronos_ok").all()
    assert r.provenance["modele"]["adaptateur_verifie"]
    assert r.provenance["modele"]["parametres_entrainables"] == 0
    d17 = ROOT / json.loads((ROOT / "data/metadata/evaluation17_export_courant.json").read_text(encoding="utf-8"))["dossier"]
    ref = pd.read_parquet(d17 / "previsions_test.parquet")
    ref = ref.loc[ref.modele.eq("Chronos LoRA") & ref.origine_mois.eq(pd.Timestamp(origine + "-01")) & ref.horizon.isin(horizons)]
    comparaison = r.forecasts.merge(ref, on=["atc3", "horizon"], validate="one_to_one")
    assert len(comparaison) == len(r.forecasts)
    for nom in ["p10", "prevision_mediane", "p90", "prevision_naive"]:
        colonne = {"p10": "q10", "prevision_mediane": "prediction_boites", "p90": "q90"}.get(nom)
        if colonne:
            np.testing.assert_allclose(comparaison[nom], comparaison[colonne], rtol=2e-4, atol=1)
