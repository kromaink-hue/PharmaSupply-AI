"""PharmaDemand AI : Chronos-2 + LoRA principal, référence et repli saisonniers."""

import importlib.metadata
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmademand.chronos16 import ecrire_json, empreinte
from pharmasupply.pharmademand.donnees_moteur import EngineConfig, ForecastData


class ModelUnavailableError(RuntimeError):
    """Artefact ou environnement d'inférence Chronos indisponible."""


def software_versions():
    versions = {}
    for nom in ["chronos-forecasting", "peft", "transformers", "accelerate", "huggingface-hub", "torch", "numpy", "pandas", "pyarrow"]:
        try:
            versions[nom] = importlib.metadata.version(nom)
        except importlib.metadata.PackageNotFoundError:
            versions[nom] = None
    return versions


class ChronosCPUPredictor:
    def __init__(self, config):
        self.config = config
        self.pipeline = None
        self.trace = {"adaptateur_verifie": False, "device": "cpu"}

    def load(self):
        if self.pipeline is not None:
            return self.pipeline
        c = self.config.values
        for nom, h in c["adapter_hashes"].items():
            chemin = self.config.path("adapter_path") / nom
            if not chemin.is_file() or empreinte(chemin) != h:
                raise ModelUnavailableError("Adaptateur absent ou empreinte invalide : " + nom)
        adapter = json.loads((self.config.path("adapter_path") / "adapter_config.json").read_text(encoding="utf-8"))
        if adapter["peft_type"] != "LORA" or adapter["base_model_name_or_path"] != c["model_id"] or adapter["revision"] != c["model_revision"]:
            raise ModelUnavailableError("L'adaptateur ne correspond pas au modèle de base configuré")
        for nom, attendu in c["library_versions"].items():
            try:
                trouve = importlib.metadata.version(nom)
            except importlib.metadata.PackageNotFoundError as e:
                raise ModelUnavailableError("Bibliothèque absente : " + nom) from e
            if trouve != attendu:
                raise ModelUnavailableError(f"Version {nom} incompatible : {trouve}, attendue {attendu}")
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        import torch
        from chronos import Chronos2Pipeline

        attendus = {"inputs", "prediction_length", "quantile_levels"}
        if not attendus.issubset(inspect.signature(Chronos2Pipeline.predict_quantiles).parameters):
            raise ModelUnavailableError("API predict_quantiles incompatible")
        if not {"context_length", "cross_learning", "batch_size"}.issubset(inspect.signature(Chronos2Pipeline.predict).parameters):
            raise ModelUnavailableError("API de préparation Chronos incompatible")
        direct = importlib.metadata.distribution("chronos-forecasting").read_text("direct_url.json")
        if direct and c["chronos_commit"] not in json.loads(direct).get("url", ""):
            raise ModelUnavailableError("Révision du code Chronos différente de celle validée")
        torch.set_num_threads(c["cpu_threads"])
        pipeline = Chronos2Pipeline.from_pretrained(self.config.path("adapter_path"), device_map="cpu")
        pipeline.model.eval()
        pipeline.model.requires_grad_(False)
        n = sum(p.numel() for p in pipeline.model.parameters())
        if not 27_000_000 < n < 29_000_000 or not set(c["quantiles"]).issubset(pipeline.quantiles):
            raise ModelUnavailableError("Modèle Small ou quantiles incompatibles")
        self.pipeline = pipeline
        self.trace.update(adaptateur_verifie=True, modele_base=c["model_id"], revision_base=c["model_revision"],
            adaptateur=str(self.config.path("adapter_path")), empreintes_adaptateur=c["adapter_hashes"],
            parametres_base=n, parametres_entrainables=sum(p.numel() for p in pipeline.model.parameters() if p.requires_grad))
        return pipeline

    def predict(self, prepared):
        c = self.config.values
        pipeline = self.load()
        quantiles, _ = pipeline.predict_quantiles(prepared.inputs, prediction_length=max(prepared.horizons),
            quantile_levels=c["quantiles"], context_length=c["context_length"], batch_size=c["batch_size"], cross_learning=False)
        return [q.detach().cpu().numpy() for q in quantiles]


@dataclass
class ForecastResult:
    forecasts: pd.DataFrame
    provenance: dict
    context: pd.DataFrame
    future_calendar: pd.DataFrame

    def export(self, dossier):
        d = Path(dossier).resolve()
        if d.exists() and not d.is_dir():
            raise FileExistsError("La sortie désigne un fichier existant : " + str(d))
        if d.exists() and any(d.iterdir()):
            raise FileExistsError("Le dossier de sortie doit être vide : " + str(d))
        d.mkdir(parents=True, exist_ok=True)
        self.forecasts.to_parquet(d / "previsions.parquet", index=False)
        records = json.loads(self.forecasts.to_json(orient="records", date_format="iso", force_ascii=False))
        ecrire_json(d / "previsions.json", records)
        self.context.to_parquet(d / "contexte_utilise.parquet", index=False)
        self.future_calendar.to_parquet(d / "calendrier_futur_utilise.parquet", index=False)
        m = dict(self.provenance)
        m["fichiers"] = {p.name: empreinte(p) for p in d.iterdir() if p.is_file()}
        ecrire_json(d / "manifest.json", m)
        return d


class PharmaDemandEngine:
    """Interface stable : configuration versionnée, forecast(), puis export()."""

    def __init__(self, root, config=None, predictor=None):
        self.config = EngineConfig.load(root, config)
        self.data = ForecastData(self.config)
        self.predictor = predictor if predictor is not None else ChronosCPUPredictor(self.config)

    def available_origins(self, classes=None, horizons=None):
        return self.data.limits(classes, horizons)

    def forecast(self, origine, classes=None, horizons=None):
        # Les erreurs de données sont signalées avant tout repli sur un modèle.
        prepared = self.data.prepare(origine, classes, horizons)
        c = self.config.values
        erreur_modele = None
        try:
            quantiles = [np.asarray(q, dtype=float) for q in self.predictor.predict(prepared)]
            if len(quantiles) != len(prepared.classes) or any(np.asarray(q).shape != (1, max(prepared.horizons), 3) for q in quantiles):
                raise ModelUnavailableError("Format des quantiles Chronos incorrect")
        except Exception as e:  # noqa: BLE001 — frontière modèle : panne tracée et repli explicite.
            erreur_modele = f"{type(e).__name__}: {e}"
            quantiles = None
        lignes = []
        for i, atc3 in enumerate(prepared.classes):
            manques = prepared.quality[atc3]["valeurs_exogenes_manquantes"]
            for h in prepared.horizons:
                ref = prepared.naive.loc[prepared.naive.atc3.eq(atc3) & prepared.naive.horizon.eq(h)].iloc[0]
                anomalies = ["covariables_historiques_manquantes"] if manques else []
                q = None if quantiles is None else np.asarray(quantiles[i][0, h - 1], dtype=float)
                raison = erreur_modele
                if q is not None and not np.isfinite(q).all():
                    raison = "quantiles_non_finis"
                elif q is not None and (q[0] > q[1] or q[1] > q[2]):
                    raison = "quantiles_croises"
                repli = raison is not None
                if repli:
                    anomalies.append("repli_saisonnier")
                    p10 = p50 = p90 = np.nan
                    point = float(ref.prevision_naive)
                else:
                    if np.any(q < 0):
                        anomalies.append("projection_zero")
                    p10, p50, p90 = np.maximum(q, 0)
                    point = float(p50)
                lignes.append({"atc3": atc3, "origine_prevision": origine, "origine_at": prepared.origin_at,
                    "mois_cible": ref.cible_mois.strftime("%Y-%m"), "horizon": h,
                    "horizon_from_last_observed": h + c["medicam_lag"],
                    "derniere_consommation_connue": prepared.last_known.strftime("%Y-%m"),
                    "prevision_boites": point, "prevision_mediane": p50, "p10": p10, "p90": p90,
                    "prevision_naive": float(ref.prevision_naive), "mois_reference_naive": ref.mois_reference_naive.strftime("%Y-%m"),
                    "moteur_id": c["engine_id"], "moteur_version": c["engine_version"],
                    "modele_id": "naive-saisonniere" if repli else c["model_id"],
                    "modele_version": "naive-annuelle-v1" if repli else c["model_revision"],
                    "modele_utilise": "Naïve saisonnière" if repli else "Chronos-2 Small + LoRA",
                    "modele_base": c["model_id"], "adaptateur_version": None if repli else c["adapter_version"],
                    "adaptateur_configure": c["adapter_version"],
                    "adaptateur_sha256": None if repli else c["adapter_hashes"]["adapter_model.safetensors"],
                    "schema_covariables_sha256": self.config.schema_hash, "indicateurs": c["covariates"],
                    "protocole_disponibilite": c["availability_policy"], "retard_medicam": c["medicam_lag"],
                    "statut_inference": "repli_saisonnier" if repli else "chronos_ok",
                    "raison_repli": raison, "anomalies": anomalies, "quantiles_calibres": False,
                    "quantiles_bruts": [None if not np.isfinite(v) else float(v) for v in q] if q is not None else None})
        frame = pd.DataFrame(lignes)
        if not np.isfinite(frame.prevision_boites).all() or frame.prevision_boites.lt(0).any():
            raise ModelUnavailableError("Aucune prévision de secours valide")
        provenance = {"engine_id": c["engine_id"], "engine_version": c["engine_version"],
            "adapter_version": c["adapter_version"], "configuration": c, "configuration_sha256": self.config.file_sha256,
            "code_sha256": {Path(__file__).name: empreinte(Path(__file__)), Path(inspect.getfile(EngineConfig)).name: empreinte(Path(inspect.getfile(EngineConfig)))},
            "schema_covariables_sha256": self.config.schema_hash, "origine_prevision": origine,
            "origine_at": prepared.origin_at.isoformat(), "classes": prepared.classes, "horizons": prepared.horizons,
            "cree_le_utc": pd.Timestamp.now(tz="UTC").isoformat(), "sources_sha256": self.data.hashes,
            "couverture_fichiers": self.available_origins(prepared.classes, prepared.horizons),
            "qualite_contexte": prepared.quality, "modele": getattr(self.predictor, "trace", {"predicteur_injecte": True}),
            "versions": software_versions(), "entrainement_execute": False, "scalers_reajustes": False,
            "selection_selon_scores_test": False, "quantiles_calibres": False,
            "effectifs_statuts": {str(k): int(v) for k, v in frame.statut_inference.value_counts().items()},
            "erreur_modele": erreur_modele}
        return ForecastResult(frame, provenance, prepared.context, prepared.future_calendar)
