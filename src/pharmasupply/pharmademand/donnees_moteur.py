"""Contrat V1 et préparation temporelle des entrées natives de prévision."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmademand.chronos16 import empreinte


class ConfigurationError(ValueError):
    """Configuration incompatible avec le schéma effectivement entraîné."""


class DataAvailabilityError(ValueError):
    """Les fichiers ne permettent pas l'origine ou les horizons demandés."""


@dataclass(frozen=True)
class EngineConfig:
    root: Path
    file: Path
    _values_json: str
    file_sha256: str
    schema_hash: str

    @property
    def values(self):
        return json.loads(self._values_json)

    def path(self, key):
        p = Path(self.values[key])
        return p if p.is_absolute() else self.root / p

    @classmethod
    def load(cls, root, fichier=None):
        root = Path(root).resolve()
        if fichier is None:
            actif = root / "config/pharmademand/actif.json"
            fichier = actif.parent / json.loads(actif.read_text(encoding="utf-8"))["configuration"]
        else:
            fichier = Path(fichier)
            if not fichier.is_absolute():
                fichier = root / fichier
        c = json.loads(fichier.read_text(encoding="utf-8"))
        champs = {"schema_version", "engine_id", "engine_version", "model_id", "model_revision", "chronos_commit",
            "adapter_version", "adapter_path", "adapter_hashes", "training_bundle", "profile", "context_length",
            "medicam_lag", "horizons", "quantiles", "covariates", "known_future_covariates", "atc3",
            "data_path", "calendar_path", "library_versions", "batch_size", "cpu_threads", "availability_policy"}
        if set(c) != champs or type(c["schema_version"]) is not int or c["schema_version"] != 1:
            raise ConfigurationError("Champs de configuration ou version de contrat incorrects")
        if c["availability_policy"] != "convention_fin_mois_v1" or c["medicam_lag"] != 3 or c["horizons"] != [1, 3, 6]:
            raise ConfigurationError("Protocole de disponibilité V1 incompatible")
        bundle = root / c["training_bundle"]
        preparation = json.loads((bundle / "manifeste.json").read_text(encoding="utf-8"))
        for nom in ["configuration.json", "parametres.json"]:
            if empreinte(bundle / nom) != preparation["fichiers"][nom]:
                raise ConfigurationError("Le contrat d'entraînement a changé : " + nom)
        train = json.loads((bundle / "configuration.json").read_text(encoding="utf-8"))
        param = json.loads((bundle / "parametres.json").read_text(encoding="utf-8"))
        if c["profile"] != train["pilote"]["configuration"] or c["medicam_lag"] != train["pilote"]["retard_medicam"] or c["horizons"] != train["pilote"]["horizons"]:
            raise ConfigurationError("Le profil ou les horizons ne correspondent pas au pilote entraîné")
        if c["profile"] not in param["configurations"] or c["covariates"] != param["configurations"][c["profile"]]:
            raise ConfigurationError("Covariables différentes du schéma entraîné ; nouvel adaptateur et validation nécessaires")
        if c["known_future_covariates"] != param["calendrier_futur"] or set(c["atc3"]) != set(param["atc3_id"]) or len(c["atc3"]) != 16:
            raise ConfigurationError("Calendrier futur ou classes ATC3 incompatibles")
        if (c["model_id"] != train["model_id"] or c["model_revision"] != train["model_revision"]
                or c["chronos_commit"] != train["chronos_commit"] or c["context_length"] not in train["pilote"]["fenetres"]):
            raise ConfigurationError("Modèle de base ou contexte incompatible avec le fine-tuning")
        execution = json.loads((bundle / "execution_gpu/manifeste.json").read_text(encoding="utf-8"))
        if not execution["finetuning_execute"] or execution["configuration"] != train:
            raise ConfigurationError("Fine-tuning LoRA non confirmé")
        groupe = f"fenetre_{c['context_length']}"
        attendu = bundle / "execution_gpu" / groupe / "adaptation/adapter"
        if (root / c["adapter_path"]).resolve() != attendu.resolve():
            raise ConfigurationError("Le checkpoint ne correspond pas à la fenêtre déclarée")
        for nom, h in c["adapter_hashes"].items():
            if execution["fichiers"].get(f"{groupe}/adaptation/adapter/{nom}") != h:
                raise ConfigurationError("L'adaptateur ne correspond pas au manifeste d'entraînement")
        if set(c["adapter_hashes"]) != {"adapter_config.json", "adapter_model.safetensors"} or c["quantiles"] != [.1, .5, .9]:
            raise ConfigurationError("Artefacts ou quantiles V1 incomplets")
        if c["batch_size"] != train["batch_size"] or type(c["cpu_threads"]) is not int or c["cpu_threads"] < 1:
            raise ConfigurationError("Réglages d'inférence incorrects")
        contrat = {k: c[k] for k in ["context_length", "medicam_lag", "covariates", "known_future_covariates", "atc3", "horizons"]}
        h = hashlib.sha256(json.dumps(contrat, sort_keys=True).encode()).hexdigest()
        return cls(root, fichier.resolve(), json.dumps(c, sort_keys=True), empreinte(fichier), h)


@dataclass
class PreparedForecast:
    inputs: list
    classes: list
    horizons: list
    origin_month: pd.Timestamp
    origin_at: pd.Timestamp
    last_known: pd.Timestamp
    context: pd.DataFrame
    future_calendar: pd.DataFrame
    naive: pd.DataFrame
    quality: dict


def naive_saisonniere(meta, volumes):
    """Méthode du notebook 11 : mois cible moins un an, sinon dernière valeur connue."""
    reference = meta.cible_mois - pd.DateOffset(years=1)
    clefs = pd.MultiIndex.from_arrays([reference, meta.atc3])
    connue = reference.le(meta.dernier_mois_medicam) & clefs.isin(volumes.index)
    mois_utilise = reference.where(connue, meta.dernier_mois_medicam)
    clefs = pd.MultiIndex.from_arrays([mois_utilise, meta.atc3])
    retard = int(meta.retard_medicam.iloc[0])
    disponibilite = (mois_utilise + pd.offsets.MonthBegin(retard + 1)).dt.tz_localize("Europe/Paris").dt.tz_convert("UTC")
    return pd.DataFrame({"mois_utilise": mois_utilise.to_numpy(), "repli": (~connue).to_numpy(),
        "prediction_boites": volumes.reindex(clefs).to_numpy(dtype=float), "available_at_reference": disponibilite.to_numpy()})


class ForecastData:
    def __init__(self, config):
        self.config = config
        c = config.values
        self.covariates, self.calendars = c["covariates"], c["known_future_covariates"]
        source, calendrier = config.path("data_path"), config.path("calendar_path")
        self.hashes = {str(source): empreinte(source), str(calendrier): empreinte(calendrier)}
        self.frame = pd.read_parquet(source, columns=["periode", "atc3", "nombre_boites"] + self.covariates).copy()
        self.frame["periode"] = pd.to_datetime(self.frame.periode)
        if self.frame.duplicated(["periode", "atc3"]).any() or set(self.frame.atc3) != set(c["atc3"]):
            raise DataAvailabilityError("Doublons ou ensemble ATC3 incorrect dans les données")
        dates = self.frame.periode
        if dates.isna().any() or not dates.eq(dates.dt.to_period("M").dt.to_timestamp()).all():
            raise DataAvailabilityError("Périodes mensuelles incorrectes")
        for nom in ["nombre_boites"] + self.covariates:
            self.frame[nom] = pd.to_numeric(self.frame[nom], errors="raise").astype(float)
            if np.isinf(self.frame[nom]).any():
                raise DataAvailabilityError("Valeur infinie dans " + nom)
        y = self.frame.nombre_boites.dropna()
        if y.lt(0).any() or y.mod(1).ne(0).any():
            raise DataAvailabilityError("Les consommations observées doivent être des comptes non négatifs")
        cal = pd.read_parquet(calendrier)
        cal["periode"] = pd.to_datetime(cal.mois, format="%Y-%m")
        cal = cal.rename(columns={k.removeprefix("cal__"): k for k in self.calendars})
        if cal.periode.duplicated().any():
            raise DataAvailabilityError("Calendrier mensuel dupliqué")
        self.calendar = cal.set_index("periode")[self.calendars].astype(float).sort_index()
        historique = self.frame.groupby("periode")[self.calendars]
        if historique.nunique(dropna=False).gt(1).any().any():
            raise DataAvailabilityError("Les calendriers divergent entre les classes ATC3")
        ancien = historique.first()
        comparable = self.calendar.reindex(ancien.index)
        if not np.allclose(ancien, comparable, equal_nan=True, rtol=1e-12, atol=1e-12):
            raise DataAvailabilityError("Le calendrier diverge de celui utilisé pour entraîner l'adaptateur")
        self.series = self.frame.set_index(["atc3", "periode"]).sort_index()
        self.volumes = self.frame.set_index(["periode", "atc3"]).nombre_boites
        observes = self.frame.loc[self.frame.nombre_boites.notna()]
        self.coverage = observes.groupby("atc3").periode.agg(["min", "max"])
        if set(self.coverage.index) != set(c["atc3"]):
            raise DataAvailabilityError("Une classe ATC3 ne contient aucune consommation observée")

    def selection(self, classes=None, horizons=None):
        c = self.config.values
        if isinstance(horizons, bool):
            raise DataAvailabilityError("Un horizon doit être un nombre de mois")
        classes = c["atc3"] if classes is None else [classes] if isinstance(classes, str) else list(classes)
        horizons = c["horizons"] if horizons is None else [horizons] if type(horizons) is int else list(horizons)
        if not classes or len(set(classes)) != len(classes) or not set(classes).issubset(c["atc3"]):
            raise DataAvailabilityError("Sélection de classes ATC3 vide, dupliquée ou inconnue")
        if not horizons or len(set(horizons)) != len(horizons) or any(type(h) is not int or h not in c["horizons"] for h in horizons):
            raise DataAvailabilityError("Horizons autorisés : 1, 3 et 6 mois")
        return classes, sorted(horizons)

    def limits(self, classes=None, horizons=None, now=None):
        classes, horizons = self.selection(classes, horizons)
        maintenant = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
        if maintenant.tzinfo is None:
            maintenant = maintenant.tz_localize("Europe/Paris")
        dernier_clos = maintenant.tz_convert("Europe/Paris").tz_localize(None).to_period("M").start_time - pd.DateOffset(months=1)
        debut = max(self.coverage.loc[classes, "min"].max(), self.calendar.index.min()) + pd.DateOffset(months=self.config.values["context_length"] - 1)
        fin = min(self.coverage.loc[classes, "max"].min() + pd.DateOffset(months=self.config.values["medicam_lag"]),
                  self.calendar.index.max() - pd.DateOffset(months=max(horizons)), dernier_clos)
        return {"origine_min": debut.strftime("%Y-%m"), "origine_max": fin.strftime("%Y-%m"),
            "dernier_mois_medicam_fichiers": self.coverage.loc[classes, "max"].min().strftime("%Y-%m"),
            "fin_calendrier": self.calendar.index.max().strftime("%Y-%m"), "horizons": horizons}

    def prepare(self, origine, classes=None, horizons=None, now=None):
        if not isinstance(origine, str) or not re.fullmatch(r"\d{4}-\d{2}", origine):
            raise DataAvailabilityError("Origine attendue au format AAAA-MM")
        try:
            mois = pd.Period(origine, freq="M").start_time
        except ValueError as e:
            raise DataAvailabilityError("Mois d'origine invalide") from e
        classes, horizons = self.selection(classes, horizons)
        limites = self.limits(classes, horizons, now)
        if not limites["origine_min"] <= origine <= limites["origine_max"]:
            raise DataAvailabilityError(f"Origine {origine} incompatible : intervalle {limites['origine_min']} à {limites['origine_max']} pour ces horizons ; Medic’AM jusqu'à {limites['dernier_mois_medicam_fichiers']}, calendrier jusqu'à {limites['fin_calendrier']}")
        c = self.config.values
        fin_connue = mois - pd.DateOffset(months=c["medicam_lag"])
        instant = (mois + pd.offsets.MonthBegin()).tz_localize("Europe/Paris").tz_convert("UTC")
        dates = pd.date_range(end=mois, periods=c["context_length"], freq="MS")
        dates_futures = pd.date_range(mois + pd.offsets.MonthBegin(), periods=max(horizons), freq="MS")
        historique_cal = self.calendar.reindex(dates)
        futur = self.calendar.reindex(dates_futures)
        if not np.isfinite(historique_cal).all().all() or not np.isfinite(futur).all().all():
            raise DataAvailabilityError("Calendrier manquant dans le contexte ou dans les mois à prévoir")
        entrees, contextes, qualite = [], [], {}
        for atc3 in classes:
            contexte = self.series.loc[atc3].reindex(dates).copy()
            accessible = dates <= fin_connue
            if not np.isfinite(contexte.loc[accessible, "nombre_boites"]).all():
                raise DataAvailabilityError(f"Consommations {atc3} absentes avant ou au dernier mois connu {fin_connue:%Y-%m}")
            contexte.loc[~accessible, "nombre_boites"] = np.nan
            for k in self.calendars:
                contexte[k] = historique_cal[k]
            past = {k: contexte[k].to_numpy(np.float32) for k in self.covariates}
            entrees.append({"target": contexte.nombre_boites.to_numpy(np.float32), "past_covariates": past,
                "future_covariates": {k: futur[k].to_numpy(np.float32) for k in self.calendars}})
            observables = [k for k in self.covariates if k not in self.calendars]
            qualite[atc3] = {"mois_medicam_masques": int((~accessible).sum()),
                "valeurs_exogenes_manquantes": int(contexte[observables].isna().sum().sum()),
                "couverture_exogenes": {k: int(contexte[k].notna().sum()) for k in observables}}
            contexte = contexte.reset_index(names="periode")
            contexte["atc3"] = atc3
            contextes.append(contexte)
        lignes = [{"atc3": atc3, "horizon": h, "cible_mois": mois + pd.DateOffset(months=h),
            "dernier_mois_medicam": fin_connue, "retard_medicam": c["medicam_lag"]} for atc3 in classes for h in horizons]
        naive = pd.DataFrame(lignes)
        reference = naive_saisonniere(naive, self.volumes)
        if not np.isfinite(reference.prediction_boites).all() or not reference.available_at_reference.le(instant).all():
            raise DataAvailabilityError("Référence saisonnière absente ou indisponible à l'origine")
        naive["prevision_naive"] = reference.prediction_boites
        naive["mois_reference_naive"] = reference.mois_utilise
        naive["available_at_reference_naive"] = reference.available_at_reference
        return PreparedForecast(entrees, classes, horizons, mois, instant, fin_connue,
            pd.concat(contextes, ignore_index=True), futur.reset_index(names="periode"), naive, qualite)
