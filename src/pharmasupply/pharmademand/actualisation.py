"""Inférence à date réelle, mêmes poids et six pas futurs que le pilote LoRA."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from pharmasupply.application.jobs import ecrire, lire
from pharmasupply.pharmademand.donnees_moteur import DataAvailabilityError, PreparedForecast
from pharmasupply.pharmademand.moteur import ForecastResult, PharmaDemandEngine, software_versions

PROTOCOL = "date-reelle-contexte-masque-v1"
FOLDER = "data/processed/pharmademand_actualisation27"


def date_paris(value=None):
    stamp = pd.Timestamp(value if value is not None else datetime.now(ZoneInfo("Europe/Paris")))
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Europe/Paris")
    return stamp.tz_convert("Europe/Paris")


def echeances(value=None):
    date = date_paris(value)
    month = date.tz_localize(None).to_period("M")
    return {"date_reference": date.date().isoformat(), "timezone": "Europe/Paris",
            "origine": str(month), "echeances": [{"horizon": h, "mois_cible": str(month + h)} for h in [1, 3, 6]]}


def calendrier_etendu(root, data, end):
    """Ajouter des mois connus, sans réécrire le calendrier historique entraîné."""
    if end <= data.calendar.index.max():
        return data.calendar
    root = Path(root)
    raw = root / "data/raw/referentiels27/calendrier"
    raw.mkdir(parents=True, exist_ok=True)
    school_path = root / "data/raw/vacances_scolaires/par_zones_datagouv/b39dc07a91dd9c9a2f73f93ad90f9d59e9d73ead/vacances_zones.csv"
    school = pd.read_csv(school_path, parse_dates=["date"]).set_index("date")
    rows, proofs = [], []
    for year in range(data.calendar.index.max().year + 1, end.year + 1):
        path = raw / f"metropole_{year}.json"
        if not path.exists():
            url = f"https://calendrier.api.gouv.fr/jours-feries/metropole/{year}.json"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            values = response.json()
            if not values or any(pd.Timestamp(x).year != year for x in values):
                raise DataAvailabilityError("Calendrier officiel des jours fériés indisponible.")
            ecrire(path, values)
            ecrire(path.with_suffix(".source.json"), {"url": url, "consulte_le": date_paris().isoformat(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        holidays = pd.to_datetime(list(lire(path)))
        proofs.append(lire(path.with_suffix(".source.json")))
        for month in pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS"):
            days = pd.date_range(month, month + pd.offsets.MonthEnd(), freq="D")
            vacation = school.reindex(days)[["vacances_zone_a", "vacances_zone_b", "vacances_zone_c"]]
            if vacation.isna().any().any():
                raise DataAvailabilityError("Calendrier scolaire publié insuffisant pour les mois demandés.")
            rows.append({"periode": month, "cal__mois_sin": np.sin(2 * np.pi * month.month / 12),
                "cal__mois_cos": np.cos(2 * np.pi * month.month / 12), "cal__jours_mois": len(days),
                "cal__jours_feries_hors_weekend": int(((holidays >= month) & (holidays <= days[-1]) & (holidays.dayofweek < 5)).sum()),
                "cal__vacances_fraction_moyenne_abc": float(vacation.astype(float).mean().mean())})
    extension = pd.DataFrame(rows).set_index("periode")[data.calendars]
    folder = root / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    extension.to_parquet(folder / "calendrier_extension.parquet")
    ecrire(folder / "calendrier_sources.json", {"feries": proofs, "vacances_source": school_path.relative_to(root).as_posix(),
           "vacances_sha256": hashlib.sha256(school_path.read_bytes()).hexdigest(), "historique_modifie": False})
    return pd.concat([data.calendar, extension]).sort_index()


def preparer(engine, reference=None, classes=None, horizons=None):
    data, c = engine.data, engine.config.values
    classes, horizons = data.selection(classes, horizons)
    date = date_paris(reference)
    origin = date.tz_localize(None).to_period("M").start_time
    dates = pd.date_range(end=origin, periods=c["context_length"], freq="MS")
    future = pd.date_range(origin + pd.offsets.MonthBegin(), periods=max(horizons), freq="MS")
    calendar = calendrier_etendu(engine.config.root, data, future.max())
    past_cal, future_cal = calendar.reindex(dates), calendar.reindex(future)
    if not np.isfinite(past_cal).all().all() or not np.isfinite(future_cal).all().all():
        raise DataAvailabilityError("Calendrier connu incomplet.")
    inputs, contexts, quality, last_known = [], [], {}, {}
    for code in classes:
        series = data.series.loc[code]
        available = (series.index + pd.offsets.MonthBegin(c["medicam_lag"] + 1)).tz_localize("Europe/Paris") <= date
        if hasattr(engine,'pharma_availability'):
            first_seen=engine.pharma_availability
            mask=first_seen.loc[code].reindex(series.index) if code in first_seen.index.get_level_values(0) else pd.Series(index=series.index,dtype='datetime64[ns, UTC]')
            available &= (mask.isna() | mask.le(date.tz_convert('UTC'))).to_numpy()
        known = series.loc[available & series.nombre_boites.notna()]
        if known.empty:
            raise DataAvailabilityError("Historique de consommation indisponible.")
        cutoff = known.index.max()
        context = series.reindex(dates).copy()
        context.loc[context.index > cutoff, "nombre_boites"] = np.nan
        for key in data.covariates:
            if key not in data.calendars:
                # Une mesure du mois en cours n'est jamais anticipée.
                context.loc[context.index >= origin, key] = np.nan
        for key in data.calendars:
            context[key] = past_cal[key]
        gap = origin.to_period("M").ordinal - cutoff.to_period("M").ordinal
        if context.nombre_boites.notna().sum() < 6:
            raise DataAvailabilityError("Historique trop ancien : moins de six observations dans le contexte entraîné.")
        if context.loc[context.index <= cutoff, "nombre_boites"].isna().any():
            raise DataAvailabilityError("L'historique observé contient une absence intérieure non résolue.")
        inputs.append({"target": context.nombre_boites.to_numpy(np.float32),
            "past_covariates": {key: context[key].to_numpy(np.float32) for key in data.covariates},
            "future_covariates": {key: future_cal[key].to_numpy(np.float32) for key in data.calendars}})
        quality[code] = {"mois_medicam_masques": int(context.nombre_boites.isna().sum()),
                         "retard_reel_mois": gap, "derniere_consommation_connue": cutoff.strftime("%Y-%m")}
        last_known[code] = cutoff
        contexts.append(context.reset_index(names="periode").assign(atc3=code))
    prepared = PreparedForecast(inputs, classes, horizons, origin, date.tz_convert("UTC"), min(last_known.values()),
        pd.concat(contexts, ignore_index=True), future_cal.reset_index(names="periode"), pd.DataFrame(), quality)
    return prepared


def prevoir_actuel(engine, reference=None, classes=None, horizons=None):
    prepared = preparer(engine, reference, classes, horizons)
    c, root = engine.config.values, engine.config.root
    # EngineConfig et ChronosCPUPredictor vérifient le contrat et le checkpoint déjà validés.
    # Les horizons restent 1/3/6 et prediction_length <= 6 : aucune extension récursive.
    arrays = engine.predictor.predict(prepared)
    rows = []
    for i, code in enumerate(prepared.classes):
        q = np.asarray(arrays[i], dtype=float)
        if q.shape != (1, max(prepared.horizons), 3) or not np.isfinite(q).all() or (np.diff(q, axis=-1) < 0).any():
            raise DataAvailabilityError("Quantiles Chronos invalides ; aucun remplacement par une autre méthode.")
        for h in prepared.horizons:
            values = np.maximum(q[0, h - 1], 0)
            target = prepared.origin_month + pd.DateOffset(months=h)
            cutoff = pd.Timestamp(prepared.quality[code]["derniere_consommation_connue"])
            rows.append({"atc3": code, "horizon": h, "mois_cible": target.strftime("%Y-%m"),
                "date_reference": date_paris(reference).date().isoformat(), "origine_prevision": prepared.origin_month.strftime("%Y-%m"),
                "derniere_consommation_connue": cutoff.strftime("%Y-%m"),
                "horizon_from_last_observed": prepared.quality[code]["retard_reel_mois"] + h,
                "prevision_boites": float(values[1]), "prevision_mediane": float(values[1]),
                "p10": float(values[0]), "p90": float(values[2]), "statut_inference": "chronos_ok",
                "modele_id": c["model_id"], "modele_utilise": "Chronos-2 Small + LoRA",
                "adaptateur_version": c["adapter_version"], "adaptateur_sha256": c["adapter_hashes"]["adapter_model.safetensors"],
                "quantiles_calibres": False, "raison_repli": None})
    frame = pd.DataFrame(rows)
    provenance = {"configuration": c, "adapter_version": c["adapter_version"], "protocole": PROTOCOL,
        "date_reference": date_paris(reference).date().isoformat(), "timezone": "Europe/Paris",
        "cree_le_utc": pd.Timestamp.now(tz="UTC").isoformat(), "qualite_contexte": prepared.quality,
        "sources_sha256": engine.data.hashes, "versions": software_versions(), "entrainement_execute": False,
        "effectifs_statuts": {"chronos_ok": len(frame)}, "modele": engine.predictor.trace,
        "projection_indicative": True, "validation_modele": "Notebooks 16 et 17 existants ; aucun benchmark relancé par l'application",
        "retard_superieur_au_protocole_initial": any(q["retard_reel_mois"] > c["medicam_lag"] for q in prepared.quality.values())}
    return ForecastResult(frame, provenance, prepared.context, prepared.future_calendar)
