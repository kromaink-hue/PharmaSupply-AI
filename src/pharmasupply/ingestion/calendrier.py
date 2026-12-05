"""Sources calendaires officielles, avec reconstruction historique explicitement qualifiée."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from pharmasupply.infrastructure.snapshots import snapshot
from pharmasupply.ingestion.school_calendar import audit_reference, school_days
from pharmasupply.pharmademand.asof import as_utc

HOLIDAYS = "https://calendrier.api.gouv.fr/jours-feries/metropole.json"
SCHOOL = "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/fr-en-calendrier-scolaire/exports/json"
ZONES = ("Zone A", "Zone B", "Zone C")


def collect_calendar(root: Path, session: requests.Session, *, offline: bool = False) -> dict:
    raw = root / "data/raw/calendrier"
    if offline:
        candidates = sorted(
            p
            for p in raw.glob("*")
            if (p / "holidays.json").exists() and (p / "school.json").exists()
        )
        if not candidates:
            raise FileNotFoundError("Aucun snapshot calendaire complet")
        folder = candidates[-1]
    else:
        folder = raw / datetime.now(UTC).strftime("%Y%m%d")
    result = {}
    for name, url in [("holidays", HOLIDAYS), ("school", SCHOOL)]:
        path = folder / f"{name}.json"
        if offline and not path.exists():
            raise FileNotFoundError(path)
        proof = snapshot(session, url, path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if name == "holidays" and (not isinstance(data, dict) or not data):
            raise ValueError("Schéma jours fériés inconnu")
        if name == "school" and (not isinstance(data, list) or not data):
            raise ValueError("Schéma calendrier scolaire inconnu")
        result[name] = {"data": data, "proof": proof}
    reference_path = root / "config/calendrier_scolaire_reference_2026_2027.json"
    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding="utf-8-sig"))
        audit = audit_reference(result["school"]["data"], reference)
        result["school"]["reference"] = reference
        result["school"]["proof"] = {
            **result["school"]["proof"],
            "reference_hash": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "reference_verified_at": reference["verified_at"],
            "reference_audit": audit,
        }
    return result


def calendar_features(months, origin, sources: dict, *, policy: str = "strict") -> pd.DataFrame:
    """Month/cycles connus ; fériés/vacances seulement si disponibles ou reconstruction déclarée."""
    if policy not in ("strict", "retrospective_current_calendar"):
        raise ValueError("Politique calendaire inconnue")
    cutoff = as_utc(origin)
    holidays = sources["holidays"]
    school = sources["school"]
    h_dates = pd.to_datetime(list(holidays["data"]), format="%Y-%m-%d")
    rows = []
    for month in months:
        start = pd.Period(month, freq="M").start_time
        end = start + pd.offsets.MonthBegin(1)
        h_known = as_utc(holidays["proof"]["retrieved_at"]) <= cutoff
        school_known_from = max(
            as_utc(school["proof"]["retrieved_at"]),
            as_utc(school["proof"].get("reference_verified_at", school["proof"]["retrieved_at"])),
        )
        s_known = school_known_from <= cutoff
        h_allowed = h_known or policy == "retrospective_current_calendar"
        s_allowed = s_known or policy == "retrospective_current_calendar"
        h_year_covered = (h_dates.year == start.year).any()
        h_count = (
            int(((h_dates >= start) & (h_dates < end)).sum())
            if h_allowed and h_year_covered
            else None
        )
        vac, quality = (
            school_days(start, end, school["data"])
            if s_allowed
            else (None, "not_available_at_origin")
        )
        rows.append(
            {
                "mois": start.strftime("%Y-%m"),
                "mois_sin": float(np.sin(2 * np.pi * start.month / 12)),
                "mois_cos": float(np.cos(2 * np.pi * start.month / 12)),
                "jours_feries": h_count,
                "vacances_jours_moyenne_abc": vac,
                "vacances_fraction_jours_zones_abc": None
                if vac is None
                else vac / start.days_in_month,
                "jours_feries_qualite": "snapshot_known"
                if h_count is not None and h_known
                else ("retrospective_current_calendar" if h_count is not None else "unavailable"),
                "vacances_qualite": quality
                if s_known
                else ("retrospective_current_calendar:" + quality if s_allowed else quality),
                "calendar_policy": policy,
                "origin": cutoff.isoformat(),
                "holidays_source_hash": holidays["proof"]["sha256"],
                "school_source_hash": school["proof"]["sha256"],
                "holidays_available_at": holidays["proof"]["retrieved_at"],
                "school_available_at": school_known_from.isoformat(),
                "school_reference_hash": school["proof"].get("reference_hash"),
                "vacances_definition": "jours calendaires sans cours inclus dans vacances/ponts ; départ samedi inclus, reprise exclue ; proxy ABC non pondéré par population",
            }
        )
    return pd.DataFrame(rows)
