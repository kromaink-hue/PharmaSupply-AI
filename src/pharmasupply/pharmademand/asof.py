"""Filtrage temporel strict ou hypothèse explicite de retard Medic’AM."""

import pandas as pd


def as_utc(value) -> pd.Timestamp:
    """Une date sans fuseau désigne minuit Europe/Paris."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Date de prévision absente")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Europe/Paris")
    return stamp.tz_convert("UTC")


def medicam_asof(frame: pd.DataFrame, origin, *, lag_months: int | None = None) -> pd.DataFrame:
    """Exclut les dates inconnues par défaut ; ne modifie pas les dates sources."""
    if lag_months is not None and (
        isinstance(lag_months, bool) or not isinstance(lag_months, int) or lag_months < 0
    ):
        raise ValueError("Retard en mois entier positif ou nul attendu")
    result = frame.copy()
    period = pd.to_datetime(result["mois"], format="%Y-%m", errors="raise")
    known = pd.to_datetime(result["available_at"], utc=True, errors="raise")
    result["available_at_effective"] = known
    result["availability_policy"] = "documented_or_excluded"
    if lag_months is not None:
        unknown = known.isna()
        assumed = (
            (period + pd.offsets.MonthEnd(lag_months + 1))
            .dt.tz_localize("Europe/Paris")
            .dt.tz_convert("UTC")
        )
        result.loc[unknown, "available_at_effective"] = assumed[unknown]
        result.loc[unknown, "availability_policy"] = f"assumed_month_end_lag_{lag_months}"
    finished = (
        (period + pd.offsets.MonthBegin(1)).dt.tz_localize("Europe/Paris").dt.tz_convert("UTC")
    )
    cutoff = as_utc(origin)
    mask = (
        result.available_at_effective.notna()
        & result.available_at_effective.le(cutoff)
        & finished.le(cutoff)
    )
    result = result.loc[mask].copy()
    if result.duplicated(["mois", "atc3"]).any():
        raise ValueError("Révisions Medic’AM à arbitrer avant utilisation")
    return result.sort_values(["atc3", "mois"]).reset_index(drop=True)
