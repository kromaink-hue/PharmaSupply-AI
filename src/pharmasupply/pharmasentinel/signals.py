"""Canal numérique PharmaSentinel ; aucun appel Gemma ni correction d’alerte."""

import hashlib
from datetime import timedelta

import pandas as pd

from pharmasupply.pharmademand.asof import as_utc
from pharmasupply.schemas.signals import validate_signals


def signals_asof(frame: pd.DataFrame, origin) -> pd.DataFrame:
    """Garde la dernière version disponible de chaque mesure, puis filtre sa qualité."""
    valid = validate_signals(frame)
    if valid.empty:
        return valid
    cutoff = as_utc(origin)
    available = pd.to_datetime(valid.available_at, utc=True)
    ended = pd.to_datetime(valid.periode_fin).dt.tz_localize("Europe/Paris").dt.tz_convert("UTC")
    selected = valid.loc[available.notna() & available.le(cutoff) & ended.le(cutoff)].copy()
    if selected.empty:
        return selected
    selected["_available"] = pd.to_datetime(selected.available_at, utc=True)
    selected["_retrieved"] = pd.to_datetime(selected.retrieved_at, utc=True)
    keys = ["indicateur", "periode", "territoire"]
    ties = selected.duplicated(keys + ["_available", "_retrieved"], keep=False)
    for _, group in selected.loc[ties].groupby(keys + ["_available", "_retrieved"]):
        if group.valeur.nunique(dropna=False) > 1:
            raise ValueError("Versions contradictoires au même instant")
    selected = selected.sort_values(["_available", "_retrieved"]).drop_duplicates(keys, keep="last")
    # Ne pas ressusciter une ancienne valeur si sa dernière révision disponible est manquante.
    return (
        selected.loc[selected.qualite.eq("verified_snapshot") & selected.valeur.notna()]
        .drop(columns=["_available", "_retrieved"])
        .reset_index(drop=True)
    )


def monthly_signals(frame: pd.DataFrame, origin) -> pd.DataFrame:
    """Moyenne des taux hebdomadaires pondérée par jours ; aucun taux mensuel inventé."""
    weeks = signals_asof(frame, origin)
    if weeks.empty:
        return weeks
    days = []
    for row in weeks.to_dict("records"):
        if row["unite"] != "cas_pour_100000_par_semaine":
            raise ValueError("Unité hebdomadaire non compatible")
        first = pd.Timestamp(row["periode_debut"])
        last = pd.Timestamp(row["periode_fin"])
        if (last - first).days != 7:
            raise ValueError("Une observation doit couvrir une semaine complète")
        for day in pd.date_range(first, last - timedelta(days=1), freq="D"):
            days.append({**row, "_day": day, "_month": day.strftime("%Y-%m")})
    daily = pd.DataFrame(days)
    if daily.duplicated(["indicateur", "territoire", "_day"]).any():
        raise ValueError("Semaines qui se chevauchent")
    rows = []
    for (indicator, territory, month), group in daily.groupby(
        ["indicateur", "territoire", "_month"]
    ):
        start = pd.Period(month, freq="M").start_time
        end = start + pd.offsets.MonthBegin(1)
        complete = group._day.nunique() == start.days_in_month
        if group.definition.nunique() != 1:
            raise ValueError("Définitions différentes dans le même mois")
        first = group.iloc[0].to_dict()
        hashes = sorted(group.source_hash.unique())
        first.update(
            {
                "indicateur": indicator + "_moyenne_hebdo_ponderee_jours",
                "periode": month,
                "valeur": float(group.valeur.mean()) if complete else None,
                "qualite": "verified_snapshot" if complete else "incomplete",
                "unite": "moyenne_du_taux_hebdomadaire_pour_100000",
                "territoire": territory,
                "periode_debut": start.date().isoformat(),
                "periode_fin": end.date().isoformat(),
                "available_at": max(group.available_at, key=as_utc),
                "retrieved_at": max(group.retrieved_at, key=as_utc),
                "source_hash": hashes[0]
                if len(hashes) == 1
                else hashlib.sha256("|".join(hashes).encode()).hexdigest(),
                "source_version": "|".join(sorted(group.source_version.unique())),
                "definition": first["definition"]
                + " Agrégation : moyenne des taux hebdomadaires pondérée par jours calendaires, mois complet uniquement.",
            }
        )
        rows.append({k: first[k] for k in frame.columns})
    return validate_signals(pd.DataFrame(rows))


def health_features_asof(signals: pd.DataFrame, origin, expected_schema: dict) -> pd.DataFrame:
    """Contrat à figer avec l’entraînement ; dernière mesure admissible, sinon manque explicite."""
    if not expected_schema:
        raise ValueError("Schéma des indicateurs entraînés attendu ; aucune activation implicite")
    available = signals_asof(signals, origin)
    rows = []
    for indicator, spec in expected_schema.items():
        group = available.loc[available.indicateur.eq(indicator)].copy()
        if not group.empty:
            if (
                not group.unite.eq(spec["unite"]).all()
                or not group.territoire.eq(spec["territoire"]).all()
            ):
                raise ValueError("Unité ou territoire différent du schéma du modèle")
            if not group.definition.eq(spec["definition"]).all():
                raise ValueError("Définition différente de celle attendue par le modèle")
            group = group.sort_values("periode_fin")
        if group.empty:
            rows.append(
                {
                    "indicateur": indicator,
                    "valeur": None,
                    "missing": True,
                    "periode": None,
                    "available_at": None,
                    "age_jours": None,
                }
            )
        else:
            row = group.iloc[-1]
            rows.append(
                {
                    "indicateur": indicator,
                    "valeur": row.valeur,
                    "missing": False,
                    "periode": row.periode,
                    "available_at": row.available_at,
                    "age_jours": (as_utc(origin) - as_utc(row.available_at)).total_seconds()
                    / 86400,
                }
            )
    return pd.DataFrame(rows)
