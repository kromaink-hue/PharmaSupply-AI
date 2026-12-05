"""Normalisation contrôlée des intervalles de vacances et des jours sans classe."""

import unicodedata

import numpy as np
import pandas as pd

from pharmasupply.pharmademand.asof import as_utc

ZONES = ("Zone A", "Zone B", "Zone C")
POPULATIONS = ("-", "Élèves", "Elèves")


def normalise(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text).lower()) if not unicodedata.combining(c)
    )


def kind_of(description: str) -> str | None:
    text = normalise(description)
    if "pont" in text:
        return "pont"
    if "rentree" in text:
        return "rentree"
    if "vacances" not in text:
        return None
    return next(
        (kind for kind in ("toussaint", "noel", "hiver", "printemps", "ete") if kind in text), None
    )


def local_date(value) -> pd.Timestamp:
    return as_utc(value).tz_convert("Europe/Paris").tz_localize(None).normalize()


def normalized_intervals(records: list, zone: str, label: str) -> tuple[list[dict], list[dict]]:
    """Un pont ponctuel dure un jour ; seul un début d’été peut attendre une rentrée."""
    selected = [
        r
        for r in records
        if r.get("zones") == zone
        and r.get("annee_scolaire") == label
        and r.get("population") in POPULATIONS
    ]
    intervals, issues = [], []
    for row in selected:
        kind = kind_of(row.get("description", ""))
        if kind is None or kind == "rentree":
            continue
        first, last = local_date(row["start_date"]), local_date(row["end_date"])
        if last < first:
            issues.append({"start": first, "end": last, "reason": "invalid_source_interval"})
            continue
        if last == first:
            if kind == "pont":
                last = first + pd.Timedelta(days=1)
            elif kind == "ete":
                resumptions = [
                    local_date(r["start_date"])
                    for r in records
                    if r.get("zones") == zone
                    and r.get("location") == row.get("location")
                    and r.get("population") in POPULATIONS
                    and kind_of(r.get("description", "")) == "rentree"
                    and local_date(r["start_date"]).year == first.year
                    and local_date(r["start_date"]) > first
                ]
                if not resumptions:
                    issues.append(
                        {"start": first, "end": None, "reason": "vacation_end_not_published"}
                    )
                    continue
                last = min(resumptions)
            else:
                issues.append(
                    {"start": first, "end": None, "reason": "zero_length_vacation_unresolved"}
                )
                continue
        intervals.append({"kind": kind, "start": first, "end": last, "school_year": label})
    # Les doublons d’académies ne multiplient pas les journées.
    unique = {(r["kind"], r["start"], r["end"]): r for r in intervals}
    return list(unique.values()), issues


def school_days(start: pd.Timestamp, end: pd.Timestamp, records: list) -> tuple[float | None, str]:
    """Proxy ABC en jours calendaires sans cours, élèves sans cours le samedi."""
    daily = pd.date_range(start, end - pd.Timedelta(days=1), freq="D")
    year = start.year if start.month >= 9 else start.year - 1
    label = f"{year}-{year + 1}"
    totals = []
    for zone in ZONES:
        selected = [
            r
            for r in records
            if r.get("zones") == zone
            and r.get("annee_scolaire") == label
            and r.get("population") in POPULATIONS
        ]
        # Vérifier les catégories annoncées, y compris un début d’été encore sans fin.
        kinds = {kind_of(r.get("description", "")) for r in selected}
        if not {"toussaint", "noel", "hiver", "printemps", "ete"}.issubset(kinds):
            return None, "school_year_coverage_incomplete"
        intervals, issues = normalized_intervals(records, zone, label)
        for issue in issues:
            if issue["reason"] == "invalid_source_interval" or issue["start"] < end:
                return None, issue["reason"]
        if start.month == 9:
            # Le début de septembre peut encore appartenir aux vacances d’été précédentes.
            prior, prior_issues = normalized_intervals(records, zone, f"{year - 1}-{year}")
            prior_summer = [r for r in prior if r["kind"] == "ete"]
            rentrée = [
                local_date(r["start_date"])
                for r in selected
                if kind_of(r.get("description", "")) == "rentree"
                and local_date(r["start_date"]).year == year
            ]
            needs_previous = not rentrée or min(rentrée) > start
            if needs_previous and not prior_summer:
                return None, "previous_summer_not_covered"
            if needs_previous and any(
                i["reason"] == "vacation_end_not_published" for i in prior_issues
            ):
                return None, "previous_summer_end_unknown"
            intervals += prior_summer
        mask = np.zeros(len(daily), dtype=bool)
        for row in intervals:
            mask |= (daily >= row["start"]) & (daily < row["end"])
        totals.append(int(mask.sum()))
    return float(np.mean(totals)), "abc_equal_weight_calendar_days_proxy_v2"


def audit_reference(records: list, reference: dict) -> dict:
    """Compare les dates du portail à la transcription du ministère, sans écraser le brut."""
    checked = []
    for expected in reference["intervals"]:
        intervals, _ = normalized_intervals(records, expected["zone"], reference["annee_scolaire"])
        matches = [r for r in intervals if r["kind"] == expected["kind"]]
        target = (pd.Timestamp(expected["start"]), pd.Timestamp(expected["end"]))
        actual = {(r["start"], r["end"]) for r in matches}
        if actual != {target}:
            raise ValueError(
                f"Dates scolaires différentes de la référence ministérielle : {expected['zone']}, {expected['kind']}"
            )
        checked.append({**expected, "match": True})
    for zone in ZONES:
        intervals, _ = normalized_intervals(records, zone, reference["annee_scolaire"])
        summers = [r for r in intervals if r["kind"] == "ete"]
        if {r["start"] for r in summers} != {pd.Timestamp(reference["summer_start"])}:
            raise ValueError(f"Début d’été différent de la référence : {zone}")
    return {
        "source": reference["source"],
        "school_year": reference["annee_scolaire"],
        "intervals_checked": checked,
        "summer_start_checked": True,
        "summer_end_checked": False,
    }
