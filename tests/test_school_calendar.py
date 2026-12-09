"""Régressions des dates scolaires : pont ponctuel et été à cheval sur septembre."""

import json
from pathlib import Path

import pandas as pd
import pytest

from pharmasupply.ingestion.school_calendar import (
    audit_reference,
    normalized_intervals,
    school_days,
)


def reference_records():
    root = Path(__file__).resolve().parents[1]
    reference = json.loads(
        (root / "config/calendrier_scolaire_reference_2026_2027.json").read_text(encoding="utf-8")
    )
    rows = []
    for item in reference["intervals"]:
        # Événement ponctuel dans le portail : début et fin du pont sont égaux.
        end = item["start"] if item["kind"] == "pont" else item["end"]
        rows.append(
            {
                "zones": item["zone"],
                "annee_scolaire": "2026-2027",
                "population": "-",
                "description": "Pont de l’Ascension"
                if item["kind"] == "pont"
                else "Vacances " + item["kind"],
                "start_date": item["start"] + "T00:00:00+01:00",
                "end_date": end + "T00:00:00+01:00",
            }
        )
    for zone in ["Zone A", "Zone B", "Zone C"]:
        rows.append(
            {
                "zones": zone,
                "annee_scolaire": "2026-2027",
                "population": "Élèves",
                "description": "Vacances été",
                "start_date": "2027-07-03T00:00:00+02:00",
                "end_date": "2027-09-02T00:00:00+02:00",
            }
        )
    return rows, reference


def test_pont_point_is_one_day_not_until_school_return():
    records, _ = reference_records()
    for zone in ["Zone A", "Zone B", "Zone C"]:
        intervals, issues = normalized_intervals(records, zone, "2026-2027")
        bridge = next(r for r in intervals if r["kind"] == "pont")
        assert bridge["start"] == pd.Timestamp("2027-05-07")
        assert bridge["end"] == pd.Timestamp("2027-05-08")
        assert not issues
    # Zone B a également les 1er et 2 mai en vacances de printemps.
    assert school_days(pd.Timestamp("2027-05-01"), pd.Timestamp("2027-06-01"), records)[
        0
    ] == pytest.approx(5 / 3)


def test_reference_matches_all_15_intervals_and_checks_conflicts():
    records, reference = reference_records()
    assert len(audit_reference(records, reference)["intervals_checked"]) == 15
    records[0]["start_date"] = "2026-10-18T00:00:00+02:00"
    with pytest.raises(ValueError, match="référence"):
        audit_reference(records, reference)


def test_september_includes_previous_school_year_summer():
    records, _ = reference_records()
    for zone in ["Zone A", "Zone B", "Zone C"]:
        # Une année suivante complète dont les vacances propres commencent après septembre.
        for kind, first, last in [
            ("toussaint", "2027-10-23", "2027-11-08"),
            ("noel", "2027-12-18", "2028-01-03"),
            ("hiver", "2028-02-01", "2028-02-15"),
            ("printemps", "2028-04-01", "2028-04-15"),
            ("été", "2028-07-01", "2028-09-01"),
        ]:
            records.append(
                {
                    "zones": zone,
                    "annee_scolaire": "2027-2028",
                    "population": "-",
                    "description": "Vacances " + kind,
                    "start_date": first,
                    "end_date": last,
                }
            )
        records.append(
            {
                "zones": zone,
                "annee_scolaire": "2027-2028",
                "population": "Élèves",
                "description": "Rentrée élèves",
                "start_date": "2027-09-02",
                "end_date": "2027-09-02",
            }
        )
    days, _ = school_days(pd.Timestamp("2027-09-01"), pd.Timestamp("2027-10-01"), records)
    assert days == 1  # Le 1er septembre appartient à l’été précédent.


def test_teacher_dates_and_duplicate_academies_do_not_change_result():
    records, _ = reference_records()
    first = school_days(pd.Timestamp("2027-01-01"), pd.Timestamp("2027-02-01"), records)[0]
    teachers = [{**r, "population": "Enseignants", "end_date": "2027-12-31"} for r in records]
    second = school_days(
        pd.Timestamp("2027-01-01"), pd.Timestamp("2027-02-01"), records * 2 + teachers
    )[0]
    assert first == second == 3
