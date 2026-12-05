"""Contrôles de non-fuite temporelle, contrats et agrégations sans réseau."""

from datetime import date, timedelta

import pandas as pd
import pytest
from pydantic import ValidationError

from pharmasupply.ingestion.calendrier import calendar_features, school_days
from pharmasupply.pharmademand.asof import medicam_asof
from pharmasupply.pharmasentinel.signals import health_features_asof, monthly_signals, signals_asof
from pharmasupply.schemas.signals import SignalNumerique, validate_signals


def signal(
    start="2025-01-06",
    value=100,
    available="2025-03-01T00:00:00Z",
    quality="verified_snapshot",
    hashchar="a",
):
    first = date.fromisoformat(start)
    year, week, _ = first.isocalendar()
    return {
        "indicateur": "incidence_test",
        "periode": f"{year}-W{week:02d}",
        "valeur": value,
        "source": "https://example.test/source",
        "available_at": available,
        "qualite": quality,
        "unite": "cas_pour_100000_par_semaine",
        "territoire": "FR-metropole",
        "periode_debut": start,
        "periode_fin": (first + timedelta(days=7)).isoformat(),
        "retrieved_at": available or "2025-01-01T00:00:00Z",
        "source_hash": hashchar * 64,
        "source_version": hashchar,
        "definition": "Définition de test",
        "available_at_quality": "snapshot_first_seen" if available else "unknown",
    }


def test_medicam_strict_unknown_future_and_approximate():
    original = pd.DataFrame(
        {
            "mois": ["2025-01", "2025-02", "2025-03"],
            "atc3": ["R06A"] * 3,
            "available_at": [None, "2025-04-01T00:00:00Z", "2025-05-01T00:00:00Z"],
        }
    )
    strict = medicam_asof(original, "2025-04-01T12:00:00Z")
    assert strict.mois.tolist() == ["2025-02"]
    assumed = medicam_asof(original, "2025-03-31T12:00:00Z", lag_months=2)
    assert assumed.mois.tolist() == ["2025-01"]
    assert assumed.available_at.isna().all()
    assert assumed.availability_policy.str.startswith("assumed").all()
    assert pd.isna(original.available_at.iloc[0])


@pytest.mark.parametrize("lag", [-1, 1.2, True])
def test_invalid_lags(lag):
    with pytest.raises(ValueError):
        medicam_asof(pd.DataFrame(), "2025-01-01", lag_months=lag)


def test_signal_contract_and_future_rejection():
    frame = validate_signals(pd.DataFrame([signal()]))
    assert {"indicateur", "periode", "valeur", "source", "available_at", "qualite"}.issubset(frame)
    assert signals_asof(frame, "2025-02-01").empty
    assert len(signals_asof(frame, "2025-03-02")) == 1
    with pytest.raises(ValidationError):
        SignalNumerique.model_validate(signal(value=float("inf")))
    with pytest.raises(ValidationError):
        SignalNumerique.model_validate(signal(available=None))


def test_missing_latest_revision_never_resurrects_old_value():
    first = signal(available="2025-02-01T00:00:00Z")
    second = signal(value=None, quality="missing", available="2025-03-01T00:00:00Z", hashchar="b")
    frame = pd.DataFrame([first, second])
    assert len(signals_asof(frame, "2025-02-15")) == 1
    assert signals_asof(frame, "2025-03-02").empty


def test_unknown_availability_excluded():
    frame = pd.DataFrame([signal(available=None, quality="needs_review")])
    assert signals_asof(frame, "2026-01-01").empty


def january_weeks():
    return pd.DataFrame(
        [
            signal(str(day.date()), value=100 + i * 10, hashchar=hex(i + 10)[2:])
            for i, day in enumerate(pd.date_range("2024-12-30", periods=5, freq="7D"))
        ]
    )


def test_monthly_boundary_weighted_mean_and_no_partial_month():
    month = monthly_signals(january_weeks(), "2025-03-02")
    january = month.loc[month.periode.eq("2025-01")].iloc[0]
    assert january.qualite == "verified_snapshot"
    assert january.valeur == pytest.approx((5 * 100 + 7 * 110 + 7 * 120 + 7 * 130 + 5 * 140) / 31)
    assert (month.loc[month.periode.ne("2025-01"), "qualite"] == "incomplete").all()
    assert month.loc[month.periode.ne("2025-01"), "valeur"].isna().all()
    assert "moyenne_du_taux" in january.unite
    partial = monthly_signals(january_weeks().iloc[:-1], "2025-03-02")
    assert partial.loc[partial.periode.eq("2025-01"), "qualite"].item() == "incomplete"


def test_training_schema_required_and_definition_checked():
    frame = validate_signals(pd.DataFrame([signal()]))
    with pytest.raises(ValueError):
        health_features_asof(frame, "2025-03-02", {})
    schema = {
        "incidence_test": {
            "unite": "cas_pour_100000_par_semaine",
            "territoire": "FR-metropole",
            "definition": "Définition de test",
        }
    }
    assert health_features_asof(frame, "2025-02-01", schema).missing.all()
    assert not health_features_asof(frame, "2025-03-02", schema).missing.any()
    schema["incidence_test"]["definition"] = "autre"
    with pytest.raises(ValueError):
        health_features_asof(frame, "2025-03-02", schema)


def school_records():
    periods = [
        ("Toussaint", "2024-10-20", "2024-11-04"),
        ("Noël", "2024-12-21", "2025-01-06"),
        ("hiver", "2025-02-08", "2025-02-24"),
        ("printemps", "2025-04-05", "2025-04-21"),
        ("été", "2025-07-05", "2025-09-01"),
    ]
    return [
        {
            "zones": zone,
            "annee_scolaire": "2024-2025",
            "population": "-",
            "description": "Vacances de " + name,
            "start_date": first + "T00:00:00+01:00",
            "end_date": last + "T00:00:00+01:00",
        }
        for zone in ["Zone A", "Zone B", "Zone C"]
        for name, first, last in periods
    ]


def test_calendar_coverage_dedup_and_asof():
    records = school_records()
    days, _ = school_days(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01"), records * 2)
    assert days == 5
    assert school_days(pd.Timestamp("2012-01-01"), pd.Timestamp("2012-02-01"), records)[0] is None
    proof = {"retrieved_at": "2026-01-01T00:00:00Z", "sha256": "a" * 64}
    sources = {
        "holidays": {"data": {"2025-01-01": "Nouvel an"}, "proof": proof},
        "school": {"data": records, "proof": proof},
    }
    strict = calendar_features(["2025-01"], "2025-01-01", sources)
    assert strict.jours_feries.isna().all() and strict.vacances_jours_moyenne_abc.isna().all()
    retro = calendar_features(
        ["2025-01"], "2025-01-01", sources, policy="retrospective_current_calendar"
    )
    assert retro.jours_feries.item() == 1
    assert retro.calendar_policy.item() == "retrospective_current_calendar"
    assert retro.mois_sin.item() == pytest.approx(0.5)
    known = calendar_features(["2025-01"], "2026-01-02", sources)
    assert known.vacances_jours_moyenne_abc.item() == 5


def test_iso_week_53_is_valid():
    frame = validate_signals(pd.DataFrame([signal(start="2020-12-28")]))
    assert frame.periode.item() == "2020-W53"


@pytest.mark.parametrize("bad_value", [True, "hausse importante"])
def test_qualitative_alert_never_becomes_numeric_feature(bad_value):
    with pytest.raises(ValidationError):
        SignalNumerique.model_validate(signal(value=bad_value))


def test_zero_length_summer_marker_needs_published_same_year_resumption():
    rows = school_records()
    for row in rows:
        if "été" in row["description"]:
            row["description"] = "Début des Vacances d’Été"
            row["end_date"] = row["start_date"]
    assert school_days(pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01"), rows)[0] is None
    # Un mois antérieur au début d’été reste calculable.
    assert school_days(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01"), rows)[0] == 5
    for zone in ["Zone A", "Zone B", "Zone C"]:
        rows.append(
            {
                "zones": zone,
                "annee_scolaire": "2025-2026",
                "population": "-",
                "description": "Rentrée scolaire des élèves",
                "start_date": "2025-09-01T00:00:00+02:00",
                "end_date": "2025-09-01T00:00:00+02:00",
            }
        )
    assert school_days(pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01"), rows)[0] == 27


def test_period_boundary_validation():
    row = signal()
    row["periode"] = "2025-13"
    with pytest.raises(ValidationError):
        SignalNumerique.model_validate(row)


def test_different_definitions_not_averaged_in_one_month():
    weeks = january_weeks()
    weeks.loc[0, "definition"] = "définition différente"
    with pytest.raises(ValueError, match="Définitions"):
        monthly_signals(weeks, "2025-03-02")
