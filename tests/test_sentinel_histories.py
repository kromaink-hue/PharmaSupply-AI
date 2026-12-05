"""Checks des nouveaux adaptateurs, sans reseau ni entrainement."""

import pandas as pd
import pytest
from pydantic import ValidationError

from pharmasupply.ingestion.sentinel_histories import emit, proof, weekly_mean
from pharmasupply.pharmasentinel.signals import signals_asof
from pharmasupply.schemas.signals import validate_signals


def test_complete_month_weighted_not_sum():
    data = pd.DataFrame(
        {"date": pd.date_range("2024-12-30", periods=5, freq="7D"), "value": [10, 20, 30, 40, 50]}
    )
    result = weekly_mean(data, "date", "value")
    assert result.index.tolist() == ["2025-01"]
    assert result.iloc[0] == pytest.approx((5 * 10 + 7 * 20 + 7 * 30 + 7 * 40 + 5 * 50) / 31)
    data.loc[2, "value"] = None
    assert weekly_mean(data, "date", "value").empty


def test_weekly_duplicates_fail():
    data = pd.DataFrame({"date": ["2025-01-06"] * 2, "value": [1, 2]})
    with pytest.raises(ValueError, match="chevauchantes"):
        weekly_mean(data, "date", "value")


def test_celsius_signed_missing_and_asof(tmp_path):
    path = tmp_path / "real.txt"
    path.write_text("source", encoding="utf-8")
    p = proof(path, tmp_path)
    assert proof(path, tmp_path) == p
    rows = emit(
        pd.Series({"2025-01": -3.5}),
        "temperature",
        "degC",
        "test",
        "test",
        "temperature sous abri",
        [p],
    )
    data = validate_signals(pd.DataFrame(rows))
    assert data.valeur.notna().sum() == 1
    assert data.loc[data.periode.eq("2025-02"), "qualite"].item() == "missing"
    assert signals_asof(data, "2025-03-01T00:00:00Z").empty
    rows[156]["unite"] = "pourcent"
    with pytest.raises(ValidationError, match="gative"):
        validate_signals(pd.DataFrame(rows))


def test_weather_strict_panel_and_available_panel_are_distinct():
    from pharmasupply.ingestion.sentinel_histories import weather_rows

    source = [{"sha256": "a" * 64, "first_seen": "2026-11-04T12:00:00Z"}]
    panel = pd.DataFrame(
        {
            "month": ["2012-01", "2012-01", "2012-02"],
            "departement": ["01", "02", "01"],
            "mean": [-2, 4, 5],
        }
    )
    data = validate_signals(pd.DataFrame(weather_rows(panel, source, 2)))
    strict = data[data.indicateur.eq("meteo_tm_proxy_departements")]
    variable = data[data.indicateur.eq("meteo_tm_proxy_panel_variable")]
    assert strict[strict.periode.eq("2012-01")].valeur.item() == 1
    assert strict[strict.periode.eq("2012-02")].valeur.isna().all()
    assert variable[variable.periode.eq("2012-02")].valeur.item() == 5
    assert data[data.valeur.notna()].qualite.eq("needs_review").all()
    assert signals_asof(data, "2026-11-05T00:00:00Z").empty


def test_pollution_full_month_missing_hour_and_units(tmp_path):
    from pharmasupply.ingestion.sentinel_histories import collect_pollution

    folder = tmp_path / "data/raw/geodair/temps_reel/2026"
    folder.mkdir(parents=True)
    hours = pd.date_range("2026-07-01", "2026-07-31 23:00", freq="h")
    frames = []
    for pollutant in ["NO2", "PM2.5"]:
        data = pd.DataFrame(
            {
                "Date de début": hours,
                "Polluant": pollutant,
                "type d'influence": "Fond",
                "unité de mesure": "µg-m3",
                "valeur": 10.0,
                "validité": 1,
                "code qualité": "A",
                "code site": "test",
                "discriminant": "1",
            }
        )
        data["Date de début"] = data["Date de début"].astype(str)
        if pollutant == "NO2":
            data = data.iloc[1:]
        frames.append(data)
    raw = pd.concat(frames)
    path = folder / "FR_E2_2026-07-01.csv"
    raw.to_csv(path, index=False, sep=";")
    rows, _, _ = collect_pollution(tmp_path)
    data = pd.DataFrame(rows)
    assert data[data.indicateur.eq("geodair_no2")].valeur.isna().all()
    assert data[data.indicateur.eq("geodair_pm2_5")].valeur.dropna().tolist() == [10.0]
    raw["unité de mesure"] = "mg-m3"
    raw.to_csv(path, index=False, sep=";")
    with pytest.raises(ValueError, match="Unites pollution"):
        collect_pollution(tmp_path)
