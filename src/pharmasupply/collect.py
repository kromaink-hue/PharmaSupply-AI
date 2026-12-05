"""Collecte et exports du premier lot calendrier/signaux, sans modèle ni entraînement."""

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from pharmasupply.ingestion.calendrier import calendar_features, collect_calendar
from pharmasupply.ingestion.sentinelles import collect_sentinelles
from pharmasupply.pharmasentinel.signals import monthly_signals


def prepare_context(root: Path, *, offline: bool = False) -> dict:
    with requests.Session() as session:
        session.headers["User-Agent"] = "PharmaSupplyAI/0.1 (collecte scientifique tracee)"
        calendars = collect_calendar(root, session, offline=offline)
        signals, info = collect_sentinelles(root, session, offline=offline)
    origin = datetime.now(UTC)
    months = pd.period_range(
        "2012-01", pd.Timestamp(origin).tz_localize(None).to_period("M") + 6, freq="M"
    ).astype(str)
    features = calendar_features(months, origin, calendars)
    monthly = monthly_signals(signals, origin)
    stamp = origin.strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "data/processed" / ("context_" + stamp)
    output.mkdir(parents=True, exist_ok=False)
    signals.to_parquet(output / "signaux_hebdomadaires.parquet", index=False)
    monthly.to_parquet(output / "signaux_mensuels.parquet", index=False)
    features.to_parquet(output / "calendrier.parquet", index=False)
    # Les sources sont déjà archivées : conserver leur référence avec le résultat traité.
    proof = {k: v["proof"] for k, v in calendars.items()}
    report = {
        "output": str(output),
        "origin": origin.isoformat(),
        "sentinelles": info,
        "calendar_sources": proof,
        "calendar_months": len(features),
        "weekly_rows": len(signals),
        "monthly_rows": len(monthly),
        "monthly_verified": int(monthly.qualite.eq("verified_snapshot").sum())
        if not monthly.empty
        else 0,
        "calendar_holiday_missing": int(features.jours_feries.isna().sum()),
        "calendar_school_missing": int(features.vacances_jours_moyenne_abc.isna().sum()),
        "historical_point_in_time_validated": False,
        "training_executed": False,
    }
    (output / "quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = root / "data/metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(metadata / "pharmasupply.sqlite") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS context_runs (run_id TEXT PRIMARY KEY, output TEXT, metadata_json TEXT)"
        )
        db.execute(
            "INSERT INTO context_runs VALUES (?,?,?)",
            (stamp, str(output.relative_to(root)), json.dumps(report, ensure_ascii=False)),
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collecte calendrier et signaux Sentinelles vérifiés"
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--offline", action="store_true", help="Relire les snapshots locaux sans réseau"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_context(args.root.resolve(), offline=args.offline), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
