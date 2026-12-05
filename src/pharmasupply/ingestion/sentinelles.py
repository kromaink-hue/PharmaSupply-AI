"""Collecteur Sentinelles : syndromes grippaux, diarrhée aiguë et IRA séparés."""

import io
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from pharmasupply.infrastructure.snapshots import snapshot
from pharmasupply.schemas.signals import validate_signals

BASE = "https://www.sentiweb.fr/api/v1/datasets/rest/"
INDICATORS = {
    "3": "sentinelles_syndrome_grippal_rs_inc100",
    "6": "sentinelles_diarrhee_aigue_rs_inc100",
    "25": "sentinelles_ira_rs_inc100",
}


def parse_dataset(
    path: Path, proof: dict, indicator: dict, dataset: dict, version: str
) -> pd.DataFrame:
    """inc100 est un taux hebdomadaire pour 100 000 ; aucun raccord entre définitions."""
    if dataset["geo"] != "PAY" or dataset["time_scale"] != "week" or dataset["datasource"] != "rs":
        raise ValueError("Dataset hors du périmètre hebdomadaire national Sentinelles seul")
    text = path.read_text(encoding="utf-8-sig")
    if not text.startswith("# "):
        raise ValueError("Métadonnées CSV Sentinelles absentes")
    bundle = json.loads(text.splitlines()[0][2:])
    if str(bundle["meta"]["indicator"]) != str(indicator["id"]):
        raise ValueError("Indicateur du CSV incohérent")
    if str(bundle.get("bundle")) != version:
        raise ValueError("Version du CSV diff?rente de celle du catalogue")
    values = pd.read_csv(io.StringIO(text), comment="#", dtype={"geo_insee": str})
    if not {"week", "indicator", "inc100", "geo_insee"}.issubset(values.columns):
        raise ValueError(f"Colonnes Sentinelles inconnues : {values.columns.tolist()}")
    rows = []
    for row in values.to_dict("records"):
        if row["geo_insee"] != "FR" or str(row["indicator"]) != str(indicator["id"]):
            raise ValueError("Territoire ou indicateur incohérent")
        week = str(int(row["week"]))
        start = date.fromisocalendar(int(week[:4]), int(week[4:]), 1)
        raw_value = row["inc100"]
        placeholder = pd.isna(raw_value) or str(raw_value).strip() in ("", "-")
        value = None if placeholder else pd.to_numeric(raw_value, errors="raise")
        missing = placeholder or value == -1
        if not missing and value < 0:
            raise ValueError("Incidence négative inattendue")
        rows.append(
            {
                "indicateur": INDICATORS[str(indicator["id"])],
                "periode": f"{start.isocalendar().year}-W{start.isocalendar().week:02d}",
                "valeur": None if missing else float(value),
                "source": proof["url"],
                "available_at": proof["retrieved_at"],
                "qualite": "missing" if missing else "verified_snapshot",
                "unite": "cas_pour_100000_par_semaine",
                "territoire": "FR-metropole",
                "periode_debut": start.isoformat(),
                "periode_fin": (start + timedelta(days=7)).isoformat(),
                "retrieved_at": proof["retrieved_at"],
                "source_hash": proof["sha256"],
                "source_version": version,
                "definition": indicator["case_definition"],
                "available_at_quality": "snapshot_first_seen",
            }
        )
    return validate_signals(pd.DataFrame(rows))


def collect_sentinelles(
    root: Path, session: requests.Session, *, offline: bool = False
) -> tuple[pd.DataFrame, dict]:
    """Cache par version et vérification de stabilité de la version pendant la collecte."""
    raw = root / "data/raw/sentinelles"
    if offline:
        versions = sorted(
            raw.glob("*/indicators.json.source.json"), key=lambda p: p.stat().st_mtime
        )
        if not versions:
            raise FileNotFoundError("Aucun snapshot Sentinelles local")
        folder = versions[-1].parent
        version = folder.name
    else:
        with session.get(BASE + "version", timeout=(15, 45)) as response:
            response.raise_for_status()
            version = response.text.strip().strip('"')
        if not version.isalnum():
            raise ValueError("Version Sentinelles non alphanumérique")
        folder = raw / version
    catalog_path = folder / "indicators.json"
    if offline and not catalog_path.exists():
        raise FileNotFoundError(catalog_path)
    snapshot(session, BASE + "indicators", catalog_path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    frames, selected = [], []
    for code in INDICATORS:
        indicator = next(x for x in catalog if str(x["id"]) == code)
        datasets = [
            d
            for d in indicator["datasets"]
            if d["geo"] == "PAY"
            and d["time_scale"] == "week"
            and d["datasource"] == "rs"
            and "all" in d["spans"]
            and "csv" in d["formats"]
        ]
        if len(datasets) != 1:
            raise ValueError(f"Dataset national ambigu : {code}")
        dataset = datasets[0]
        path = folder / (dataset["id"] + ".csv")
        if offline and not path.exists():
            raise FileNotFoundError(path)
        proof = snapshot(
            session,
            BASE + "dataset",
            path,
            params={"id": dataset["id"], "span": "all", "$format": "csv"},
        )
        frames.append(parse_dataset(path, proof, indicator, dataset, version))
        selected.append(
            {"id": dataset["id"], "name": indicator["name"], "time_period": dataset["time_period"]}
        )
    if not offline:
        with session.get(BASE + "version", timeout=(15, 45)) as response:
            response.raise_for_status()
            after = response.text.strip().strip('"')
        if after != version:
            raise RuntimeError("Version modifiée pendant la collecte ; export non validé")
    result = pd.concat(frames, ignore_index=True)
    return result, {
        "version": version,
        "datasets": selected,
        "records": len(result),
        "available_at_policy": "first_seen_snapshot_not_historical_publication",
    }
