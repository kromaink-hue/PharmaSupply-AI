"""Lecture stricte du schéma mensuel ATC3 total observé dans les classeurs locaux."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

CLASSES = (
    "R06A",
    "R01A",
    "A07D",
    "N02B",
    "R03A",
    "S01G",
    "J01C",
    "A02B",
    "R03B",
    "J01F",
    "M01A",
    "A10B",
    "C09A",
    "N05B",
    "N06A",
    "B01A",
)


def sha256(path: Path) -> str:
    """Empreinte sans chargement intégral des gros fichiers."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(value: object) -> str:
    """Normalise accents, espaces et casse des en-têtes."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).lower().split())


def discover(raw: Path) -> list[Path]:
    """Recherche récursive ; aucune exclusion fondée sur le nom du fichier."""
    files = sorted(
        p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in {".xlsx", ".xls"}
    )
    if not files:
        raise ValueError(f"Aucun classeur dans {raw}")
    return files


def parse_workbook(path: Path) -> tuple[pd.DataFrame, dict]:
    """Extrait la mesure exacte ; rejette un schéma inconnu plutôt que le deviner."""
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Format .xls non rencontré lors de l'audit, adaptateur requis : {path}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = [s for s in book.sheetnames if re.fullmatch(r"\d{4}_atc3_total", s.lower())]
        if len(sheets) != 1:
            raise ValueError(f"Feuille ATC3 total ambiguë ou absente : {path}: {sheets}")
        sheet = book[sheets[0]]
        rows = iter(sheet.iter_rows(values_only=True))
        header = None
        for number, row in enumerate(rows, 1):
            if number > 50:
                break
            if "code atc3" in [normalize(v) for v in row]:
                header = row
                break
        if header is None:
            raise ValueError(f"En-tête Code ATC3 absent : {path}")
        names = [normalize(v) for v in header]
        if names.count("code atc3") != 1 or names.count("libelle atc3") != 1:
            raise ValueError(f"Identifiants ambigus : {path}")
        code_col, label_col = names.index("code atc3"), names.index("libelle atc3")
        months = []
        for col, name in enumerate(names):
            match = re.fullmatch(r"nombre de boites remboursees (\d{4}-(?:0[1-9]|1[0-2]))", name)
            if match:
                months.append((col, match[1]))
            elif "nombre de boites" in name:
                raise ValueError(f"Mesure mensuelle inconnue : {path}: {header[col]}")
        if not months or len({m for _, m in months}) != len(months):
            raise ValueError(f"Mois absents ou répétés : {path}")
        if any(not month.startswith(sheets[0][:4]) for _, month in months):
            raise ValueError(f"Année incohérente : {path}")
        observations = []
        for row_number, row in enumerate(rows, number + 1):
            code = str(row[code_col] or "").strip().upper()
            if code not in CLASSES:
                continue
            for col, month in months:
                value = row[col]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                    or value != int(value)
                ):
                    raise ValueError(
                        f"Volume invalide : {path}, ligne {row_number}, {month}: {value!r}"
                    )
                observations.append(
                    {
                        "mois": month,
                        "atc3": code,
                        "nombre_boites": int(value),
                        "libelle_atc3": row[label_col],
                        "source_row": row_number,
                        "source_column": col + 1,
                        "source_header": header[col],
                    }
                )
        frame = pd.DataFrame(observations)
        if frame.empty or frame.duplicated(["mois", "atc3"]).any():
            raise ValueError(f"Données absentes ou couples répétés dans {path}")
        info = {
            "sheets": book.sheetnames,
            "source_sheet": sheets[0],
            "header_row": number,
            "headers": list(header),
            "months": [m for _, m in months],
            "rows": len(frame),
            "missing_classes": sorted(set(CLASSES) - set(frame.atc3)),
        }
        return frame, info
    finally:
        book.close()


def resolve_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Conserve toutes les preuves ; bloque les révisions contradictoires sans priorité officielle."""
    decisions = []
    for key, group in frame.groupby(["mois", "atc3"], sort=True):
        if len(group) > 1:
            decision = {
                "mois": key[0],
                "atc3": key[1],
                "sources": group.source_file.tolist(),
                "values": group.nombre_boites.tolist(),
            }
            if group.nombre_boites.nunique() != 1:
                raise ValueError(f"Révision contradictoire, arbitrage officiel requis : {decision}")
            decisions.append(dict(**decision, rule="identical_value_keep_lexical_first"))
    result = frame.sort_values(["source_file", "source_row"]).drop_duplicates(["mois", "atc3"])
    return result.sort_values(["mois", "atc3"]).reset_index(drop=True), decisions


def consolidate(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Consolide sans écriture et contrôle l'intégrité des sources après lecture."""
    frames, inventory = [], []
    seen = {}
    now = datetime.now(UTC).isoformat()
    for path in discover(raw):
        digest = sha256(path)
        relative = path.relative_to(raw).as_posix()
        frame, info = parse_workbook(path)
        frame["source_file"] = relative
        frame["source_sheet"] = info["source_sheet"]
        frame["source_hash"] = digest
        frame["source_id"] = digest
        frame["retrieved_at"] = now  # Lecture locale, pas date de téléchargement historique.
        frame["available_at"] = None
        frame["available_at_quality"] = "unknown"
        inventory.append(
            dict(
                path=relative,
                sha256=digest,
                size_bytes=path.stat().st_size,
                local_mtime=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
                byte_duplicate_of=seen.get(digest),
                **info,
            )
        )
        seen.setdefault(digest, relative)
        frames.append(frame)
    evidence = pd.concat(frames, ignore_index=True)
    result, decisions = resolve_duplicates(evidence)
    months = pd.period_range(result.mois.min(), result.mois.max(), freq="M").astype(str)
    coverage = []
    for code in CLASSES:
        subset = result[result.atc3 == code]
        coverage.append(
            {
                "atc3": code,
                "observations": len(subset),
                "months": subset.mois.nunique(),
                "start": None if subset.empty else subset.mois.min(),
                "end": None if subset.empty else subset.mois.max(),
                "missing_months": sorted(set(months) - set(subset.mois)),
            }
        )
    for item in inventory:
        if sha256(raw / item["path"]) != item["sha256"]:
            raise ValueError(f"Source modifiée pendant la lecture : {item['path']}")
    report = {
        "files": len(inventory),
        "unique_hashes": len(seen),
        "inventory": inventory,
        "duplicate_decisions": decisions,
        "observations": len(result),
        "months": result.mois.nunique(),
        "coverage": coverage,
        "minimum_boxes": int(result.nombre_boites.min()),
        "maximum_boxes": int(result.nombre_boites.max()),
        "raw_hashes_verified": True,
        "available_at_quality": "unknown",
    }
    return result, evidence, report


def run(root: Path) -> dict:
    """Publie un nouveau lot horodaté ; ne remplace jamais un artefact préexistant."""
    frame, evidence, report = consolidate(root / "data/raw/medicam")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "data/processed" / f"medicam_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    frame.to_parquet(output / "medicam_atc3.parquet", index=False)
    frame.to_csv(output / "medicam_atc3.csv", index=False, encoding="utf-8-sig")
    evidence.to_parquet(output / "source_observations.parquet", index=False)
    frame.head(32).to_csv(output / "sample.csv", index=False, encoding="utf-8-sig")
    (output / "quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Qualité Medic'AM",
        "",
        f"{report['files']} fichiers ; {len(frame)} observations ; {report['months']} mois.",
        "",
        "Sources brutes : empreintes vérifiées après lecture. Aucune imputation.",
        "Dates historiques de disponibilité inconnues : ne pas utiliser directement pour un backtest as-of.",
        "",
        "| ATC3 | Observations | Début | Fin | Mois manquants |",
        "|---|---:|---|---|---:|",
    ]
    for c in report["coverage"]:
        lines.append(
            f"| {c['atc3']} | {c['observations']} | {c['start']} | {c['end']} | {len(c['missing_months'])} |"
        )
    (output / "quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    metadata = root / "data/metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(metadata / "pharmasupply.sqlite") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS medicam_runs (run_id TEXT PRIMARY KEY, output TEXT, quality_json TEXT)"
        )
        db.execute(
            "INSERT INTO medicam_runs VALUES (?, ?, ?)",
            (stamp, str(output.relative_to(root)), json.dumps(report, ensure_ascii=False)),
        )
    return {"output": str(output), "observations": len(frame), "months": report["months"]}
