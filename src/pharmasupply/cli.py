"""Commandes du premier lot ; aucune fonction d'entraînement."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from pharmasupply.ingestion.medicam import consolidate, run


def main() -> None:
    """Exécute le diagnostic ou la consolidation locale."""
    parser = argparse.ArgumentParser(description="PharmaSupply AI — Medic'AM")
    parser.add_argument("command", choices=["doctor", "ingest-medicam", "inspect-medicam"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if args.command == "doctor":
        packages = {}
        for name in [
            "pandas",
            "numpy",
            "openpyxl",
            "pyarrow",
            "pytest",
            "torch",
            "autogluon.timeseries",
            "chronos-forecasting",
            "tensorflow",
            "keras",
            "scikit-learn",
            "streamlit",
            "plotly",
            "pydantic",
            "PyYAML",
            "ollama",
            "pypdf",
            "ruff",
        ]:
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = "absent"
        result = {"python": platform.python_version(), "packages": packages}
    elif args.command == "inspect-medicam":
        _, _, result = consolidate(args.root / "data/raw/medicam")
    else:
        result = run(args.root.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
