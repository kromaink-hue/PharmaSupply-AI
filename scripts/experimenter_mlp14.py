"""Lancer ou reprendre les expériences MLP 14."""

import argparse
import json
from pathlib import Path

from pharmasupply.pharmademand.experiences_mlp14 import lancer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sortie", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    p = root / "data/metadata/architectures_mlp14_en_cours.json"
    if args.sortie is None and p.exists():
        args.sortie = Path(json.loads(p.read_text(encoding="utf-8"))["dossier"])
    lancer(root, args.sortie)
