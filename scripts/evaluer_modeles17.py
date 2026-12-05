"""Figer puis évaluer les checkpoints existants, sans entraînement."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from pharmasupply.pharmademand.evaluation17 import executer, figer_selection

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sortie", type=Path)
    parser.add_argument("--figer-seulement", action="store_true")
    args = parser.parse_args()
    p = root / "data/metadata/evaluation17_en_cours.json"
    if args.sortie is None and p.exists():
        args.sortie = root / json.loads(p.read_text(encoding="utf-8"))["dossier"]
    sortie, _ = figer_selection(root, args.sortie)
    print("Sélection gelée :", sortie, flush=True)
    if not args.figer_seulement:
        print(executer(root, sortie))
