"""Lancer ou reprendre les trois phases, sans toucher aux lots précédents."""

import argparse
import json
from pathlib import Path

from pharmasupply.pharmademand.experiences_gru13 import lancer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sortie", type=Path, help="Dossier existant à reprendre")
    arguments = parser.parse_args()
    racine = Path(__file__).resolve().parents[1]
    reprise = racine / "data/metadata/architectures_gru13_en_cours.json"
    if arguments.sortie is None and reprise.exists():
        arguments.sortie = Path(json.loads(reprise.read_text(encoding="utf-8"))["dossier"])
    lancer(racine, arguments.sortie)
