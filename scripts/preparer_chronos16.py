"""Préparer le paquet GPU sans télécharger les poids ni entraîner Chronos."""

from pathlib import Path

from pharmasupply.pharmademand.chronos16 import preparer

if __name__ == "__main__":
    print(preparer(Path(__file__).resolve().parents[1]))
