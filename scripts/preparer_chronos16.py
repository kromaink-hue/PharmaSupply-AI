"""Préparer le paquet GPU."""

from pathlib import Path

from pharmasupply.pharmademand.chronos16 import preparer

if __name__ == "__main__":
    print(preparer(Path(__file__).resolve().parents[1]))
