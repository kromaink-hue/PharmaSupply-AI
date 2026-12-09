"""Entree Streamlit historique conservee pour les deploiements existants."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
runpy.run_path(str(ROOT / "front/pharmasupply18b.py"), run_name="__main__")
