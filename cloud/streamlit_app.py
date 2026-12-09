"""Entrée Community Cloud : interface existante et API distante, sans modèle local."""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ["PHARMASUPPLY_DEPLOYMENT"] = "public"
runpy.run_path(str(ROOT / "front/streamlit_app.py"), run_name="__main__")
