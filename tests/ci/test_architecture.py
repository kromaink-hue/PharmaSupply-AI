"""Contrats de migration : imports historiques et frontend léger."""

import importlib
import subprocess
import sys
from pathlib import Path
import shutil
import zipfile

import pytest


@pytest.mark.parametrize(
    "historical,canonical",
    [
        ("app.ui", "front.ui"),
        ("app.officine", "front.officine"),
        ("app.charts", "front.charts"),
        ("pharmasupply.application.api", "pharmasupply.api.main"),
        ("pharmasupply.application.schemas", "pharmasupply.api.schemas"),
        ("pharmasupply.application.security", "pharmasupply.api.security"),
        ("pharmasupply.application.stocks_locaux", "pharmasupply.smart_reorder.stocks"),
        ("pharmasupply.application.decision", "pharmasupply.smart_reorder.decision"),
        ("front.client", "pharmasupply.application.client"),
    ],
)
def test_historical_modules_share_the_canonical_implementation(historical, canonical):
    assert importlib.import_module(historical) is importlib.import_module(canonical)


def test_frontend_client_does_not_import_models_or_fastapi():
    code = (
        "import sys; from front.client import ApiClient; "
        "assert not {'torch','chronos','transformers','fastapi'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_frontend_archive_contains_the_moved_implementations(tmp_path):
    from app.preparer_github import FRONTEND, preparer

    root = Path(__file__).resolve().parents[2]
    for relative in FRONTEND:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    preparer(tmp_path)
    archive = tmp_path / "reports/deploiement25/pharmasupply_frontend_github.zip"
    with zipfile.ZipFile(archive) as content:
        assert "front/streamlit_app.py" in content.namelist()
        assert "src/pharmasupply/api/security.py" in content.namelist()
        assert "src/pharmasupply/smart_reorder/stocks.py" in content.namelist()
        assert not any(p.startswith(("data/", "models/")) for p in content.namelist())
