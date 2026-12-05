"""Validation de la configuration Cloud et des archives ; aucun résultat de modèle simulé."""

import zipfile
from pathlib import Path

import pytest

from pharmasupply.application.client import ApiClient, ApiError

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("url", ["http://api.exemple.fr", "https://localhost:8000", "https://127.0.0.1",
    "https://10.0.0.1", "https://api", "https://[::1]", "https://host.docker.internal", "https://api.example"])
def test_api_publique_refuse_adresse_locale_et_http(url):
    with pytest.raises(ApiError):
        ApiClient(ROOT, url=url, key="cle-synthetique-de-test", remote=True)


def test_api_distante_exige_sa_cle_et_ne_lit_pas_de_fichier_local(tmp_path):
    with pytest.raises(ApiError, match="clé"):
        ApiClient(tmp_path, url="https://api.pharmasupply.fr", remote=True)
    client = ApiClient(tmp_path, url="https://api.pharmasupply.fr", key="cle-test", remote=True)
    assert client.url.startswith("https://") and not (tmp_path / "data").exists()


def test_archive_frontend_sans_modeles_donnees_et_secrets():
    path = ROOT / "reports/deploiement25/pharmasupply_frontend_github.zip"
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert "cloud/requirements.txt" in names and "cloud/streamlit_app.py" in names
        assert not any(p.startswith(("data/", "models/")) or p.endswith((".key", "secrets.toml")) for p in names)
        requirements = archive.read("cloud/requirements.txt").decode().lower()
        assert not any(lib in requirements for lib in ["torch", "transformers", "peft", "fastapi"])


def test_configuration_backend_n_expose_pas_uvicorn_directement():
    import yaml

    data = yaml.safe_load((ROOT / "deploy/backend/compose.yaml").read_text(encoding="utf-8"))
    assert set(data["services"]) == {"api", "veille", "https"}
    assert "ports" not in data["services"]["api"]
    assert "certificats:/data" in data["services"]["https"]["volumes"]
    assert data["services"]["veille"]["environment"]["PHARMASUPPLY_API_URL"] == "http://api:8000"
