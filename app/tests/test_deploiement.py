"""Contrôles statiques du déploiement ; ils ne remplacent pas une construction Docker."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_compose_services_dependances_et_persistance():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    assert set(compose["services"]) == {"api", "interface", "veille"}
    for name, service in compose["services"].items():
        assert service["cap_drop"] == ["ALL"]
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:")
        if name != "api":
            assert service["depends_on"]["api"]["condition"] == "service_healthy"
            assert service["volumes"] == ["api_state:/state:ro"]
    assert "./data:/workspace/data" in compose["services"]["api"]["volumes"]
    assert "./models:/workspace/models:ro" in compose["services"]["api"]["volumes"]


def test_image_linux_reutilise_modeles_sans_donnees_embarquees():
    dockerfile = (ROOT / "app/Dockerfile").read_text(encoding="utf-8")
    assert "cd959bae99ff4bed22bef2604f45241c09bbb8c8" in dockerfile
    assert "llama-server.exe" not in dockerfile
    assert "PHARMASUPPLY_GEMMA_RUNTIME=/opt/llama/runtime.json" in dockerfile
    assert "USER pharma" in dockerfile
    assert "COPY data" not in dockerfile and "COPY models" not in dockerfile
    assert "--no-access-log" in dockerfile
