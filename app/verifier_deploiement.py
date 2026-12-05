"""Validation Compose et prérequis locaux ; aucune exécution Docker simulée."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import jsonschema
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.jobs import ecrire


def verifier():
    schema_path = ROOT / "reports/application24/compose-spec.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    jsonschema.validate(compose, schema)
    cache = Path.home() / ".cache/huggingface"
    cache_ok = (cache / "hub/models--autogluon--chronos-2-small").is_dir()
    endpoints = {}
    for name, url in [("api", "http://127.0.0.1:8000/health"),
                      ("streamlit", "http://127.0.0.1:8501/_stcore/health")]:
        response = requests.get(url, timeout=5)
        endpoints[name] = response.status_code
        response.raise_for_status()
    report = {"compose_schema_valide": True, "schema_source":
        "https://github.com/compose-spec/compose-spec/blob/main/schema/compose-spec.json",
        "schema_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
        "docker_disponible": shutil.which("docker") is not None,
        "construction_docker_executee": False, "conteneurs_executes": False,
        "cache_chronos_present": cache_ok, "endpoints_http": endpoints}
    ecrire(ROOT / "reports/application24/deploiement.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    verifier()
