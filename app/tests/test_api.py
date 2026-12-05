"""Contrats HTTP : validation, authentification et état des tâches sans charger les modèles."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pharmasupply.application.api import create_app
from pharmasupply.application.jobs import ecrire

ROOT = Path(__file__).resolve().parents[2]


class FakeManager:
    def __init__(self, folder):
        self.folder = folder
        self.tasks = {}
        self.calls = []

    def submit(self, kind, params):
        self.calls.append((kind, params))
        job_id = f"{len(self.tasks)+1:032x}"
        self.tasks[job_id] = dict(id=job_id, service=kind, statut="en_attente", parametres=params,
                                  creation="2026-12-03T00:00:00Z")
        return job_id

    def read(self, job_id):
        if job_id not in self.tasks:
            raise FileNotFoundError
        return self.tasks[job_id]

    def ensure_daily(self):
        return None


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("PHARMASUPPLY_API_KEY", "cle-test-sans-valeur")
    manager = FakeManager(tmp_path)
    with TestClient(create_app(ROOT, manager)) as client:
        yield client, manager, {"X-API-Key": "cle-test-sans-valeur"}


def test_health_documentation_et_auth(api):
    client, _, headers = api
    assert client.get("/health").json()["statut"] == "ok"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").json()["components"]["securitySchemes"]["APIKeyHeader"]
    assert client.get("/v1/catalogue").status_code == 401
    assert client.get("/v1/catalogue", headers={"X-API-Key": "incorrecte"}).status_code == 401
    assert client.get("/v1/catalogue", headers=headers).status_code == 200


@pytest.mark.parametrize("change", [
    {"origine": "2026-13"}, {"origine": "2099-01"}, {"classes": ["Z99Z"]}, {"classes": []},
    {"classes": ["R06A", "R06A"]}, {"horizons": [2]}, {"horizons": [True]},
    {"horizons": ["1"]}, {"horizons": [1, 1]}, {"horizons": []}, {"inattendu": "non"},
])
def test_prevision_invalide_ne_lance_aucun_worker(api, change):
    client, manager, headers = api
    body = {"origine": "2026-06", "classes": ["R06A"], "horizons": [1, 3, 6], **change}
    assert client.post("/v1/previsions", json=body, headers=headers).status_code == 422
    assert not manager.calls


def test_prevision_202_suivi_et_resultat_indisponible(api):
    client, manager, headers = api
    response = client.post("/v1/previsions", headers=headers,
                           json={"origine": "2026-06", "classes": ["R06A"], "horizons": [1, 3, 6]})
    assert response.status_code == 202
    job_id = response.json()["id"]
    assert manager.calls[0][0] == "demand"
    assert client.get("/v1/jobs/" + job_id, headers=headers).json()["statut"] == "en_attente"
    assert client.get("/v1/jobs/" + job_id + "/resultat", headers=headers).status_code == 409
    assert client.get("/v1/jobs/inconnu", headers=headers).status_code == 404


def test_previsions_actuelles_sans_origine_historique(api):
    client, manager, headers = api
    state = client.get('/v1/previsions/actualite',headers=headers).json()
    response = client.post('/v1/previsions/actuelles',headers=headers,json={'classes':['R06A']})
    assert response.status_code == 202
    params = manager.calls[-1][1]
    assert params['mode'] == 'actuel' and params['date_reference'] == state['date_reference']
    assert params['horizons'] == [1,3,6]
    assert params['empreinte_sources'] == state['empreinte_previsions']
    assert client.post('/v1/previsions/actuelles',headers=headers,json={'classes':['Z99Z']}).status_code == 422


def test_classe_inconnue_ne_lance_pas_de_synthese(api):
    client, manager, headers = api
    assert client.post('/v1/classes/Z99Z/synthese-documentaire',headers=headers).status_code == 422
    assert not manager.calls


@pytest.mark.parametrize("question", ["", "  ", "ab", "x" * 601, 123, None])
def test_question_invalide(api, question):
    client, manager, headers = api
    assert client.post("/v1/questions", json={"question": question}, headers=headers).status_code == 422
    assert not manager.calls


def test_question_et_resultat_termine(api):
    client, manager, headers = api
    response = client.post("/v1/questions", json={"question": "  Une question valide ?  "}, headers=headers)
    assert response.status_code == 202
    job_id = response.json()["id"]
    assert manager.calls[0][1]["question"] == "Une question valide ?"
    manager.tasks[job_id]["statut"] = "termine"
    ecrire(manager.folder / job_id / "reponse.json", {"reponse": "Fixture", "abstention_finale": True})
    assert client.get(f"/v1/jobs/{job_id}/resultat", headers=headers).json()["abstention_finale"]


def test_veille_publications_et_limite_corps(api):
    client, manager, headers = api
    response = client.get("/v1/publications", headers=headers)
    assert response.status_code == 200 and response.json()["documents"]
    assert "url_officielle" in response.json()["documents"][0]
    assert client.post("/v1/veille", json={"declencheur": "ouverture"}, headers=headers).status_code == 202
    assert manager.calls[-1][0] == "veille"
    assert client.post("/v1/veille/quotidienne", headers=headers).json() == {"id": None}
    assert client.post("/v1/questions", content=json.dumps({"question": "x" * 20_000}), headers=headers).status_code == 413


def test_logs_sans_question_ni_cle(api):
    client, _, headers = api
    text = "Question confidentielle ne pas journaliser"
    client.post("/v1/questions", json={"question": text}, headers=headers)
    log = (ROOT / "data/processed/application24/runtime/api.log").read_text(encoding="utf-8")
    assert text not in log and headers["X-API-Key"] not in log
