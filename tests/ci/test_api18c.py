"""Contrats HTTP réels, sans collecteurs, modèles ou données officinales."""
import json
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pharmasupply.application.api import create_app


@pytest.fixture
def api(tmp_path, monkeypatch):
    # Config technique existante ; aucune série pharmaceutique n'est simulée.
    config = Path(__file__).resolve().parents[2] / 'app/config.json'
    (tmp_path/'app').mkdir()
    (tmp_path/'app/config.json').write_text(config.read_text(encoding='utf-8'), encoding='utf-8')
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv('PHARMASUPPLY_API_KEY', key)
    monkeypatch.delenv('PHARMASUPPLY_AUTOMATION_18B', raising=False)
    with TestClient(create_app(tmp_path)) as client:
        yield client, {'X-API-Key': key}


def test_health_without_loading_models(api):
    client, _ = api
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['service'] == 'PharmaSupply AI'


@pytest.mark.parametrize('path', ['/v1/alimentation', '/v1/catalogue', '/v1/previsions/actualite'])
def test_private_routes_require_authentication(api, path):
    client, _ = api
    assert client.get(path).status_code == 401


@pytest.mark.parametrize('payload', [
    {'classes': []}, {'classes': ['R06A', 'R06A']}, {'classes': ['invalid']},
    {'classes': ['R06A'], 'unexpected': 'field'},
])
def test_invalid_current_forecasts_never_launch_inference(api, payload):
    client, headers = api
    response = client.post('/v1/previsions/actuelles', headers=headers, json=payload)
    assert response.status_code == 422


def test_key_and_body_are_not_written_to_api_log(api, tmp_path):
    client, headers = api
    marker = 'DO_NOT_LOG_THIS_BODY'
    client.post('/v1/previsions/actuelles', headers=headers, json={'classes': [], 'marker': marker})
    log = (tmp_path/'data/processed/application24/runtime/api.log').read_text(encoding='utf-8')
    assert headers['X-API-Key'] not in log
    assert marker not in log
