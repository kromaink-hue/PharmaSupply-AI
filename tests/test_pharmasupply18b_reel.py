"""Tests d'intégration sur les données, requêtes et prévisions réelles du notebook 18b."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

RUN = Path(os.environ['PHARMASUPPLY_18B_RUN'])
ROOT = Path(os.environ['PHARMASUPPLY_18B_DATA'])
URL = 'http://127.0.0.1:8018'


def headers():
    return {'X-API-Key': (RUN / 'state/api.key').read_text().strip()}


def test_api_health_and_authentication():
    assert requests.get(URL + '/health', timeout=10).status_code == 200
    assert requests.get(URL + '/v1/previsions/actualite', timeout=10).status_code == 401
    assert requests.get(URL + '/v1/previsions/actualite', headers=headers(), timeout=10).status_code == 200


@pytest.mark.parametrize('body', [{'classes': []}, {'classes': ['R06A', 'R06A']}, {'classes': ['R06A'], 'horizons': [2]}])
def test_bad_requests_are_rejected_before_inference(body):
    assert requests.post(URL + '/v1/previsions/actuelles', headers=headers(), json=body, timeout=10).status_code == 422


def test_exact_v1_contract_and_protected_weights():
    protected = json.loads((RUN / 'protected.json').read_text())
    for relative, expected in protected.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    config = json.loads((ROOT / 'config/pharmademand/chronos2_small_lora_v1.json').read_text())
    assert len(config['covariates']) == 10 and not any(x.startswith('rnsa__') for x in config['covariates'])


def test_monthly_sources_integrity_and_availability():
    folder = RUN / 'sources'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected
    table = pd.read_parquet(folder / 'mensuels.parquet')
    reference = pd.Timestamp(manifest['reference'])
    assert np.isfinite(table.valeur).all()
    assert pd.to_datetime(table.available_at, utc=True).le(reference).all()
    closed = (table.periode + pd.offsets.MonthBegin()).dt.tz_localize('Europe/Paris').dt.tz_convert('UTC')
    assert closed.le(reference).all()
    assert not table.duplicated(['periode', 'variable']).any()
    assert not table.variable.str.startswith(('rnsa__', 'atmo')).any()


def test_sixteen_real_forecasts_are_valid_and_chronos_only():
    frame = pd.read_parquet(RUN / 'host_16/previsions.parquet')
    assert len(frame) == 48 and frame.atc3.nunique() == 16
    assert set(frame.horizon) == {1, 3, 6}
    assert frame.adaptateur_version.eq('LoRA-V1').all()
    assert frame.statut_inference.eq('chronos_ok').all()
    assert np.isfinite(frame[['prevision_boites', 'p10', 'p90']]).all().all()
    assert frame.prevision_boites.ge(0).all()
    assert frame.p10.le(frame.prevision_boites).all() and frame.prevision_boites.le(frame.p90).all()


def test_real_http_r06a_matches_local_inputs_and_dates():
    data = json.loads((RUN / 'api_r06a.json').read_text(encoding='utf-8'))
    frame = pd.DataFrame(data['previsions'])
    assert len(frame) == 3 and frame.atc3.eq('R06A').all()
    assert frame.adaptateur_version.eq('LoRA-V1').all()
    assert frame.date_reference.eq(pd.Timestamp.now(tz='Europe/Paris').date().isoformat()).all()
    origin = pd.Timestamp.now(tz='Europe/Paris').tz_localize(None).to_period('M')
    assert all(row.mois_cible == str(origin + row.horizon) for row in frame.itertuples())
    assert len(data['provenance']['fraicheur']) == 10
    assert not data['provenance']['entrainement_execute']
    host = pd.read_parquet(RUN / 'host_16/previsions.parquet')
    ref = host[host.atc3.eq('R06A')].sort_values('horizon').prevision_boites.to_numpy()
    # Deux environnements CPU ; la différence maximale autorisée est fixée avant lecture des résultats.
    np.testing.assert_allclose(frame.sort_values('horizon').prevision_boites, ref, rtol=1e-5, atol=1.)


def test_docker_volumes_protect_data_and_ui_is_served():
    inspected = json.loads((RUN / 'docker_pharmasupply_api.json').read_text())
    data = next(m for m in inspected['Mounts'] if m['Destination'] == '/workspace/data')
    assert data['RW'] is False
    assert requests.get('http://127.0.0.1:8518/_stcore/health', timeout=10).status_code == 200
