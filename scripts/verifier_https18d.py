"""Valider HTTPS et les vraies prévisions V1 existantes ; aucun recalcul inutile."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import requests
from pharmasupply.application.client import ApiClient


def verify(root, run):
    folder = run/'tunnel18d'
    url = (folder/'api_url.txt').read_text(encoding='utf-8').strip()
    key = (run/'state/api.key').read_text(encoding='utf-8').strip()
    client = ApiClient(root, url=url, key=key, remote=True)
    health = requests.get(url+'/health', timeout=(5, 30), allow_redirects=False)
    denied = requests.get(url+'/v1/alimentation', timeout=(5, 30), allow_redirects=False)
    assert health.status_code == 200 and health.json()['statut'] == 'ok'
    assert denied.status_code == 401
    state = client.request('GET', '/v1/alimentation')
    forecast = state.get('forecasts', {})
    if not forecast.get('matches_current_inputs') or forecast.get('status') != 'termine':
        raise RuntimeError('Prévisions V1 à jour absentes : une inférence explicite serait nécessaire.')
    # Le job qualifié du 18b couvre déjà les seize classes : relire ce résultat via HTTPS.
    job_id = forecast['job_id']
    job = client.read(job_id)
    assert job['statut'] == 'termine'
    result = client.result(job_id)
    rows = result['previsions']
    assert len(rows) == 48 and len({row['atc3'] for row in rows}) == 16
    assert {row['horizon'] for row in rows} == {1, 3, 6}
    assert all(row['adaptateur_version'] == 'LoRA-V1' for row in rows)
    local = requests.get('http://127.0.0.1:8018/v1/jobs/'+job_id+'/resultat',
                         headers={'X-API-Key': key}, timeout=(5, 30)).json()
    assert local['previsions'] == rows
    summary = {'url': url, 'https_health': 200, 'without_api_key': 401,
               'job_id': job_id, 'classes': 16, 'forecasts': 48,
               'horizons': [1, 3, 6], 'matches_local': True, 'inference_reexecuted': False,
               'r06a': [row for row in rows if row['atc3'] == 'R06A']}
    (folder/'verification_https.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'r06a'}, ensure_ascii=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(); verify(args.root, args.run)
