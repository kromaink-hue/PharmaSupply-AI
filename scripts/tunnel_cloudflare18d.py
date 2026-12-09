"""Supervision du Quick Tunnel existant : FastAPI 8018, clé conservée hors Git."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.application.jobs import verrou_processus

URL_PATTERN = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com(?![a-z0-9.-])')


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def health(url):
    try:
        with urlopen(url+'/health', timeout=8) as response:
            return response.status == 200 and json.load(response).get('statut') == 'ok'
    except Exception:
        return False


def find_url(log):
    if not log.exists():
        return None
    matches = URL_PATTERN.findall(log.read_text(encoding='utf-8', errors='replace'))
    return matches[-1] if matches else None


def secrets_file(folder, url, key_path):
    # Fichier local seulement : aucune valeur de clé dans stdout, journaux ou notebook.
    key = key_path.read_text(encoding='utf-8').strip()
    if len(key) < 32:
        raise ValueError('Clé API existante absente ou invalide')
    path = folder/'streamlit_secrets.toml'
    path.write_text('PHARMASUPPLY_API_URL = '+json.dumps(url)+'\n'
                    +'PHARMASUPPLY_API_KEY = '+json.dumps(key)+'\n', encoding='utf-8')
    return path


def supervise(root, run):
    folder = run/'tunnel18d'; folder.mkdir(parents=True, exist_ok=True)
    executable = root/'tools/cloudflared.exe'
    if not executable.is_file():
        raise FileNotFoundError('Distribution officielle cloudflared absente de tools/')
    child = None
    with verrou_processus(folder/'supervisor.lock', timeout=1):
        (folder/'stop.request').unlink(missing_ok=True)
        write_json(folder/'supervisor.json', {'pid': os.getpid(), 'started_at': now()})
        attempts = 0
        try:
            while not (folder/'stop.request').exists():
                if child is None or child.poll() is not None:
                    attempts += 1
                    if attempts > 1:
                        for _ in range(min(60, 2**min(attempts, 6))):
                            if (folder/'stop.request').exists():
                                break
                            time.sleep(1)
                        if (folder/'stop.request').exists():
                            break
                    log = folder/('cloudflared_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.log')
                    with log.open('wb') as output:
                        child = subprocess.Popen([str(executable), 'tunnel', '--url', 'http://127.0.0.1:8018',
                            '--no-autoupdate', '--protocol', 'http2', '--output', 'json'],
                            stdout=output, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    url = None
                discovered = find_url(log)
                if discovered and discovered != url:
                    url = discovered
                    secrets_file(folder, url, run/'state/api.key')
                    (folder/'api_url.txt').write_text(url, encoding='utf-8')
                    (folder/'attention_streamlit.txt').write_text(
                        'Nouvelle URL Quick Tunnel : '+url+'\n'
                        +'Mettre à jour les deux lignes de streamlit_secrets.toml dans Streamlit Secrets.\n',
                        encoding='utf-8')
                local_ok = health('http://127.0.0.1:8018')
                public_ok = health(url) if url and local_ok else False
                marker = folder/'streamlit_confirmed.json'
                confirmed = json.loads(marker.read_text(encoding='utf-8')).get('url') if marker.exists() else None
                state = {'checked_at': now(), 'url': url, 'backend_health': local_ok,
                         'https_health': public_ok, 'worker_pid': os.getpid(), 'tunnel_pid': child.pid,
                         'attempts': attempts, 'streamlit_update_required': bool(url and url != confirmed),
                         'status': 'connected' if public_ok else 'reconnecting',
                         'port': 8018, 'log_file': log.name}
                write_json(folder/'status.json', state)
                # Laisser cloudflared se reconnecter : recréer le processus changerait l'URL.
                for _ in range(10):
                    if (folder/'stop.request').exists():
                        break
                    time.sleep(1)
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            write_json(folder/'status.json', {'status': 'stopped', 'checked_at': now(), 'url': None})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['supervise', 'status', 'stop', 'confirm-streamlit'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(); folder = args.run/'tunnel18d'
    if args.command == 'supervise':
        supervise(args.root.resolve(), args.run.resolve())
    elif args.command == 'stop':
        (folder/'stop.request').touch()
        print('Arrêt demandé uniquement au tunnel 18d.')
    elif args.command == 'confirm-streamlit':
        state = json.loads((folder/'status.json').read_text(encoding='utf-8'))
        write_json(folder/'streamlit_confirmed.json', {'url': state['url'], 'confirmed_at': now()})
        print('Configuration Streamlit déclarée enregistrée ; test navigateur à confirmer séparément.')
    else:
        print((folder/'status.json').read_text(encoding='utf-8'))
