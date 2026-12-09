"""Contrôle isolé du conteneur V1 ; aucune inférence ni exposition de port hôte."""
import argparse
import json
import subprocess
import time
import uuid


def verify(image):
    name = 'pharmasupply-ci18c-' + uuid.uuid4().hex[:12]
    def docker(*args, check=True):
        return subprocess.run(['docker', *args], capture_output=True, text=True,
                              encoding='utf-8', check=check)
    try:
        docker('run', '--detach', '--name', name, '--network=none', '--read-only',
               '--cap-drop=ALL', '--security-opt=no-new-privileges',
               '--tmpfs', '/tmp:rw,nosuid,nodev',
               '--tmpfs', '/state:rw,nosuid,nodev,uid=1000,gid=1000',
               '--tmpfs', '/workspace/data:rw,nosuid,nodev,uid=1000,gid=1000', image)
        probe = """import json,urllib.request,urllib.error
assert json.load(urllib.request.urlopen('http://127.0.0.1:8000/health'))['statut']=='ok'
try:
    urllib.request.urlopen('http://127.0.0.1:8000/v1/alimentation')
except urllib.error.HTTPError as error:
    assert error.code==401
else:
    raise AssertionError('API non protegee')
print('FastAPI: health 200; authentification 401')
"""
        deadline = time.monotonic() + 90
        while True:
            response = docker('exec', name, 'python', '-c', probe, check=False)
            if response.returncode == 0:
                break
            if time.monotonic() > deadline:
                raise RuntimeError('FastAPI non disponible apres 90 secondes')
            time.sleep(2)
        print(response.stdout.strip())
        imports = """import importlib.metadata as m,json,os
import torch,chronos,peft,fastapi
from pathlib import Path
expected={'torch':'2.13.0+cpu','chronos-forecasting':'2.3.3.dev0','fastapi':'0.165.0'}
assert all(m.version(k)==v for k,v in expected.items())
assert os.getuid()!=0
assert not list(Path('/cache/huggingface').rglob('*.safetensors'))
assert not list(Path('/workspace').rglob('*.parquet'))
print(json.dumps({'versions':expected,'poids_embarques':False,'utilisateur_root':False}))
"""
        print(docker('exec', name, 'python', '-c', imports).stdout.strip())
        return {'api_health': 200, 'api_without_key': 401, 'private_assets': False}
    finally:
        # Seul ce conteneur éphémère est supprimé ; aucun volume du 18b n'est monté.
        docker('rm', '--force', name, check=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='pharmasupply-v1:ci')
    args = parser.parse_args()
    print(json.dumps(verify(args.image)))
