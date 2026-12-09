"""Refuser les actifs privés et signatures de secrets, sans afficher leurs valeurs."""
import argparse
import re
import subprocess
from pathlib import PurePosixPath


PRIVATE_SUFFIXES = {'.parquet', '.csv', '.xlsx', '.xls', '.zip', '.safetensors',
                    '.gguf', '.pt', '.pth', '.bin', '.joblib', '.pkl', '.key', '.ipynb',
                    '.ckpt', '.onnx', '.pem', '.p12'}
PRIVATE_PARTS = {'data', 'models', 'checkpoints', 'reports', 'archives', '.venv', 'tmp'}
SIGNATURES = [rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
              rb'gh[pousr]_[A-Za-z0-9]{30,}', rb'github_pat_[A-Za-z0-9_]{40,}',
              rb'hf_[A-Za-z0-9]{30,}', rb'AKIA[0-9A-Z]{16}']


def private_path(name):
    path = PurePosixPath(name)
    return (path.suffix.lower() in PRIVATE_SUFFIXES
            or bool(PRIVATE_PARTS.intersection(path.parts))
            or path.name == 'secrets.toml'
            or (path.name.startswith('.env') and path.name != '.env.example'))


def scan(base='HEAD'):
    def git(*args):
        return subprocess.check_output(['git', *args])
    tracked = git('ls-files', '-z').decode().split('\0')
    unsafe = [p for p in tracked if p and private_path(p)]
    # Parcourir aussi les blobs retirés de l'arbre courant, pas seulement .gitignore.
    objects = git('rev-list', '--objects', base).decode().splitlines()
    blobs = {}
    for row in objects:
        sha, _, name = row.partition(' ')
        if name:
            if private_path(name):
                unsafe.append(name)
            blobs[sha] = name
    # Un seul processus pour les métadonnées et le contenu des objets Git.
    proc = subprocess.Popen(['git', 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    hits = []
    try:
        for sha, name in blobs.items():
            proc.stdin.write((sha+'\n').encode()); proc.stdin.flush()
            header = proc.stdout.readline().decode().strip().split()
            size = int(header[2]); content = proc.stdout.read(size); proc.stdout.read(1)
            if header[1] == 'blob' and any(re.search(p, content) for p in SIGNATURES):
                hits.append(name)
    finally:
        proc.stdin.close(); proc.stdout.close(); proc.wait()
    if unsafe or hits:
        raise SystemExit('Publication refusee : chemins prives='+str(sorted(set(unsafe)))
                         +'; signatures de secrets dans='+str(sorted(set(hits))))
    print(f'Publication controlee : {len([p for p in tracked if p])} fichiers suivis ; '
          f'{len(blobs)} objets historiques ; aucune signature interdite.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='HEAD')
    scan(parser.parse_args().base)
