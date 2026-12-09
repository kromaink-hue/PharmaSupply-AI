"""Construire une copie publique de code, sans modifier les originaux."""
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'tmp/publication_complete'


def nettoyer(text):
    # Remplacer uniquement les racines personnelles, sans changer les algorithmes.
    text = re.sub(r'C:[/\\]Users[/\\][^/\\\s\"\']+', '~', text, flags=re.I)
    return text


def preparer():
    TARGET.mkdir(parents=True, exist_ok=True)
    paths = []
    for folder in ['src', 'scripts', 'tests', 'app', 'front', 'cloud', 'config', 'deploy', '.github']:
        for p in (ROOT / folder).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts:
                continue
            if p.suffix not in {'.py', '.ps1', '.toml', '.yaml', '.yml', '.json', '.txt'} and p.name not in {'Dockerfile', 'Caddyfile', '.env.example'}:
                continue
            if p.name.startswith('preparer_notebook') or p.name in {'preparer_notebook.py', 'produire_bilan.py', 'sources_locales_20261106.json'}:
                continue
            paths.append(p)
    paths += [ROOT / n for n in ['compose.yaml', 'pyproject.toml', 'uv.lock', '.python-version', '.dockerignore', '.env.example', '.streamlit/config.toml', '.streamlit/secrets.example.toml', 'requirements-geodair.txt', 'telecharger_geodair_corrige.py', 'telecharger_pollution_kaggle.py']]
    for p in paths:
        name = p.relative_to(ROOT)
        dest = TARGET / name
        content = nettoyer(p.read_text(encoding='utf-8-sig'))
        if p.suffix == '.py':
            try:
                ast.parse(content)
            except SyntaxError:
                # Fragment historique incomplet, conservé tel quel sans l'inventer.
                if dest.exists():
                    dest.unlink()
                dest = dest.with_suffix('.py.txt')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding='utf-8')
    manifest = []
    for nb in sorted((ROOT / 'notebooks').glob('*.ipynb')) + [ROOT / 'Projet.ipynb']:
        cells = json.loads(nb.read_text(encoding='utf-8'))['cells']
        pieces = []
        for i, cell in enumerate(cells):
            if cell['cell_type'] != 'code':
                continue
            code = ''.join(cell['source'])
            if not code.strip():
                continue
            # Les magies Jupyter restent archivées comme commentaires techniques.
            lines = code.splitlines()
            if lines and lines[0].startswith('%%'):
                code = '\n'.join('# ' + line for line in lines)
            else:
                code = '\n'.join('# ' + line if line.lstrip().startswith(('%', '!')) else line for line in lines)
            pieces.append(f'# Cellule {i}\n' + nettoyer(code))
        name = nb.name.removesuffix('.ipynb').removesuffix('.ipynb')
        dest = TARGET / 'notebook_code' / name / 'code.py'
        dest.parent.mkdir(parents=True, exist_ok=True)
        body = '\n\n'.join(pieces) + '\n'
        ast.parse(body)
        dest.write_text(body, encoding='utf-8')
        manifest.append({'etape': name, 'source_sha256': hashlib.sha256(nb.read_bytes()).hexdigest(), 'cellules_code': len(pieces)})
    (TARGET / 'notebook_code/manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (TARGET / '.gitignore').write_text('data/\nmodels/\nreports/\narchives/\nnotebooks/\n*.ipynb\n*.parquet\n*.csv\n*.xlsx\n*.gguf\n*.safetensors\n*.bin\n*.pt\n*.pth\n*.joblib\n*.zip\n*.key\n.env\n.env.*\n!.env.example\n.streamlit/secrets.toml\n.venv*/\n__pycache__/\n*.pyc\n*.egg-info/\ntmp/\n.pytest_cache/\n.ruff_cache/\n', encoding='utf-8')
    (TARGET / 'README.md').write_text('''# PharmaSupply AI

Code technique : PharmaDemand (Chronos-2 Small, LoRA V1 12/24 mois), PharmaSentinel (collecte, BM25 + E5, Gemma 4) et Smart Reorder (décision, stocks locaux, CIP13/ATC3).

`src/` contient les implémentations ; `scripts/` les entraînements et évaluations ; `notebook_code/` le code des étapes originales, sans Markdown ni sorties. Les appels aux modules ne dupliquent pas leurs implémentations. QLoRA reste expérimental : aucun résultat validé n'est revendiqué.

Frontend Community Cloud : branche `main`, entrée `cloud/streamlit_app.py`, Python 3.11, dépendances légères `cloud/requirements.txt`. Configurer `PHARMASUPPLY_API_URL` et `PHARMASUPPLY_API_KEY` dans les secrets Streamlit.

Backend : Docker sur Windows, modèles et données conservés localement ; HTTPS temporaire par Cloudflare Quick Tunnel. Démarrage : `powershell -ExecutionPolicy Bypass -File scripts/demarrer_demo.ps1` depuis le projet local avec ses actifs privés. L'URL du tunnel change à sa recréation : actualiser alors le secret Streamlit. Le PC doit rester allumé.

Aucune donnée, aucun poids, corpus, index ou secret inclus. Stocks d'officine : mémoire de session locale uniquement ; import public désactivé. Les entraînements nécessitent leurs données locales ; les cellules restent des scripts d'étape, pas un lancement global automatique.
''', encoding='utf-8')
    findings = []
    patterns = [r'gh[pousr]_[A-Za-z0-9]{25,}', r'github_pat_[A-Za-z0-9_]{25,}', r'hf_[A-Za-z0-9]{25,}', r'(?m)^-----BEGIN .*PRIVATE KEY-----', r'C:[/\\]Users[/\\]']
    for p in TARGET.rglob('*'):
        if not p.is_file() or '.git' in p.parts:
            continue
        body = p.read_text(encoding='utf-8')
        if p.suffix == '.py':
            try:
                ast.parse(body)
            except SyntaxError as error:
                raise ValueError(f'Python source invalide : {p.relative_to(TARGET)} : {error}') from error
        if p.stat().st_size > 1_000_000 or any(re.search(pattern, body) for pattern in patterns):
            findings.append(p.relative_to(TARGET).as_posix())
    if findings:
        raise ValueError('Publication refusée : ' + ', '.join(findings))
    print(json.dumps({'fichiers': len([p for p in TARGET.rglob('*') if p.is_file() and '.git' not in p.parts]), 'notebooks': len(manifest), 'controle': 'ok'}))


if __name__ == '__main__':
    preparer()
