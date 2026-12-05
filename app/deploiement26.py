"""Contrôles de préparation publique, sans publication, collecte ou inférence."""

import ast
import hashlib
import json
import os
import re
import subprocess
import tomllib
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]


def extrait(fichier, fonction=None, debut=None, fin=None):
    """Lire le véritable code ; une extraction AST ne l'exécute pas."""
    text = (ROOT / fichier).read_text(encoding="utf-8")
    lines = text.splitlines()
    if fonction:
        node = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fonction)
        return "\n".join(lines[node.lineno - 1:node.end_lineno])
    return "\n".join(lines[debut:fin])


def git_etat():
    # Ne jamais afficher git remote -v : une URL peut contenir un jeton.
    result = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    version = subprocess.run(["git", "--version"], capture_output=True, text=True, check=False)
    return {"version": version.stdout.strip(), "depot_existant": result.returncode == 0,
            "racine": result.stdout.strip() if result.returncode == 0 else None,
            "depot_cree": False, "commit_execute": False, "push_execute": False}


def verifier_archives():
    report = json.loads((ROOT / "reports/deploiement25/github_preparation.json").read_text(encoding="utf-8"))
    checks, files = [], []
    for kind, info in report["archives"].items():
        path = ROOT / info["chemin"]
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            forbidden = [name for name in names if name.startswith(("models/", "data/", ".venv", "tmp/", ".cache/"))
                         or name.endswith(("secrets.toml", ".key", ".gguf", ".safetensors", ".parquet")) or Path(name).name == ".env"]
            changed = [name for name in names if (ROOT / name).is_file() and name not in {"README.md", ".gitignore"}
                       and archive.read(name) != (ROOT / name).read_bytes()]
            # Détecter des clés affectées en clair, sans jamais en imprimer la valeur.
            secret_files = []
            for name in names:
                if name.endswith((".py", ".toml", ".yaml", ".json")):
                    body = archive.read(name).decode("utf-8", errors="replace")
                    for match in re.finditer(r'PHARMASUPPLY_API_KEY\s*=\s*["\']([^"\']+)["\']', body):
                        if not match[1].startswith("REMPLACER"):
                            secret_files.append(name)
            checks.append({"Archive": kind, "Fichiers": len(names), "Taille Ko": round(path.stat().st_size / 1024, 1),
                "Poids/données/secrets exclus": not forbidden and not secret_files,
                "Code applicatif identique": not changed, "SHA-256": hashlib.sha256(path.read_bytes()).hexdigest()})
            files += [{"Archive": kind, "Fichier": name} for name in names]
    return checks, files


def preparer_frontend():
    """Matérialiser l'archive existante ; ne créer aucun dépôt Git et ne rien écraser."""
    target = ROOT / "tmp/deploiement26/frontend"
    target.mkdir(parents=True, exist_ok=True)
    if (target / ".git").exists():
        return {"dossier": str(target), "depot_existant_reutilise": True, "extraction_executee": False}
    path = ROOT / "reports/deploiement25/pharmasupply_frontend_github.zip"
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            destination = (target / name).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise ValueError("Chemin d'archive refusé.")
            if destination.exists() and destination.read_bytes() != archive.read(name):
                raise ValueError("Un fichier de préparation a été modifié ; conservation de la copie existante.")
        archive.extractall(target)
    return {"dossier": str(target), "depot_existant_reutilise": False, "extraction_executee": True,
            "fichiers": len(archive.namelist()), "git_init_execute": False}


def verifier_transfert():
    path = ROOT / "reports/deploiement25/actifs_a_transferer.txt"
    names = path.read_text(encoding="utf-8").splitlines()
    paths = [(ROOT / name).resolve() for name in names if name]
    if any(not p.is_relative_to(ROOT) for p in paths):
        raise ValueError("Chemin de transfert extérieur au projet.")
    missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.is_file()]
    pointer = json.loads((ROOT / "data/metadata/pharmasentinel_veille23_courant.json").read_text(encoding="utf-8"))
    required = [pointer[k] for k in ["corpus", "inventaire", "registre"]]
    required += [pointer["index"] + "/manifest.json", pointer["index"] + "/embeddings.npy"]
    bdpm_path = ROOT / "data/metadata/referentiels27/bdpm_courant.json"
    if bdpm_path.exists():
        required += [bdpm_path.relative_to(ROOT).as_posix(), json.loads(bdpm_path.read_text(encoding="utf-8"))["fichier"]]
    return {"Fichiers projet listés": len(paths), "Fichiers absents": len(missing),
            "Taille projet Gio": round(sum(p.stat().st_size for p in paths if p.is_file()) / 1024**3, 3),
            "Corpus et index courants présents dans le manifeste": set(required) <= set(names),
            "Cache Chronos": "Transfert séparé selon le guide du notebook 25", "Transfert exécuté": False}


def controles_locaux():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from pharmasupply.application.deploiement import DockerValidation

    docker = DockerValidation(ROOT)
    docker.folder = ROOT / "reports/deploiement26"
    docker.folder.mkdir(parents=True, exist_ok=True)
    results = []
    for label, url in [("FastAPI locale", "http://127.0.0.1:8005/health"),
                       ("Streamlit local", "http://127.0.0.1:8505/_stcore/health")]:
        try:
            response = requests.get(url, timeout=5, allow_redirects=False)
            results.append({"Contrôle": label, "Statut": "Réussi" if response.status_code == 200 else "Échec", "HTTP": response.status_code})
        except requests.RequestException:
            results.append({"Contrôle": label, "Statut": "Indisponible", "HTTP": None})
    script = "from pathlib import Path;import json;from pharmasupply.application.client import ApiClient;c=ApiClient(Path('/workspace'));print(json.dumps({'sante':c.request('GET','/health')['statut'],'classes':len(c.catalogue()['classes'])}))"
    try:
        communication = docker.exec_json("interface", script, timeout=60)
        results.append({"Contrôle": "Streamlit → FastAPI (GET authentifié)", "Statut": "Réussi" if communication == {"sante": "ok", "classes": 16} else "Échec", "HTTP": None})
    except (OSError, ValueError, subprocess.SubprocessError):
        results.append({"Contrôle": "Streamlit → FastAPI (GET authentifié)", "Statut": "Non disponible", "HTTP": None})
    try:
        schema = requests.get("http://127.0.0.1:8005/openapi.json", timeout=5).json()
        expected = {"/v1/previsions/actuelles", "/v1/questions", "/v1/decision"}
        results.append({"Contrôle": "Routes déclarées des trois modules", "Statut": "Réussi" if expected <= set(schema["paths"]) else "Échec", "HTTP": 200})
    except (requests.RequestException, ValueError, KeyError):
        results.append({"Contrôle": "Routes déclarées des trois modules", "Statut": "Non disponible", "HTTP": None})
    configuration = docker.commande(["compose", "-f", "deploy/backend/compose.yaml", "--env-file", "deploy/backend/.env.example", "config", "--quiet"], "compose_public_configuration", 30)
    results.append({"Contrôle": "Syntaxe Compose du serveur distant", "Statut": "Réussi" if configuration.get("code") == 0 else "Non disponible", "HTTP": None})
    try:
        mounts = json.loads(docker.capture(["inspect", "pharmasupply-validation25-api-1", "--format", "{{json .Mounts}} "]))
        table = {m["Destination"]: m for m in mounts}
        passed = table["/workspace/data"]["RW"] and not table["/workspace/models"]["RW"] and not table["/cache/huggingface"]["RW"]
        results.append({"Contrôle": "Données persistantes et modèles en lecture seule", "Statut": "Réussi" if passed else "Échec", "HTTP": None})
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        results.append({"Contrôle": "Données persistantes et modèles en lecture seule", "Statut": "Non disponible", "HTTP": None})
    return results


def controles_publics():
    """Tester seulement des URL réellement configurées ; ne rien publier."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from pharmasupply.application.client import ApiClient, ApiError
    config = {}
    secret_file = ROOT / ".streamlit/secrets.toml"
    if secret_file.exists():
        config = tomllib.loads(secret_file.read_text(encoding="utf-8"))
    api_url = os.environ.get("PHARMASUPPLY_API_URL", config.get("PHARMASUPPLY_API_URL", ""))
    key = os.environ.get("PHARMASUPPLY_API_KEY", config.get("PHARMASUPPLY_API_KEY", ""))
    streamlit_url = os.environ.get("PHARMASUPPLY_STREAMLIT_URL", config.get("PHARMASUPPLY_STREAMLIT_URL", ""))
    rows = []
    for name, url in [("API HTTPS publique", api_url), ("Streamlit public", streamlit_url)]:
        parsed = urlparse(url)
        if not url or any(x in url for x in ["votre-domaine", "REMPLACER", "example.com", "exemple.fr"]):
            rows.append({"Contrôle": name, "État": "Non exécuté : URL publique non configurée", "HTTP": None})
            continue
        try:
            # La validation distante refuse HTTP, localhost et les adresses privées.
            ApiClient(ROOT, url=url, key=key or "controle-connectivite-sans-secret", remote=True)
            response = requests.get(url.rstrip("/") + ("/health" if name.startswith("API") else ""),
                                    timeout=(5, 15), allow_redirects=False)
            rows.append({"Contrôle": name, "État": "TLS accepté, connexion réussie" if response.status_code == 200 else "Réponse HTTP à vérifier", "HTTP": response.status_code})
            if name.startswith("API") and key:
                data = ApiClient(ROOT, url=url, key=key, remote=True).catalogue()
                rows.append({"Contrôle": "API publique authentifiée", "État": "Réussi" if len(data["classes"]) == 16 else "À vérifier", "HTTP": 200})
            elif name.startswith("API"):
                rows.append({"Contrôle": "API publique authentifiée", "État": "Non exécuté : clé distante manquante", "HTTP": None})
        except (ApiError, requests.RequestException, ValueError, KeyError):
            rows.append({"Contrôle": name, "État": "Configuration refusée ou connexion impossible", "HTTP": None})
    # Ni URL contenant des identifiants, ni clé, ni en-tête ne sont retournés.
    return rows


INSTALLATION_UBUNTU = r'''# Sur le futur serveur Ubuntu 24.04 x86_64, après accord sur l'hébergement.
uname -m
cat /etc/os-release
# Si Docker est déjà installé, passer directement aux commandes de vérification.
sudo apt-get update
sudo apt-get install --yes ca-certificates curl python3
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo tee /etc/apt/keyrings/docker.asc >/dev/null
sudo chmod 0644 /etc/apt/keyrings/docker.asc
printf 'Types: deb\nURIs: https://download.docker.com/linux/ubuntu\nSuites: noble\nComponents: stable\nArchitectures: amd64\nSigned-By: /etc/apt/keyrings/docker.asc\n' | sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null
sudo apt-get update
sudo apt-get install --yes docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo docker version
sudo docker compose version
# Répertoires de destination accessibles au compte SSH pour les transferts privés.
sudo install -d -m 0755 -o "$(id -u)" -g "$(id -g)" /srv/pharmasupply /srv/pharmasupply/code /srv/pharmasupply/data /srv/pharmasupply/models /srv/pharmasupply/huggingface'''

SERVEUR_LINUX = r'''# Code backend déjà préparé au notebook 25 : extraire l'archive privée ici.
cd /srv/pharmasupply/code
python3 -m zipfile -e pharmasupply_backend_github.zip .
# Les artefacts du manifeste sont transférés séparément dans /srv/pharmasupply/.
# data/ et models/ conservent leurs chemins relatifs ; cache HF dans huggingface/hub/.
sudo install -d -m 0700 -o 1000 -g 1000 /srv/pharmasupply/secrets
# Créer la clé uniquement si elle n'existe pas : une relance conserve la clé.
sudo python3 - <<'PY'
import os, secrets
from pathlib import Path
path = Path('/srv/pharmasupply/secrets/api.key')
if not path.exists():
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, 'w') as stream:
        stream.write(secrets.token_urlsafe(48))
    os.chown(path, 1000, 1000)
PY
sudo chown -R 1000:1000 /srv/pharmasupply/data
# Ne pas écraser un .env déjà configuré.
test -e deploy/backend/.env || cp deploy/backend/.env.example deploy/backend/.env
chmod 600 deploy/backend/.env
# Renseigner le domaine réel et les chemins Linux dans .env avant la suite.
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml config --quiet
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml build api
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml up -d --no-build
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml ps
# Lire les journaux serveur sans publier leur contenu ni la clé.
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml logs --tail 20 api veille https'''

SAUVEGARDE_LINUX = r'''# Attendre la fin des travaux avant cette courte maintenance.
cd /srv/pharmasupply/code
backup_dir=/srv/pharmasupply/sauvegardes/$(date -u +%Y%m%dT%H%M%SZ)
sudo install -d -m 0700 "$backup_dir"
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml stop
sudo tar -czf "$backup_dir/data.tar.gz" -C /srv/pharmasupply data
# Sauvegarder aussi les certificats TLS, qui contiennent des clés privées.
https_id=$(sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml ps -aq https)
sudo docker cp "$https_id:/data" "$backup_dir/caddy-data"
sudo chmod -R go-rwx /srv/pharmasupply/sauvegardes
sudo docker compose --env-file deploy/backend/.env -f deploy/backend/compose.yaml start
# Garder une copie chiffrée hors serveur ; tester la restauration sur un dossier distinct.
# Conserver la clé API séparément dans un gestionnaire de secrets. Jamais dans Git.'''
