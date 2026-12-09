"""Archives de code revues par liste explicite ; aucun poids ni secret envoyé sur GitHub."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.jobs import ecrire

FRONTEND = ["app/__init__.py", "app/streamlit_app.py", "app/ui.py", "app/charts.py", "app/theme.py", "app/presentation.py", "app/decision.py",
            "app/officine.py", "src/pharmasupply/application/stocks_locaux.py",
            "src/pharmasupply/__init__.py", "src/pharmasupply/application/__init__.py",
            "src/pharmasupply/application/client.py", "src/pharmasupply/application/security.py",
            "src/pharmasupply/referentiels/__init__.py", "src/pharmasupply/referentiels/atc3.py",
            "cloud/streamlit_app.py", "cloud/requirements.txt", ".streamlit/secrets.example.toml", ".streamlit/config.toml"]
FRONTEND += ["front/__init__.py", "front/streamlit_app.py", "front/ui.py", "front/charts.py",
             "front/theme.py", "front/presentation.py", "front/decision.py", "front/officine.py", "front/client.py",
             "src/pharmasupply/api/__init__.py", "src/pharmasupply/api/security.py",
             "src/pharmasupply/smart_reorder/__init__.py", "src/pharmasupply/smart_reorder/stocks.py"]

PUBLIC_README = """# PharmaSupply AI

Interface Streamlit des modules PharmaDemand, PharmaSentinel et Smart Reorder. Les modèles, le corpus et la veille sont servis par une API FastAPI distante ; aucun modèle n'est chargé dans Community Cloud.

Dans Streamlit Community Cloud, sélectionner le dépôt GitHub, la branche main, le fichier cloud/streamlit_app.py et Python 3.11. Les dépendances sont dans cloud/requirements.txt.

Configurer PHARMASUPPLY_API_URL (URL HTTPS finale de l'API hébergée) et PHARMASUPPLY_API_KEY dans les secrets de l'application. Le fichier .streamlit/secrets.example.toml décrit le format ; ne publier aucune vraie clé.

La publication de l'interface nécessite une API réellement hébergée avec les modèles Chronos-2 LoRA, E5 et Gemma, les données persistantes et son planificateur quotidien. Un tunnel vers un ordinateur personnel ne remplace pas cet hébergement.
"""


def preparer(root=ROOT):
    root = Path(root)
    folder = root / "reports/deploiement25"
    folder.mkdir(parents=True, exist_ok=True)
    frontend = {p: (root / p).read_bytes() for p in FRONTEND}
    frontend["README.md"] = PUBLIC_README.encode("utf-8")
    frontend[".gitignore"] = b".streamlit/secrets.toml\n.env\n__pycache__/\n*.key\n"
    backend_paths = sorted({*root.glob("src/**/*.py"), *root.glob("config/**/*.json"),
                            *root.glob("app/*.py"), *root.glob("front/*.py"), *root.glob("deploy/backend/*")})
    backend_paths += [root / "deploy/backend/.env.example", root / "app/Dockerfile", root / "app/requirements.txt", root / "app/requirements-officine.txt",
                      root / "scripts/requirements-chronos16.txt", root / ".dockerignore",
                      root / ".streamlit/config.toml", root / "docs/deploiement25.md", root / "docs/pharmadecision.md"]
    backend = {p.relative_to(root).as_posix(): p.read_bytes() for p in backend_paths
               if p.is_file() and p.name not in {".env", "secrets.toml"} and p.suffix != ".key"}
    report = {"publication_executee": False, "archives": {}}
    for name, files in [("frontend", frontend), ("backend", backend)]:
        path = folder / ("pharmasupply_" + name + "_github.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for key, data in sorted(files.items()):
                archive.writestr(key, data)
        report["archives"][name] = {"chemin": path.relative_to(root).as_posix(), "fichiers": sorted(files),
            "octets": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "poids_et_donnees_inclus": False, "vrais_secrets_inclus": False}
    ecrire(folder / "github_preparation.json", report)
    print(json.dumps({name: data["octets"] for name, data in report["archives"].items()}), flush=True)
    return report


if __name__ == "__main__":
    preparer()
