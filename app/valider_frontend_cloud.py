"""Démarrage de l'archive publique avec les seules dépendances d'interface installées."""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verifier():
    from streamlit.testing.v1 import AppTest

    target = ROOT / "tmp/deploiement25/frontend_github"
    target.mkdir(parents=True, exist_ok=True)
    archive_path = ROOT / "reports/deploiement25/pharmasupply_frontend_github.zip"
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            destination = (target / member).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise ValueError("Chemin d'archive invalide.")
        archive.extractall(target)
    # L'archive est un dépôt autonome : les imports doivent provenir de son contenu.
    sys.path[:0] = [str(target), str(target / "src")]
    app = AppTest.from_file(str(target / "cloud/streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.error  # Aucune API distante n'a encore été configurée.
    assert not any(name in sys.modules for name in ["torch", "transformers", "fastapi"])
    report = {"demarrage_archive_frontend": True, "python": sys.version.split()[0],
              "dependances_modeles_importees": False, "erreurs_python_streamlit": len(app.exception),
              "api_distante_configuree": False, "inference_distante_testee": False,
              "message_configuration_affiche": True,
              "methode": "Streamlit AppTest dans un environnement virtuel sans dependances de modeles ; aucune reponse modele simulee."}
    path = ROOT / "reports/deploiement25/frontend_isole.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    verifier()
