"""Porte de validation locale inspirée de la CI du support Alyra."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.jobs import ecrire


def verifier():
    folder = ROOT / "reports/application24"
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(__import__("os").environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT / "src"))
    ruff = subprocess.run([sys.executable, "-m", "ruff", "check", "src/pharmasupply/application", "app"],
                          cwd=ROOT, capture_output=True, env=env, text=True, encoding="utf-8")
    (folder / "ruff.log").write_text(ruff.stdout + ruff.stderr, encoding="utf-8")
    if ruff.returncode:
        ecrire(folder / "tests_resultats.json", {"ruff": False, "pytest_execute": False})
        print(ruff.stdout)
        return 1
    command = [sys.executable, "-m", "pytest", "app/tests", "tests/test_moteur_pharmademand.py",
               "tests/test_veille_pharmasentinel.py", "tests/test_rag_v2.py", "-q",
               "--junitxml=" + str(folder / "tests.xml")]
    tests = subprocess.run(command, cwd=ROOT, capture_output=True, env=env, text=True, encoding="utf-8")
    log = tests.stdout + tests.stderr
    (folder / "tests.log").write_text(log, encoding="utf-8")
    count = re.search(r"(\d+) passed", log)
    ecrire(folder / "tests_resultats.json", {"ruff": True, "pytest_execute": True,
        "pytest_reussi": tests.returncode == 0, "tests_reussis": int(count[1]) if count else 0,
        "commande": command, "jeu": "Tests unitaires et d'interface avec fixtures ; régressions des moteurs existants."})
    print(log, flush=True)
    return tests.returncode


if __name__ == "__main__":
    raise SystemExit(verifier())
