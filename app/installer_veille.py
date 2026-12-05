"""Installer la tâche locale avec l'outil Windows natif, sans modifier les stratégies système."""

import os
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.jobs import ecrire


def decoder(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp850", errors="replace")


def installer():
    if os.name != "nt":
        raise RuntimeError("Cet installateur utilise le Planificateur de tâches Windows.")
    python = ROOT / ".venv-rag/Scripts/python.exe"
    existing = subprocess.run(["schtasks.exe", "/Query", "/TN", "PharmaSentinel-Veille-Quotidienne", "/XML"], capture_output=True, timeout=30)
    if existing.returncode == 0:
        tree = ET.fromstring(decoder(existing.stdout))
        arguments = tree.findtext(".//{*}Arguments", "")
        executable = tree.findtext(".//{*}Command", "").strip('"')
        if Path(executable).resolve() != python.resolve() or "pharmasupply.pharmasentinel.veille" not in arguments:
            raise RuntimeError("Une autre tâche porte ce nom ; elle est conservée.")
    command = subprocess.list2cmdline([str(python), "-m", "pharmasupply.pharmasentinel.veille", "--root", str(ROOT)])
    result = subprocess.run(["schtasks.exe", "/Create", "/TN", "PharmaSentinel-Veille-Quotidienne",
        "/SC", "DAILY", "/ST", "07:30", "/TR", command, "/IT", "/RL", "LIMITED", "/F"],
        capture_output=True, timeout=30)
    message = decoder(result.stdout + result.stderr).strip()
    status = {"statut": "active à 7 h 30" if result.returncode == 0 else "installation Windows non aboutie",
              "heure": "07:30", "code_retour": result.returncode, "message": message,
              "declenchement_ouverture": True, "declenchement_application_ouverte": True}
    ecrire(ROOT / "data/metadata/application24_planification.json", status)
    print(json.dumps(status, ensure_ascii=True))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(installer())
