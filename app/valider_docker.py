"""Validation réelle Docker : build, services, modèles, volumes et recréation."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.deploiement import DockerValidation
from pharmasupply.application.jobs import ecrire

SNAPSHOT = r'''
import json,hashlib,uuid
from pathlib import Path
from pharmasupply.application.security import api_key
root=Path('/workspace')
CREATE_MARKERS = False
marker=root/'data/processed/application25/persistence.json'
state=Path('/state/persistence25.json')
if CREATE_MARKERS:
 marker.parent.mkdir(parents=True,exist_ok=True)
 if not marker.exists():marker.write_text(json.dumps({'controle':'persistance Docker 25','jeton':uuid.uuid4().hex}))
 if not state.exists():state.write_text(json.dumps({'controle':'volume nomme Docker 25','jeton':uuid.uuid4().hex}))
pointer=json.loads((root/'data/metadata/pharmasentinel_veille23_courant.json').read_text())
files={'temoin_donnees':marker,'temoin_volume':state,'corpus':root/pointer['corpus'],
       'embeddings':root/pointer['index']/'embeddings.npy'}
hashes={}
for name,path in files.items():
 with path.open('rb') as stream:hashes[name]=hashlib.file_digest(stream,'sha256').hexdigest()
print(json.dumps({'empreintes':hashes,'cle_sha256':hashlib.sha256(api_key(root).encode()).hexdigest()}))
'''


def attendre(validation):
    for _ in range(90):
        try:
            data = validation.exec_json("interface", "from pharmasupply.application.client import ApiClient; from pathlib import Path; import json; print(json.dumps(ApiClient(Path('/workspace')).request('GET','/health')))")
            ui = requests.get("http://127.0.0.1:" + validation.env["PHARMASUPPLY_UI_PORT"] + "/_stcore/health", timeout=3)
            if data["statut"] == "ok" and ui.status_code == 200:
                return
        except (OSError, ValueError, subprocess.SubprocessError, requests.RequestException):
            pass
        time.sleep(2)
    raise TimeoutError("Les services ne sont pas disponibles.")


def services(validation):
    text = validation.capture(["compose", "-p", validation.projet, "-f", "compose.yaml", "ps", "--format", "json"])
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def valider(executer=False):
    validation = DockerValidation(ROOT)
    path = validation.folder / "docker_resultats.json"
    report = {"diagnostic": validation.diagnostic(), "construction_executee": False, "image_construite": False,
              "tests_modeles_executes": False, "persistance_testee": False, "redemarrages_testes": False}
    ecrire(path, report)
    if not report["diagnostic"]["disponible"] or not executer:
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return report
    try:
        for args, name, timeout in [(["config", "--quiet"], "compose_configuration", 30),
                                    (["build", "api"], "construction", 5400),
                                    (["up", "-d", "--no-build"], "demarrage", 180)]:
            result = validation.compose(args, name, timeout)
            report[name] = result
            if name == "construction":
                report["construction_executee"] = True
            ecrire(path, report)
            if result.get("code") != 0:
                raise RuntimeError("Échec : " + name + ". Consulter " + result.get("journal", "le journal"))
            if name == "construction":
                report["image_construite"] = True
        attendre(validation)
        report["services_initiaux"] = services(validation)
        result = validation.compose(["exec", "-T", "interface", "python", "app/verification_docker_interne.py"],
                                    "parcours_modeles", 2400)
        report["parcours_commande"] = result
        log = (ROOT / result["journal"]).read_text(encoding="utf-8")
        if result.get("code") != 0:
            raise RuntimeError("Le parcours réel Docker a échoué ; consulter parcours_modeles.log.")
        payload = next(line.split("PHARMASUPPLY_RESULT=", 1)[1] for line in log.splitlines() if line.startswith("PHARMASUPPLY_RESULT="))
        report["parcours"] = json.loads(payload)
        report["tests_modeles_executes"] = True
        initial = validation.exec_json("api", SNAPSHOT.replace("CREATE_MARKERS = False", "CREATE_MARKERS = True"))
        report["persistance_avant"] = initial
        for args, name in [(["restart", "api", "interface", "veille"], "redemarrage"),
                           (["up", "-d", "--no-build", "--force-recreate"], "recreation")]:
            result = validation.compose(args, name, 180)
            report[name] = result
            if result.get("code") != 0:
                raise RuntimeError("Échec : " + name)
            attendre(validation)
            current = services(validation)
            ids_before = {s["Service"]: s["ID"] for s in report["services_initiaux"]}
            ids_after = {s["Service"]: s["ID"] for s in current}
            if name == "redemarrage" and ids_before != ids_after:
                raise AssertionError("Le redémarrage a changé les identifiants des conteneurs.")
            if name == "recreation" and any(ids_before[k] == ids_after[k] for k in ids_before):
                raise AssertionError("La recréation n'a pas remplacé chaque conteneur.")
            report["services_apres_" + name] = current
            after = validation.exec_json("api", SNAPSHOT)
            report["persistance_apres_" + name] = after
            if after != initial:
                raise AssertionError("Un artefact persistant a changé après " + name)
            job_id = report["parcours"]["demand_job"]
            rows = validation.exec_json("interface", "from pathlib import Path; import json; from pharmasupply.application.client import ApiClient; print(json.dumps(ApiClient(Path('/workspace')).result('" + job_id + "')['previsions']))")
            if rows != report["parcours"]["previsions"]:
                raise AssertionError("Prévisions persistées différentes après " + name)
            ecrire(path, report)
        report.update(persistance_testee=True, redemarrages_testes=True, reussi=True)
        report["services"] = services(validation)
        report["montages"] = {s["Service"]: json.loads(validation.capture(["inspect", s["ID"], "--format", "{{json .Mounts}} "])) for s in report["services"]}
        api_mounts = {m["Destination"]: m for m in report["montages"]["api"]}
        if api_mounts["/workspace/models"]["RW"] or api_mounts["/cache/huggingface"]["RW"]:
            raise AssertionError("Les modèles ou le cache ne sont pas montés en lecture seule.")
        if not api_mounts["/workspace/data"]["RW"]:
            raise AssertionError("Le dossier de données n'est pas accessible en écriture.")
        report["montages_verifies"] = True
    except Exception as error:  # noqa: BLE001 — état réel durable pour le notebook.
        report.update(reussi=False, erreur=str(error))
    ecrire(path, report)
    print({k: v for k, v in report.items() if k in {"reussi", "erreur", "tests_modeles_executes", "persistance_testee", "redemarrages_testes"}}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executer", action="store_true", help="Construire et lancer uniquement la pile de validation locale.")
    args = parser.parse_args()
    result = valider(args.executer)
    raise SystemExit(0 if not args.executer or result.get("reussi") else 1)
