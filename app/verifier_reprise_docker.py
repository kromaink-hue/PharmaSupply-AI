"""Reprendre la validation sur l'image construite, sans reconstruction ni entraînement."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app.valider_docker import SNAPSHOT, attendre, services
from pharmasupply.application.deploiement import DockerValidation
from pharmasupply.application.jobs import ecrire, lire


INFERENCES = r'''
import json
from pathlib import Path
from pharmasupply.application.client import ApiClient
DEMAND_JOB = None
SENTINEL_JOB = None
client = ApiClient(Path('/workspace'))
catalogue = client.catalogue(['R06A', 'J01C'], [1, 3, 6])
demand_id = DEMAND_JOB or client.submit('demand', {'origine':catalogue['origine_max'],
    'classes':['R06A', 'J01C'], 'horizons':[1, 3, 6]})
demand_job = client.wait(demand_id)
assert demand_job['statut'] == 'termine', demand_job
demand = client.result(demand_id)
assert len(demand['previsions']) == 6
assert all(r['statut_inference'] == 'chronos_ok' and r['adaptateur_version'] == 'LoRA-V1'
           for r in demand['previsions'])
sentinel_id = SENTINEL_JOB or client.submit('sentinel',
    {'question':'Que dit le bulletin du 2 décembre 2026 sur la grippe ?'})
sentinel_job = client.wait(sentinel_id)
assert sentinel_job['statut'] == 'termine', sentinel_job
answer = client.result(sentinel_id)
assert answer['generation_executee'] and not answer['fine_tuning']
assert not answer['abstention_finale'] and answer['preuves_acceptees']
assert answer['passages_effectifs'] and all(p['methode'] == 'hybride' for p in answer['passages_effectifs'])
print(json.dumps({'api_url':client.url, 'demand_job':demand_id, 'sentinel_job':sentinel_id,
    'creation_previsions':demand_job['creation'], 'creation_reponse':sentinel_job['creation'],
    'previsions':demand['previsions'], 'chronos_secondes':demand_job['resultat']['secondes'],
    'reponse':answer, 'gemma_secondes':answer['secondes'],
    'inferences_nouvelles_apres_recreation':True}))
'''


def verifier(demand_job=None, sentinel_job=None):
    docker = DockerValidation(ROOT)
    original = lire(docker.folder / "docker_resultats.json")
    if not original.get("reussi"):
        raise RuntimeError("Compléter d'abord le scénario initial, conservé dans docker_resultats.json.")
    report = {"date_debut_utc": datetime.now(timezone.utc).isoformat(), "reussi": False,
              "construction_reexecutee": False, "nouvel_entrainement": False}
    path = docker.folder / "reprise_resultats.json"
    try:
        report["image_id"] = docker.capture(["image", "inspect", "pharmasupply-ai:local", "--format", "{{.Id}} "]).strip()
        attendre(docker)
        report["services"] = [{k: s.get(k) for k in ["ID", "Service", "State", "Health"]} for s in services(docker)]
        assert {s["Service"] for s in report["services"]} == {"api", "interface", "veille"}
        assert all(s["State"] == "running" for s in report["services"])
        report["persistance_avant"] = docker.exec_json("api", SNAPSHOT)
        assert report["persistance_avant"] == original["persistance_apres_recreation"]
        ecrire(path, report)
        script = INFERENCES.replace("DEMAND_JOB = None", "DEMAND_JOB = " + repr(demand_job))
        script = script.replace("SENTINEL_JOB = None", "SENTINEL_JOB = " + repr(sentinel_job))
        report["parcours"] = docker.exec_json("interface", script, timeout=900)
        api = next(s for s in report["services"] if s["Service"] == "api")
        created = docker.capture(["inspect", api["ID"], "--format", "{{.Created}} "]).strip()
        report["conteneur_api_cree_le"] = created
        assert all(datetime.fromisoformat(report["parcours"][key]) > datetime.fromisoformat(created)
                   for key in ["creation_previsions", "creation_reponse"])
        report["persistance_apres"] = docker.exec_json("api", SNAPSHOT)
        assert report["persistance_avant"] == report["persistance_apres"]
        report["reussi"] = True
    except Exception as error:
        report["erreur"] = str(error)
    report["date_fin_utc"] = datetime.now(timezone.utc).isoformat()
    ecrire(path, report)
    print({k: report[k] for k in ["reussi", "construction_reexecutee", "date_fin_utc"]}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demand-job", help="Relire une inférence réelle déjà calculée après recréation.")
    parser.add_argument("--sentinel-job", help="Relire une réponse réelle déjà calculée après recréation.")
    args = parser.parse_args()
    if bool(args.demand_job) != bool(args.sentinel_job):
        parser.error("Fournir ensemble les deux identifiants de tâches.")
    raise SystemExit(0 if verifier(args.demand_job, args.sentinel_job)["reussi"] else 1)
