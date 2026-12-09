"""Un processus par tâche : versions Chronos isolées, interface disponible pendant le calcul."""

import argparse
import time
import traceback
from pathlib import Path

from pharmasupply.application.jobs import JobManager, ecrire, lire, maintenant, verrou_processus


def executer(root, job_id):
    manager = JobManager(root)
    folder = manager._path(job_id)
    job = lire(folder / "job.json")
    start = time.perf_counter()
    try:
        from pharmasupply.application import services
        operation = {"demand": services.prevoir, "sentinel": services.repondre,
                     "veille": services.synchroniser_veille}[job["service"]]
        if job["service"] == "veille":
            job.update(statut="en_cours", debut=maintenant())
            ecrire(folder / "job.json", job)
            result = operation(manager.root, job["parametres"], folder)
        else:
            with verrou_processus(manager.runtime / "calcul.lock", manager.config["job_timeout_seconds"]):
                job.update(statut="en_cours", debut=maintenant())
                ecrire(folder / "job.json", job)
                result = operation(manager.root, job["parametres"], folder)
        job.update(statut="partiel" if result.get("partiel") or result.get("repli") else "termine", resultat=result)
    except Exception as error:  # noqa: BLE001 — frontière de tâche, erreur durable et visible dans l'interface.
        (folder / "erreur.log").write_text(traceback.format_exc(), encoding="utf-8")
        job.update(statut="echec", erreur=f"{type(error).__name__}: {error}")
    job.update(fin=maintenant(), secondes=time.perf_counter() - start)
    ecrire(folder / "job.json", job)
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    job = executer(args.root, args.job)
    return 1 if job["statut"] == "echec" else 0


if __name__ == "__main__":
    raise SystemExit(main())
