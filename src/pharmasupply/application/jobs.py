"""Tâches locales persistées, processus isolés et limitation des calculs simultanés."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import psutil


def lire(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def ecrire(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def maintenant():
    return datetime.now(ZoneInfo("UTC")).isoformat()


@contextmanager
def verrou_processus(path, timeout=1800):
    """Verrou OS libéré même si le processus s'arrête ; fichier conservé sur disque."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        start = time.monotonic()
        while True:
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() - start > timeout:
                    raise TimeoutError("Un autre calcul occupe encore le moteur local.") from None
                time.sleep(.2)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class JobManager:
    """Les reruns Streamlit ne relancent pas une tâche déjà en cours."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.config = lire(self.root / "app/config.json")
        self.folder = self.root / self.config["jobs_path"]
        self.runtime = self.root / self.config["runtime_path"]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.runtime.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id):
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise ValueError("Identifiant de tâche invalide.")
        return self.folder / job_id

    def read(self, job_id):
        folder = self._path(job_id)
        job = lire(folder / "job.json")
        dispatch = folder / "processus.json"
        if job["statut"] in {"en_attente", "en_cours"} and dispatch.exists():
            process = lire(dispatch)
            try:
                alive = abs(psutil.Process(process["pid"]).create_time() - process["creation_processus"]) < 1
            except psutil.Error:
                alive = False
            if not alive:
                # Relire : le worker peut avoir terminé entre les deux observations.
                job = lire(folder / "job.json")
                if job["statut"] in {"en_attente", "en_cours"}:
                    job.update(statut="echec", erreur="Le processus de calcul s'est arrêté avant de publier un résultat.", fin=maintenant())
                    ecrire(folder / "job.json", job)
        return job

    def submit(self, kind, params=None):
        if kind not in {"demand", "sentinel", "veille"}:
            raise ValueError("Service inconnu.")
        params = params or {}
        signature = hashlib.sha256(json.dumps([kind, params], sort_keys=True).encode()).hexdigest()
        with verrou_processus(self.runtime / "soumissions.lock", timeout=10):
            active = 0
            for path in self.folder.glob("*/job.json"):
                job = self.read(path.parent.name)
                active += job["statut"] in {"en_attente", "en_cours"}
                if (job["statut"] in {"en_attente", "en_cours"} and job["service"] == kind
                        and (kind == "veille" or job["signature"] == signature)):
                    return job["id"]
            if active >= 8:
                raise OverflowError("Huit tâches sont déjà en cours ou en attente.")
            job_id = uuid.uuid4().hex
            folder = self._path(job_id)
            folder.mkdir()
            job = {"id": job_id, "service": kind, "parametres": params, "signature": signature,
                   "statut": "en_attente", "creation": maintenant()}
            ecrire(folder / "job.json", job)
            setting = "python_demand" if kind == "demand" else "python_sentinel"
            variable = "PHARMASUPPLY_DEMAND_PYTHON" if kind == "demand" else "PHARMASUPPLY_SENTINEL_PYTHON"
            python = self.root / os.environ.get(variable, self.config[setting])
            if not python.is_file():
                job.update(statut="echec", erreur="Environnement Python du service absent : " + str(python), fin=maintenant())
                ecrire(folder / "job.json", job)
                return job_id
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            env = dict(os.environ, PYTHONPATH=str(self.root / "src"), PYTHONUTF8="1",
                       USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
            with (folder / "execution.log").open("w", encoding="utf-8") as log:
                try:
                    process = subprocess.Popen([str(python), "-m", "pharmasupply.application.worker",
                        "--root", str(self.root), "--job", job_id], cwd=self.root, env=env,
                        stdout=log, stderr=log, creationflags=flags)
                    ecrire(folder / "processus.json", {"pid": process.pid,
                           "creation_processus": psutil.Process(process.pid).create_time()})
                except (OSError, psutil.Error) as error:
                    job.update(statut="echec", erreur=str(error), fin=maintenant())
                    ecrire(folder / "job.json", job)
            return job_id

    def wait(self, job_id, timeout=None):
        start = time.monotonic()
        while True:
            job = self.read(job_id)
            if job["statut"] not in {"en_attente", "en_cours"}:
                return job
            if time.monotonic() - start > (timeout or self.config["job_timeout_seconds"]):
                raise TimeoutError("La tâche continue en arrière-plan ; consulter son état dans l'application.")
            time.sleep(.5)

    def ensure_daily(self, now=None):
        now = now or datetime.now(ZoneInfo(self.config["timezone"]))
        now = now.astimezone(ZoneInfo(self.config["timezone"]))
        if now.strftime("%H:%M") < self.config["heure_veille"]:
            return None
        path = self.runtime / "veille_quotidienne.json"
        with verrou_processus(self.runtime / "quotidienne.lock", timeout=10):
            if path.exists() and lire(path)["date"] == now.date().isoformat():
                return None
            job_id = self.submit("veille", {"declencheur": "quotidien", "date": now.date().isoformat()})
            ecrire(path, {"date": now.date().isoformat(), "job_id": job_id})
            return job_id
