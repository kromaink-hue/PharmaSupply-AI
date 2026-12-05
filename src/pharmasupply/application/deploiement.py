"""Commandes Docker traçables et contrôles limités au déploiement de l'application."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def trouver_docker():
    candidates = [shutil.which("docker"),
        str(Path.home() / "AppData/Local/Programs/DockerDesktop/resources/bin/docker.exe"),
        r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"]
    return next((p for p in candidates if p and Path(p).is_file()), None)


class DockerValidation:
    def __init__(self, root, projet="pharmasupply-validation25"):
        self.root = Path(root).resolve()
        self.docker = trouver_docker()
        self.projet = projet
        self.folder = self.root / "reports/deploiement25"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, HF_CACHE_DIR=str(Path.home() / ".cache/huggingface"),
                        PHARMASUPPLY_API_PORT="8005", PHARMASUPPLY_UI_PORT="8505")
        if self.docker:
            self.env["PATH"] = str(Path(self.docker).parent) + os.pathsep + self.env.get("PATH", "")

    def commande(self, arguments, nom, timeout=60):
        if not self.docker:
            return {"commande": ["docker", *arguments], "execute": False, "raison": "Client Docker absent."}
        log_path = self.folder / (nom + ".log")
        start = time.monotonic()
        with log_path.open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run([self.docker, *arguments], cwd=self.root, env=self.env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = None
        return {"commande": ["docker", *arguments], "execute": True, "code": code,
                "delai_depasse": code is None, "secondes": round(time.monotonic() - start, 2),
                "journal": log_path.relative_to(self.root).as_posix()}

    def compose(self, arguments, nom, timeout=60):
        return self.commande(["compose", "-p", self.projet, "-f", "compose.yaml", *arguments], nom, timeout)

    def capture(self, arguments, timeout=30):
        if not self.docker:
            raise FileNotFoundError("Docker absent.")
        result = subprocess.run([self.docker, *arguments], cwd=self.root, env=self.env, capture_output=True,
                                text=True, encoding="utf-8", timeout=timeout, check=True)
        return result.stdout

    def exec_json(self, service, script, timeout=60):
        args = ["compose", "-p", self.projet, "-f", "compose.yaml", "exec", "-T", service, "python", "-c", script]
        return json.loads(self.capture(args, timeout))

    def diagnostic(self):
        client = self.commande(["compose", "version"], "docker_compose_version", 15)
        moteur = self.commande(["info", "--format", "{{json .}}"], "docker_info", 15)
        report = {"client": client, "moteur": moteur, "disponible": moteur.get("code") == 0}
        if report["disponible"]:
            data = json.loads((self.root / moteur["journal"]).read_text(encoding="utf-8"))
            report["ressources"] = {k: data.get(k) for k in ["ServerVersion", "OSType", "Architecture", "NCPU", "MemTotal"]}
        else:
            report["blocage"] = "Moteur Docker indisponible ; aucune construction ni inférence Docker validée."
        return report
