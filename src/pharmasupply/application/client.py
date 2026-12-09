"""Client HTTP commun à Streamlit, la démonstration et la planification Docker."""

import ipaddress
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from pharmasupply.api.security import api_key


class ApiError(RuntimeError):
    pass


class ApiClient:
    """Client commun : authentification serveur et refus des redirections."""

    def __init__(
        self, root: Path | str, url: str | None = None, key: str | None = None, remote: bool = False
    ) -> None:
        self.root = Path(root)
        self.url = (url or os.environ.get("PHARMASUPPLY_API_URL", "http://127.0.0.1:8000")).rstrip(
            "/"
        )
        self._key = key
        self.remote = remote
        if remote:
            parsed = urlparse(self.url)
            host = parsed.hostname or ""
            try:
                local = not ipaddress.ip_address(host).is_global
            except ValueError:
                local = host in {"localhost", "api", "host.docker.internal"} or host.endswith(
                    (".local", ".invalid", ".example")
                )
            if (
                parsed.scheme != "https"
                or not host
                or local
                or parsed.username
                or parsed.query
                or parsed.fragment
            ):
                raise ApiError("Configurer une URL HTTPS publique pour l'API distante.")
            if not key or key.startswith("REMPLACER"):
                raise ApiError("Configurer la clé API distante dans les secrets Streamlit.")

    def request(self, method: str, route: str, **kwargs: Any) -> dict[str, Any]:
        """Appeler une route sans exposer la clé ni les réponses HTML du proxy."""
        try:
            key = self._key or api_key(self.root)
            response = requests.request(
                method,
                self.url + route,
                headers={"X-API-Key": key},
                timeout=(3, 60),
                allow_redirects=False,
                **kwargs,
            )
        except (OSError, requests.RequestException) as error:
            message = (
                "API distante inaccessible ; vérifier son hébergement HTTPS."
                if self.remote
                else "API locale inaccessible. Lancer l'application avec app/lancer.py."
            )
            raise ApiError(message) from error
        if 300 <= response.status_code < 400:
            raise ApiError("Redirection API refusée ; configurer directement l'URL HTTPS finale.")
        if not response.ok:
            # Les erreurs d'un proxy peuvent être HTML ; ne pas exposer sa page ou les secrets.
            raise ApiError(
                f"API HTTP {response.status_code} : requête refusée ou service indisponible."
            )
        try:
            return response.json()
        except requests.exceptions.JSONDecodeError as error:
            raise ApiError("L'API n'a pas retourné un résultat JSON.") from error

    def submit(self, kind, params):
        route = {"demand": "previsions", "sentinel": "questions", "veille": "veille"}[kind]
        return self.request("POST", "/v1/" + route, json=params)["id"]

    def read(self, job_id: str) -> dict[str, Any]:
        return self.request("GET", "/v1/jobs/" + job_id)

    def result(self, job_id: str) -> dict[str, Any]:
        return self.request("GET", "/v1/jobs/" + job_id + "/resultat")

    def wait(self, job_id: str, timeout: float = 1800) -> dict[str, Any]:
        start = time.monotonic()
        while True:
            job = self.read(job_id)
            if job["statut"] not in {"en_attente", "en_cours"}:
                return job
            if time.monotonic() - start > timeout:
                raise TimeoutError("La tâche continue ; consulter son état dans l'application.")
            time.sleep(1)

    def ensure_daily(self):
        return self.request("POST", "/v1/veille/quotidienne")["id"]

    def catalogue(self, classes=None, horizons=None):
        return self.request(
            "GET", "/v1/catalogue", params={"classes": classes, "horizons": horizons}
        )

    def publications(self):
        return self.request("GET", "/v1/publications")

    def veille(self):
        return self.request("GET", "/v1/veille")

    def actualite(self):
        return self.request("GET", "/v1/previsions/actualite")

    def previsions_actuelles(self, classes):
        return self.request("POST", "/v1/previsions/actuelles", json={"classes": list(classes)})[
            "id"
        ]

    def contexte_classe(self, code):
        return self.request("GET", "/v1/classes/" + code + "/contexte")

    def documentaire_classe(self, code):
        return self.request("POST", "/v1/classes/" + code + "/synthese-documentaire")["id"]

    def synthese_classe(self, code, prevision_job=None, documentaire_job=None):
        params = {
            k: v
            for k, v in {
                "prevision_job": prevision_job,
                "documentaire_job": documentaire_job,
            }.items()
            if v
        }
        return self.request("GET", "/v1/classes/" + code + "/synthese", params=params)

    def decision(self):
        return self.request("GET", "/v1/decision")

    def preparer_decision(self):
        return self.request("POST", "/v1/decision/preparer")

    def detail_decision(self, code):
        return self.request("GET", "/v1/decision/" + code)

    def referentiel_cip13(self):
        return self.request("GET", "/v1/referentiels/cip13")
