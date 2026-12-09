"""FastAPI : contrats HTTP et services existants, modèles chargés par les workers."""

import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.security import APIKeyHeader

from pharmasupply.application.jobs import JobManager, lire
from pharmasupply.api.schemas import Prevision, PrevisionActuelle, Question, Tache, Veille
from pharmasupply.api.security import api_key
from pharmasupply.application.services import (
    bilan_veille,
    corpus_courant,
    demand_catalogue,
    publications,
)

ROOT = Path(os.environ.get("PHARMASUPPLY_ROOT", Path(__file__).resolve().parents[3]))
header = APIKeyHeader(name="X-API-Key", auto_error=False)


def records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Convertir un tableau en valeurs JSON compatibles avec les contrats HTTP."""
    return json.loads(table.to_json(orient="records", date_format="iso", force_ascii=False))


def create_app(root: Path | str = ROOT, manager=None) -> FastAPI:
    """Construire l'API ; les moteurs restent chargés dans les workers existants."""
    root = Path(root).resolve()

    @asynccontextmanager
    async def lifespan(app):
        app.state.manager = manager or JobManager(root)
        app.state.key = api_key(root, create=True)
        path = root / "data/processed/application24/runtime/api.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("pharmasupply.api." + str(id(app)))
        logger.setLevel(logging.INFO)
        handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        logger.addHandler(handler)
        app.state.logger = logger
        yield
        logger.removeHandler(handler)
        handler.close()

    app = FastAPI(
        title="PharmaSupply AI",
        version="1.0.0",
        lifespan=lifespan,
        description="PharmaDemand : Chronos LoRA. PharmaSentinel : RAG hybride et Gemma 4.",
    )

    def authorised(key: Annotated[str | None, Security(header)]):
        if not key or not secrets.compare_digest(key, app.state.key):
            raise HTTPException(401, "Clé API absente ou incorrecte.")

    @app.middleware("http")
    async def journal(request, call_next):
        start = time.perf_counter()
        if int(request.headers.get("content-length", "0")) > 16_384:
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Requête trop volumineuse."}, status_code=413)
        response = await call_next(request)
        # Aucun corps, en-tête d'authentification ou texte de question n'est journalisé.
        app.state.logger.info(
            "%s %s %d %.3fs",
            request.method,
            request.url.path,
            response.status_code,
            time.perf_counter() - start,
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @lru_cache(maxsize=128)
    def catalogue(classes=None, horizons=None):
        return demand_catalogue(root, classes, horizons)

    def job(job_id):
        try:
            return app.state.manager.read(job_id)
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "Tâche introuvable.") from None

    def submit(kind, params):
        try:
            return job(app.state.manager.submit(kind, params))
        except OverflowError:
            raise HTTPException(
                429, "File de calcul pleine ; réessayer après une tâche terminée."
            ) from None

    @app.get("/health")
    def health():
        return {"statut": "ok", "service": "PharmaSupply AI", "version": "1.0.0"}

    protected = [Depends(authorised)]

    @app.get("/v1/referentiels/cip13", dependencies=protected)
    def reference_cip13():
        from pharmasupply.referentiels.cip13 import correspondances
        import requests

        try:
            return correspondances(root)
        except (OSError, ValueError, requests.RequestException):
            raise HTTPException(503, "Référentiel officiel momentanément indisponible.") from None

    @app.get("/v1/catalogue", dependencies=protected)
    def get_catalogue(
        classes: Annotated[list[str] | None, Query()] = None,
        horizons: Annotated[list[int] | None, Query()] = None,
    ):
        base = catalogue()
        if classes is not None and (not classes or not set(classes) <= set(base["classes"])):
            raise HTTPException(422, "Classe ATC3 indisponible.")
        if horizons is not None and (not horizons or not set(horizons) <= {1, 3, 6}):
            raise HTTPException(422, "Horizons disponibles : 1, 3 et 6.")
        return catalogue(tuple(classes) if classes else None, tuple(horizons) if horizons else None)

    @app.get("/v1/publications", dependencies=protected)
    def get_publications():
        pointer = corpus_courant(root)
        return {
            "corpus": pointer["corpus"],
            "index": pointer["index"],
            "documents": records(publications(root, pointer["corpus"])),
        }

    @app.get("/v1/veille", dependencies=protected)
    def get_veille():
        path = root / "data/metadata/application24_planification.json"
        return {
            "bilan": bilan_veille(root),
            "planification": lire(path) if path.exists() else None,
            "heure": "07:30",
            "timezone": "Europe/Paris",
        }

    @app.post("/v1/previsions", status_code=202, response_model=Tache, dependencies=protected)
    def predict(body: Prevision):
        base = catalogue()
        if not set(body.classes) <= set(base["classes"]):
            raise HTTPException(422, "Classe ATC3 indisponible.")
        limits = catalogue(tuple(body.classes), tuple(body.horizons))
        if not limits["origine_min"] <= body.origine <= limits["origine_max"]:
            raise HTTPException(
                422,
                "Origine hors couverture : "
                + limits["origine_min"]
                + " à "
                + limits["origine_max"],
            )
        return submit("demand", body.model_dump())

    @app.get("/v1/previsions/actualite", dependencies=protected)
    def forecast_now_info():
        from pharmasupply.application.liaison import actualite

        return actualite(root)

    @app.get("/v1/alimentation", dependencies=protected)
    def alimentation_status():
        from pharmasupply.pharmademand.automatisation18b import active_folder, public_status

        if not active_folder():
            return {"automatic": False}
        return public_status(root, app.state.manager)

    @app.post(
        "/v1/previsions/actuelles", status_code=202, response_model=Tache, dependencies=protected
    )
    def forecast_now(body: PrevisionActuelle):
        from pharmasupply.pharmademand.automatisation18b import active_folder, ensure_forecasts

        if active_folder():
            from pharmasupply.referentiels.atc3 import NOMS

            if not set(body.classes) <= set(NOMS):
                raise HTTPException(422, "Classe ATC3 indisponible.")
            try:
                return ensure_forecasts(root, app.state.manager)
            except (OSError, ValueError) as error:
                raise HTTPException(
                    503, "Snapshot qualifié indisponible ; consulter l’état de l’alimentation."
                ) from error
        from pharmasupply.application.liaison import actualite

        try:
            state = actualite(root, body.classes)
        except ValueError:
            raise HTTPException(422, "Classe ATC3 indisponible.") from None
        from pharmasupply.smart_reorder.decision import taches, valide

        for existing in taches(app.state.manager):
            if (
                existing["statut"] == "termine"
                and valide(existing, state, "demand")
                and set(body.classes) <= set(existing["parametres"].get("classes", []))
            ):
                return existing
        return submit(
            "demand",
            {
                "mode": "actuel",
                "date_reference": state["date_reference"],
                "origine": state["origine"],
                "classes": body.classes,
                "horizons": [1, 3, 6],
                "empreinte_sources": state["empreinte_previsions"],
            },
        )

    @app.get("/v1/classes/{atc3}/contexte", dependencies=protected)
    def class_context(atc3: str):
        from pharmasupply.application.liaison import actualite
        from pharmasupply.referentiels.bdpm import contexte

        try:
            return {**actualite(root, [atc3]), **contexte(root, atc3)}
        except ValueError:
            raise HTTPException(422, "Classe ATC3 indisponible.") from None

    @app.post(
        "/v1/classes/{atc3}/synthese-documentaire",
        status_code=202,
        response_model=Tache,
        dependencies=protected,
    )
    def class_documents(atc3: str):
        from pharmasupply.application.liaison import actualite, question_classe

        try:
            state = actualite(root, [atc3])
            question = question_classe(atc3, root)
        except ValueError:
            raise HTTPException(422, "Classe ATC3 indisponible.") from None
        from pharmasupply.smart_reorder.decision import disponibles

        _, _, _, docs = disponibles(root, app.state.manager, state)
        if atc3 in docs:
            return docs[atc3]
        return submit(
            "sentinel",
            {
                "question": question,
                "atc3": atc3,
                "date_reference": state["date_reference"],
                "empreinte_sources": state["empreinte_sources"],
            },
        )

    @app.get("/v1/decision", dependencies=protected)
    def decision_dashboard():
        from pharmasupply.smart_reorder.decision import tableau_bord

        return tableau_bord(root, app.state.manager)

    @app.post("/v1/decision/preparer", dependencies=protected)
    def decision_prepare():
        from pharmasupply.smart_reorder.decision import completer_previsions

        return completer_previsions(root, app.state.manager)

    @app.get("/v1/decision/{atc3}", dependencies=protected)
    def decision_detail(atc3: str):
        from pharmasupply.smart_reorder.decision import detail

        try:
            return detail(root, app.state.manager, atc3)
        except ValueError:
            raise HTTPException(422, "Classe ATC3 indisponible.") from None

    @app.get("/v1/classes/{atc3}/synthese", dependencies=protected)
    def class_summary(
        atc3: str, prevision_job: str | None = None, documentaire_job: str | None = None
    ):
        from pharmasupply.application.liaison import actualite, synthese
        from pharmasupply.referentiels.bdpm import contexte

        try:
            state = actualite(root, [atc3])
        except ValueError:
            raise HTTPException(422, "Classe ATC3 indisponible.") from None
        forecasts, answer = {}, None
        if prevision_job:
            task = job(prevision_job)
            if (
                task["service"] == "demand"
                and task["statut"] == "termine"
                and task["parametres"].get("date_reference") == state["date_reference"]
                and task["parametres"].get("empreinte_sources") == state["empreinte_previsions"]
                and atc3 in task["parametres"]["classes"]
            ):
                output = app.state.manager.folder / prevision_job / "prevision"
                forecasts = {
                    "previsions": records(pd.read_parquet(output / "previsions.parquet")),
                    "historique": records(pd.read_parquet(output / "historique_affichage.parquet")),
                }
        if documentaire_job:
            task = job(documentaire_job)
            if (
                task["service"] == "sentinel"
                and task["statut"] == "termine"
                and task["parametres"].get("atc3") == atc3
                and task["parametres"].get("empreinte_sources") == state["empreinte_sources"]
            ):
                answer = lire(app.state.manager.folder / documentaire_job / "reponse.json")
        return synthese(atc3, forecasts, answer, contexte(root, atc3), state["date_reference"])

    @app.post("/v1/questions", status_code=202, response_model=Tache, dependencies=protected)
    def question(body: Question):
        return submit("sentinel", body.model_dump())

    @app.post("/v1/veille", status_code=202, response_model=Tache, dependencies=protected)
    def refresh(body: Veille):
        return submit("veille", body.model_dump())

    @app.post("/v1/veille/quotidienne", dependencies=protected)
    def daily():
        return {"id": app.state.manager.ensure_daily()}

    @app.get("/v1/jobs/{job_id}", response_model=Tache, dependencies=protected)
    def status(job_id: str):
        return job(job_id)

    @app.get("/v1/jobs/{job_id}/resultat", dependencies=protected)
    def result(job_id: str):
        task = job(job_id)
        if task["statut"] not in {"termine", "partiel"}:
            raise HTTPException(409, "Résultat indisponible : " + task["statut"])
        folder = app.state.manager.folder / job_id
        if task["service"] == "demand":
            output = folder / "prevision"
            return {
                "previsions": records(pd.read_parquet(output / "previsions.parquet")),
                "historique": records(pd.read_parquet(output / "historique_affichage.parquet")),
                "provenance": lire(output / "manifest.json"),
            }
        return lire(folder / ("reponse.json" if task["service"] == "sentinel" else "veille.json"))

    return app


app = create_app()
