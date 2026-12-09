"""Vue agrégée des services existants : aucune inférence ni règle de vigilance parallèle."""

import hashlib
import inspect
import json
from pathlib import Path

import pandas as pd

from pharmasupply.application.jobs import ecrire, lire, verrou_processus
from pharmasupply.application.liaison import actualite, synthese
from pharmasupply.application.services import bilan_veille
from pharmasupply.referentiels.atc3 import NOMS
from pharmasupply.referentiels.bdpm import contexte

PRIORITES = {"élevée": 0, "modérée": 1, "faible": 2, "indéterminée": 3}
ACTIFS = {"rupture_confirmee", "tension", "risque_rupture", "arret_commercialisation"}


def taches(manager):
    rows = []
    for path in manager.folder.glob("*/job.json"):
        try:
            rows.append(lire(path))
        except (OSError, ValueError):
            continue
    return sorted(rows, key=lambda x: x["creation"], reverse=True)


def valide(job, state, service):
    params = job.get("parametres", {})
    fingerprint = (
        state["empreinte_previsions"] if service == "demand" else state["empreinte_sources"]
    )
    return (
        job["service"] == service
        and params.get("date_reference") == state["date_reference"]
        and params.get("empreinte_sources") == fingerprint
    )


def disponibles(root, manager, state=None):
    state = state or actualite(root)
    jobs = taches(manager)
    forecasts, docs = {}, {}
    for job in jobs:
        if job["statut"] != "termine":
            continue
        params = job.get("parametres", {})
        if valide(job, state, "demand") and params.get("mode") == "actuel":
            for code in params.get("classes", []):
                forecasts.setdefault(code, job)
        elif valide(job, state, "sentinel") and params.get("atc3") in NOMS:
            docs.setdefault(params["atc3"], job)
    return state, jobs, forecasts, docs


def resultat_prevision(manager, job):
    if not job:
        return {}
    folder = manager.folder / job["id"] / "prevision"

    def records(name):
        return json.loads(
            pd.read_parquet(folder / name).to_json(orient="records", date_format="iso")
        )

    return {
        "previsions": records("previsions.parquet"),
        "historique": records("historique_affichage.parquet"),
    }


def resume(root, manager, code, state, forecast, doc, results=None):
    # La clé inclut les versions des règles de l'étape 1, sans en créer de nouvelles.
    key = [
        code,
        state["date_reference"],
        state["empreinte_sources"],
        state["empreinte_previsions"],
        forecast["id"] if forecast else None,
        doc["id"] if doc else None,
        hashlib.sha256(Path(inspect.getfile(synthese)).read_bytes()).hexdigest(),
    ]
    signature = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    path = Path(root) / "data/processed/pharmadecision/syntheses" / (signature + ".json")
    if path.exists():
        return lire(path)
    result = results if results is not None else resultat_prevision(manager, forecast)
    answer = lire(manager.folder / doc["id"] / "reponse.json") if doc else None
    summary = synthese(code, result, answer, contexte(root, code), state["date_reference"])
    summary.update(
        prevision_job=forecast["id"] if forecast else None,
        documentaire_job=doc["id"] if doc else None,
        empreinte=signature,
    )
    ecrire(path, summary)
    return summary


def tableau_bord(root, manager):
    state, jobs, forecasts, docs = disponibles(root, manager)
    results, rows = {}, []
    for code in NOMS:
        job = forecasts.get(code)
        if job and job["id"] not in results:
            results[job["id"]] = resultat_prevision(manager, job)
        summary = resume(
            root, manager, code, state, job, docs.get(code), results.get(job["id"]) if job else {}
        )
        active = [a for a in summary["alertes"] if a["statut"] in ACTIFS]
        counts = {
            status: len({a["url"] for a in active if a["statut"] == status}) for status in ACTIFS
        }
        row = {k: summary[k] for k in ["atc3", "nom_fr", "vigilance", "evolutions", "previsions"]}
        row.update(
            alertes_verifiees=len({(a["url"], a["statut"]) for a in active}),
            statuts=counts,
            previsions_disponibles=len(summary["previsions"]) == 3,
            derniere_donnee_medicam=summary["previsions"][0]["derniere_consommation_connue"]
            if summary["previsions"]
            else None,
            documentaire_disponible=docs.get(code) is not None,
        )
        rows.append(row)
    rows.sort(key=lambda x: (PRIORITES[x["vigilance"]], x["atc3"]))
    quality = contexte(root, "R06A")
    veille = bilan_veille(root)
    return {
        **state,
        "lignes": rows,
        "indicateurs": {
            "classes": len(rows),
            "elevee": sum(r["vigilance"] == "élevée" for r in rows),
            "moderee": sum(r["vigilance"] == "modérée" for r in rows),
            "indeterminee": sum(r["vigilance"] == "indéterminée" for r in rows),
            "avec_tension_rupture": sum(
                any(r["statuts"][s] for s in ["tension", "rupture_confirmee", "risque_rupture"])
                for r in rows
            ),
            "previsions_disponibles": sum(r["previsions_disponibles"] for r in rows),
        },
        "qualite": {
            "date_bdpm": quality.get("date_fichier"),
            "consulte_le": quality.get("consulte_le"),
            "associations_non_resolues": quality.get("associations_non_resolues"),
            "veille": veille,
        },
        "aucune_generation_gemma_declenchee": True,
    }


def completer_previsions(root, manager):
    # Un seul lot des classes manquantes ; les calculs actifs sont également réutilisés.
    with verrou_processus(manager.runtime / "decision_previsions.lock", timeout=10):
        state, jobs, forecasts, _ = disponibles(root, manager)
        pending = set()
        job_ids = []
        for job in jobs:
            if valide(job, state, "demand") and job["statut"] in {"en_attente", "en_cours"}:
                current = manager.read(job["id"])
                if current["statut"] in {"en_attente", "en_cours"}:
                    pending.update(job["parametres"].get("classes", []))
                    job_ids.append(job["id"])
        missing = [code for code in NOMS if code not in forecasts and code not in pending]
        if missing:
            job_ids.append(
                manager.submit(
                    "demand",
                    {
                        "mode": "actuel",
                        "date_reference": state["date_reference"],
                        "origine": state["origine"],
                        "classes": missing,
                        "horizons": [1, 3, 6],
                        "empreinte_sources": state["empreinte_previsions"],
                    },
                )
            )
        return {
            "ids": job_ids,
            "classes_demandees": missing,
            "classes_reutilisees": list(forecasts),
        }


def detail(root, manager, code):
    if code not in NOMS:
        raise ValueError("Classe inconnue.")
    state, jobs, forecasts, docs = disponibles(root, manager)
    result = resultat_prevision(manager, forecasts.get(code))
    summary = resume(root, manager, code, state, forecasts.get(code), docs.get(code), result)
    failures = [
        j
        for j in jobs
        if valide(j, state, "sentinel")
        and j.get("parametres", {}).get("atc3") == code
        and j["statut"] == "echec"
    ]
    return {
        **summary,
        "historique": [r for r in result.get("historique", []) if r["atc3"] == code],
        "etat_documentaire": "disponible"
        if docs.get(code)
        else "indisponible"
        if failures
        else "non_demande",
        "qualite_veille": bilan_veille(root),
    }
