"""Deux synchronisations HTTP successives et contrôle des artefacts réellement publiés."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from pharmasupply.application.client import ApiClient
from pharmasupply.application.jobs import ecrire, lire


def snapshot(root):
    pointer = lire(root / "data/metadata/pharmasentinel_veille23_courant.json")
    index = root / pointer["index"]
    files = {"corpus": root / pointer["corpus"],
             **{name: index / name for name in ["passages.parquet", "embeddings.npy", "bm25_tokens.json"]}}
    digests = {}
    for name, path in files.items():
        with path.open("rb") as stream:
            digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    corpus = pd.read_parquet(files["corpus"])
    return {"empreintes": digests, "documents": len(corpus), "ids_uniques": bool(corpus.document_id.is_unique)}


def verifier(root=ROOT):
    client = ApiClient(root)
    results = []
    states = []
    for number in [1, 2]:
        job_id = client.submit("veille", {"declencheur": "demonstration"})
        job = client.wait(job_id)
        if job["statut"] not in {"termine", "partiel"}:
            raise RuntimeError(job.get("erreur", "Synchronisation échouée"))
        report = client.result(job_id)
        results.append({"passage": number, "job": job_id, "statut": job["statut"], "bilan": report})
        states.append(snapshot(Path(root)))
        print("Synchronisation", number, job_id, job["statut"], flush=True)
    no_new = results[1]["bilan"]["documents_ajoutes"] == 0 and results[1]["bilan"]["documents_mis_a_jour"] == 0
    report = {"passages": results, "etats": states, "sans_nouveaute_au_second_passage": no_new,
              "empreintes_inchangees": states[0]["empreintes"] == states[1]["empreintes"],
              "aucun_doublon_identifiant": all(s["ids_uniques"] for s in states)}
    ecrire(Path(root) / "reports/application24/veille_idempotence.json", report)
    if no_new and (not report["empreintes_inchangees"] or not report["aucun_doublon_identifiant"]):
        raise AssertionError("La synchronisation sans nouveauté a altéré le corpus ou ses index.")
    return report


if __name__ == "__main__":
    verifier()
