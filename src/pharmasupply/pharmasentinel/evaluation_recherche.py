"""Évaluation sur des preuves documentaires annotées, sans génération de réponses."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmasentinel.recherche import ecrire_json, empreinte
from pharmasupply.pharmasentinel.recherche_hybride import rechercher_hybride


def charger_annotations(root, index, path="config/pharmasentinel/questions_rag20_v1.json"):
    path = Path(root) / path
    annotations = json.loads(path.read_text(encoding="utf-8"))
    if annotations["corpus_sha256"] != index.manifeste["contrat"]["corpus_sha256"]:
        raise ValueError("Les annotations ne correspondent pas au corpus indexé")
    questions = pd.DataFrame(annotations["questions"])
    if questions.empty or not questions.question_id.is_unique:
        raise ValueError("Questions vides ou identifiants dupliqués")
    qrels = []
    for row in questions.itertuples():
        for evidence in row.preuves:
            selected = index.passages.loc[index.passages.document_id.eq(evidence["document_id"])]
            selected = selected.loc[selected.page.isna()] if evidence["page"] is None else selected.loc[selected.page.eq(evidence["page"])]
            selected = selected.loc[selected.char_start.le(evidence["start"]) & selected.char_end.ge(evidence["end"])]
            if selected.empty:
                raise ValueError("Preuve hors des passages : " + row.question_id)
            for passage in selected.itertuples():
                relative_start = evidence["start"] - passage.char_start
                relative_end = evidence["end"] - passage.char_start
                if passage.texte[relative_start:relative_end] != evidence["quote"]:
                    raise ValueError("Extrait annoté différent du corpus : " + row.question_id)
                qrels.append({"question_id": row.question_id, "passage_id": passage.passage_id,
                              "document_id": passage.document_id, "pertinence": 1})
    return questions, pd.DataFrame(qrels).drop_duplicates(["question_id", "passage_id"]), annotations


def evaluer_recherche(index, questions, qrels, comparaison=None):
    comparaison = comparaison or {"methodes": ["bm25", "dense", "hybride"],
                                 "rrf_constante": 60, "repetitions_latence": 3}
    methods = comparaison["methodes"]
    repetitions = comparaison["repetitions_latence"]
    if repetitions < 1 or set(methods) != {"bm25", "dense", "hybride"}:
        raise ValueError("Les trois méthodes et au moins une répétition sont requises")

    def search(question, method):
        if method == "hybride":
            return rechercher_hybride(index, question, k=None, constante=comparaison["rrf_constante"])
        return index.rechercher(question, method, k=None)

    warm_start = time.perf_counter()
    for method in methods:
        search("Préparation de la recherche documentaire", method)
    warm_seconds = time.perf_counter() - warm_start
    scores, rankings = [], []
    for i, question in enumerate(questions.itertuples()):
        relevant = set(qrels.loc[qrels.question_id.eq(question.question_id), "passage_id"])
        if not relevant:
            raise ValueError("Question sans preuve annotée")
        timings = {method: [] for method in methods}
        saved = {}
        for repetition in range(repetitions):
            offset = (i + repetition) % len(methods)
            order = methods[offset:] + methods[:offset]
            for method in order:
                start = time.perf_counter()
                results = search(question.question, method)
                timings[method].append(1000 * (time.perf_counter() - start))
                if repetition == 0:
                    saved[method] = results
        for method in methods:
            results = saved[method]
            ids = results.passage_id.to_list()
            ranks = [rank for rank, pid in enumerate(ids, 1) if pid in relevant]
            scores.append({"question_id": question.question_id, "categorie": question.categorie,
                "methode": method, "Recall@5": len(relevant.intersection(ids[:5])) / len(relevant),
                "Hit@5": float(bool(relevant.intersection(ids[:5]))),
                "MRR": 1 / min(ranks) if ranks else 0., "premier_rang_pertinent": min(ranks) if ranks else None,
                "passages_pertinents_annotes": len(relevant),
                "latence_mediane_ms": float(np.median(timings[method])),
                "temps_repetitions_ms_json": json.dumps(timings[method])})
            top = results.head(5).copy()
            top["question_id"] = question.question_id
            top["pertinent_annote"] = top.passage_id.isin(relevant)
            rankings.append(top)
    details = pd.DataFrame(scores)
    metrics = details.groupby("methode")[["Recall@5", "MRR", "Hit@5"]].mean().reset_index()
    metrics["Questions"] = len(questions)
    for method in methods:
        durations = [duration for values in details.loc[details.methode.eq(method), "temps_repetitions_ms_json"]
                     for duration in json.loads(values)]
        metrics.loc[metrics.methode.eq(method), "Temps médian (ms)"] = float(np.median(durations))
        metrics.loc[metrics.methode.eq(method), "Temps P95 (ms)"] = float(np.quantile(durations, .95))
    metrics.attrs.update(prechauffage_secondes=warm_seconds, comparaison=comparaison)
    return metrics, details, pd.concat(rankings, ignore_index=True)


def exporter_evaluation(root, index, questions, qrels, annotations, metrics, details, rankings):
    root = Path(root).resolve()
    # Chaque mesure de latence produit son propre lot ; l'index reste réutilisé.
    signature = empreinte(root / "config/pharmasentinel/questions_rag20_v1.json")
    comparison = root / "config/pharmasentinel/comparaison20_v1.json"
    run_contract = {"annotations": signature, "comparaison": empreinte(comparison),
                    "code_evaluation": empreinte(Path(__file__)),
                    "code_hybride": empreinte(Path(__file__).with_name("recherche_hybride.py"))}
    import hashlib
    run_id = hashlib.sha256(json.dumps(run_contract, sort_keys=True).encode()).hexdigest()[:10]
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    destination = index.dossier.parent / ("rag20_evaluation_" + run_id + "_" + stamp)
    destination.mkdir(parents=True, exist_ok=False)
    for name, table in [("metriques", metrics), ("details_questions", details), ("resultats_top5", rankings), ("pertinences_annotees", qrels)]:
        table.to_parquet(destination / (name + ".parquet"), index=False)
    ecrire_json(destination / "questions_et_preuves.json", annotations)
    ecrire_json(destination / "comparaison.json", metrics.attrs["comparaison"])
    metrics.to_csv(destination / "metriques.csv", index=False)
    manifest = {"schema_version": 1, "index": index.dossier.relative_to(root).as_posix(),
        "index_manifest_sha256": empreinte(index.dossier / "manifest.json"), "annotations_sha256": signature,
        "evaluation_code_sha256": empreinte(Path(__file__)), "questions": len(questions),
        "contrat_evaluation": run_contract,
        "prechauffage_secondes": metrics.attrs["prechauffage_secondes"],
        "latence": "par requête, encodage inclus, modèle déjà chargé ; ordre alterné, trois répétitions",
        "cree_le_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "definitions": {"Recall@5": "fraction des passages annotés pertinents présents dans les 5 premiers, moyenne par question",
            "MRR": "moyenne de l'inverse du premier rang pertinent dans le classement complet",
            "Hit@5": "fraction des questions avec au moins un passage annoté pertinent dans les 5 premiers"},
        "limites": annotations["limites"], "hyperparametres_optimises": False,
        "fichiers": {p.name: empreinte(p) for p in destination.iterdir() if p.is_file()}}
    ecrire_json(destination / "manifest.json", manifest)
    ecrire_json(root / "data/metadata/pharmasentinel_rag20_export_courant.json", {
        "index": index.dossier.relative_to(root).as_posix(),
        "evaluation": destination.relative_to(root).as_posix()})
    return destination
