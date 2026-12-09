"""Adaptateurs fins pour les moteurs de prévision et de recherche déjà validés."""

import gc
import json
import os
import time
from pathlib import Path

import pandas as pd

from pharmasupply.application.jobs import ecrire, lire, verrou_processus

SOURCE_LABELS = {"ansm": "ANSM", "sante_publique_france": "Santé publique France", "sentinelles": "Réseau Sentinelles"}


def demand_catalogue(root, classes=None, horizons=None):
    from pharmasupply.pharmademand.donnees_moteur import EngineConfig, ForecastData

    config = EngineConfig.load(root)
    data = ForecastData(config)
    return {"classes": config.values["atc3"], **data.limits(classes, horizons),
            "modele": "Chronos-2 Small + LoRA V1", "source": config.values["data_path"]}


def corpus_courant(root):
    root = Path(root)
    config = lire(root / "app/config.json")
    pointer = root / config["veille_pointer"]
    if pointer.exists():
        return lire(pointer)
    base = lire(root / "data/metadata/pharmasentinel_corpus19_export_courant.json")
    rag = lire(root / config["sentinel_config"])
    return {"corpus": str(Path(base["dossier"]) / "corpus_exploitable.parquet"),
            "index": rag["index_path"], "dossier": None}


def publications(root, corpus_path=None):
    corpus_path = corpus_path or corpus_courant(root)["corpus"]
    table = pd.read_parquet(Path(root) / corpus_path)
    columns = ["document_id", "organisme_source", "titre", "date_publication", "date_modification",
               "date_collecte", "periode_reference", "url_officielle", "chemin_original", "format"]
    return table[columns].sort_values("date_publication", ascending=False, na_position="last").reset_index(drop=True)


def bilan_veille(root):
    pointer = corpus_courant(root)
    if pointer.get("dossier"):
        return lire(Path(root) / pointer["dossier"] / "bilan.json")
    return None


def prevoir(root, params, destination):
    from pharmasupply.pharmademand.moteur import PharmaDemandEngine

    engine = PharmaDemandEngine(root)
    start = time.perf_counter()
    if params.get("mode") == "actuel":
        from pharmasupply.pharmademand.actualisation import prevoir_actuel
        effective_reference = params['date_reference']
        if os.environ.get('PHARMASUPPLY_MONTHLY_SNAPSHOT'):
            from pharmasupply.pharmademand.actualisation import date_paris
            from pharmasupply.pharmademand.alimentation18b import apply_snapshot
            current = date_paris()
            if params['date_reference'] == current.date().isoformat():
                effective_reference = current
            apply_snapshot(engine, params.get('source_snapshot',os.environ['PHARMASUPPLY_MONTHLY_SNAPSHOT']), effective_reference)
        result = prevoir_actuel(engine, effective_reference, params["classes"], params["horizons"])
        if hasattr(engine, 'monthly_sources'):
            from pharmasupply.pharmademand.alimentation18b import source_table
            result.provenance['alimentation_mensuelle'] = engine.monthly_sources
            result.provenance['fraicheur'] = source_table(engine, result.context)
    else:
        result = engine.forecast(params["origine"], params["classes"], params["horizons"])
    output = Path(destination) / "prevision"
    result.export(output)
    cutoff = pd.Timestamp(result.forecasts.derniere_consommation_connue.iloc[0])
    history = engine.data.frame.loc[
        engine.data.frame.atc3.isin(params["classes"]) & engine.data.frame.periode.le(cutoff)
        & engine.data.frame.periode.ge(cutoff - pd.DateOffset(months=35)),
        ["periode", "atc3", "nombre_boites"]]
    history.to_parquet(output / "historique_affichage.parquet", index=False)
    return {"dossier": output.relative_to(root).as_posix(), "lignes": len(result.forecasts),
            "modele": result.provenance["effectifs_statuts"], "secondes": time.perf_counter() - start,
            "repli": bool(result.forecasts.statut_inference.ne("chronos_ok").any())}


def repondre(root, params, destination):
    question = str(params.get("question", "")).strip()
    if not question or len(question) > 600:
        raise ValueError("La question doit contenir entre 1 et 600 caractères.")

    from pharmasupply.pharmasentinel.gemma_rag import serveur_local, sha256
    from pharmasupply.pharmasentinel.preuves_v2 import generer_v2, messages_v2, verifier_reponse
    from pharmasupply.pharmasentinel.recherche import IndexRecherche
    from pharmasupply.pharmasentinel.recherche_v2 import rechercher_v2

    root, destination = Path(root), Path(destination)
    app_config = lire(root / "app/config.json")
    config = lire(root / app_config["sentinel_config"])
    for name, variable in [("server_path", "PHARMASUPPLY_GEMMA_SERVER"),
                           ("runtime_manifest", "PHARMASUPPLY_GEMMA_RUNTIME")]:
        if os.environ.get(variable):
            config[name] = os.environ[variable]
    pointer = corpus_courant(root)
    config.update(root=str(root), index_path=pointer["index"], output_path=destination.relative_to(root).as_posix())
    start = time.perf_counter()
    index = IndexRecherche(root, root / pointer["index"])
    passages, diagnostic = rechercher_v2(index, question, config)
    if params.get("atc3"):
        from pharmasupply.referentiels.bdpm import contexte
        from pharmasupply.pharmasentinel.collecteurs_publications import normalize_url
        linked = {normalize_url(a["url"]) for a in contexte(root, params["atc3"])["alertes"]}
        passages = passages.loc[passages.url_officielle.map(normalize_url).isin(linked)].copy()
        diagnostic = dict(diagnostic, association_classe="Fiche ANSM reliée par CIS–ATC officiel",
                          classe= params["atc3"])
        if passages.empty:
            diagnostic["motifs_abstention"] = [*diagnostic["motifs_abstention"],
                "Aucun passage vérifié du corpus n'est rattaché à cette classe par le référentiel officiel."]
    records = json.loads(passages.drop(columns=["texte_parent"], errors="ignore").to_json(orient="records", force_ascii=False))
    for i, row in enumerate(records, 1):
        row["citation"] = f"S{i}"
    retrieval = time.perf_counter() - start
    index_sha = sha256(root / pointer["index"] / "manifest.json")
    del index
    gc.collect()  # L'encodeur est libéré avant le chargement de Gemma.
    effective = [] if diagnostic["motifs_abstention"] else list(records)
    generated = None
    reductions = 0
    if not diagnostic["motifs_abstention"] and effective:
        with serveur_local(config) as (session, url, _runtime):
            while True:
                messages = messages_v2(question, effective, diagnostic)
                try:
                    generated = generer_v2(session, url, messages, config)
                    break
                except ValueError as error:
                    if not str(error).startswith("Contexte trop long") or not effective:
                        raise
                    effective.pop()
                    reductions += 1
                    if not effective:
                        diagnostic = dict(diagnostic, motifs_abstention=["Les preuves complètes dépassent la capacité du modèle."])
                        break
    if generated:
        raw = generated["reponse"]
        checked = verifier_reponse(question, raw, effective, diagnostic, generated["finish_reason"])
    else:
        raw = '{"abstention":true,"preuves":[]}'
        checked = verifier_reponse(question, raw, [], diagnostic)
    answer = {"question": question, **checked, "reponse_brute": raw,
              "passages_effectifs": effective, "diagnostic": diagnostic, "index": pointer["index"],
              "index_sha256": index_sha, "generation_executee": generated is not None,
              "recherche_secondes": retrieval, "generation_secondes": generated["generation_secondes"] if generated else 0,
              "secondes": time.perf_counter() - start, "reductions_contexte": reductions,
              "modele": config["model_id"], "modele_sha256": config["model_sha256"], "fine_tuning": False}
    ecrire(destination / "reponse.json", answer)
    return {"fichier": (destination / "reponse.json").relative_to(root).as_posix(),
            "abstention": answer["abstention_finale"], "generation_executee": answer["generation_executee"],
            "citations": len(answer["preuves_acceptees"]), "secondes": answer["secondes"]}


def synchroniser_veille(root, params, destination):
    from pharmasupply.pharmasentinel.veille import synchroniser
    from pharmasupply.pharmasentinel.veille_index import actualiser_index

    root = Path(root)
    config = lire(root / "app/config.json")

    def construire(*args):
        with verrou_processus(root / config["runtime_path"] / "calcul.lock"):
            return actualiser_index(*args)

    # BDPM/ANSM et associations ATC : même déclenchement quotidien et à l'ouverture.
    # Un problème de référentiel conserve le dernier snapshot, sans inventer d'alerte.
    from pharmasupply.referentiels.bdpm import actualiser, contexte
    from pharmasupply.pharmademand.actualisation import date_paris
    bdpm = contexte(root, "R06A")
    try:
        if params.get("declencheur") == "manuel" or not bdpm.get("consulte_le") or date_paris(bdpm["consulte_le"]).date() != date_paris().date():
            result_bdpm = actualiser(root)
            bdpm = {"consulte_le": result_bdpm["consulte_le"], "date_fichier": result_bdpm["date_fichier"],
                    "associations_non_resolues": len(result_bdpm["cis_non_classes"])}
    except Exception as error:
        bdpm = {"erreur": type(error).__name__, "dernier_snapshot_conserve": True}
    from pharmasupply.application.collecte_liee import CollecteurLie
    collector = CollecteurLie(root, lire(root / config["veille_config"]), Path(destination))
    report = synchroniser(root, config["veille_config"], collecteur=collector, index_builder=construire)
    report["bdpm"] = bdpm
    ecrire(Path(destination) / "veille.json", report)
    partial = bool(report["erreurs_documents"] or report["erreurs_decouverte"] or report["extractions_a_verifier"] or bdpm.get("erreur"))
    return {"dossier": report["dossier"], "ajouts": report["documents_ajoutes"],
            "mises_a_jour": report["documents_mis_a_jour"], "partiel": partial,
            "declencheur": params.get("declencheur", "manuel")}
