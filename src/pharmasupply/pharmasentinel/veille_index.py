"""Actualisation du RAG V2 : seuls les nouveaux passages passent dans E5."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmasentinel.documents_v2 import (
    dates_explicites,
    extraire_faits,
    parent_complet,
)
from pharmasupply.pharmasentinel.recherche import (
    EncodeurCPU,
    IndexRecherche,
    decouper_documents,
    ecrire_json,
    empreinte,
    texte_indexe,
    tokenizer_bm25,
)


def actualiser_index(root, precedent, corpus, destination, corpus_path):
    """Conserver la V2 et ses preuves ; retirer du nouvel index les versions remplacées."""
    root, destination = Path(root), Path(destination)
    base = IndexRecherche(root, root / precedent)
    config = base.config | {"corpus_path": str(Path(corpus_path).relative_to(root).as_posix())}
    corpus_manifest = Path(corpus_path).with_name("corpus_manifest.json")
    ecrire_json(corpus_manifest, {"fichiers": {"corpus_exploitable.parquet": empreinte(corpus_path)}})
    config["corpus_manifest"] = corpus_manifest.relative_to(root).as_posix()
    encoder = EncodeurCPU(root, config)
    active = set(corpus.document_id)
    keep = base.passages.document_id.isin(active).to_numpy()
    retained = base.passages.loc[keep].copy()
    old_ids = set(retained.document_id)
    new_docs = corpus.loc[~corpus.document_id.isin(old_ids)]
    additions = []
    if len(new_docs):
        regular = decouper_documents(new_docs, encoder.charger_tokenizer(),
                                    config["chunk_tokens"], config["overlap_tokens"])
        regular["type_passage"] = "veille23"
        facts, _ = extraire_faits(new_docs)
        additions = [regular] + ([facts] if len(facts) else [])
    if additions:
        new = pd.concat(additions, ignore_index=True)
        originals, doc_dates = {}, {}
        for row in new_docs.to_dict("records"):
            pages = json.loads(row["pages_json"])
            first = pages[0]["texte"] if pages else row["texte"][:5000]
            doc_dates[row["document_id"]] = json.dumps(sorted(
                set(dates_explicites(row["titre"])) & set(dates_explicites(first))))
            for page in pages or [{"page": None, "texte": row["texte"]}]:
                originals[(row["document_id"], page["page"])] = page["texte"]
        parents = []
        for row in new.to_dict("records"):
            page = None if pd.isna(row["page"]) else int(row["page"])
            text = originals[(row["document_id"], page)]
            start, end = int(row["char_start"]), int(row["char_end"])
            if text[start:end] != row["texte"]:
                raise ValueError("Offsets de citation incohérents")
            parents.append(parent_complet(text, start, end))
        new[["texte_parent", "parent_start", "parent_end"]] = pd.DataFrame(parents)
        new["dates_document_json"] = new.document_id.map(doc_dates)
        new["preuve_date_document"] = "intersection titre et première page/texte principal"
        texts = [texte_indexe(row) for row in new.to_dict("records")]
        unique = list(dict.fromkeys(texts))
        mapping = {text: i for i, text in enumerate(unique)}
        vectors = encoder.encoder(unique, "passage")[[mapping[text] for text in texts]]
        tokens_new = [tokenizer_bm25(text) for text in texts]
    else:
        new = pd.DataFrame(columns=retained.columns)
        unique = []
        vectors = np.empty((0, config["embedding_dimension"]), dtype=np.float32)
        tokens_new = []
    passages = pd.concat([retained, new], ignore_index=True)
    matrix = np.concatenate([np.asarray(base.vecteurs[keep]), vectors])
    tokens_old = json.loads((base.dossier / "bm25_tokens.json").read_text(encoding="utf-8"))
    tokens = [t for t, selected in zip(tokens_old, keep, strict=True) if selected] + tokens_new
    destination.mkdir(parents=True, exist_ok=False)
    passages.to_parquet(destination / "passages.parquet", index=False)
    np.save(destination / "embeddings.npy", matrix, allow_pickle=False)
    ecrire_json(destination / "bm25_tokens.json", tokens)
    stats = {"passages": len(passages), "embeddings_reutilises": len(retained),
             "passages_ajoutes": len(new), "textes_encodes": len(unique),
             "passages_versions_remplacees": int((~keep).sum())}
    ecrire_json(destination / "manifest.json", {
        "schema_version": 1, "configuration": config,
        "origine_index": str(precedent), "manifest_precedent_sha256": empreinte(base.dossier / "manifest.json"),
        "corpus_sha256": empreinte(corpus_path), "entrainement_execute": False,
        **stats, "fichiers": {p.name: empreinte(p) for p in destination.iterdir() if p.is_file()},
    })
    IndexRecherche(root, destination)  # Vérifier l'alignement avant la publication atomique.
    return stats
