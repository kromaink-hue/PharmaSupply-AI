"""Recherche documentaire locale : passages citables, E5 CPU et BM25 persistants."""

import hashlib
import importlib.metadata
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

CHAMPS_SOURCE = ["document_id", "organisme_source", "titre", "url_officielle", "chemin_original",
    "sha256_original", "format", "date_publication", "preuve_publication", "date_modification",
    "date_collecte", "periode_reference", "version_observee_le", "qualite_date_publication"]


def empreinte(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ecrire_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def charger_corpus(root, config):
    root = Path(root).resolve()
    path = root / config["corpus_path"]
    manifest = json.loads((root / config["corpus_manifest"]).read_text(encoding="utf-8"))
    if empreinte(path) != manifest["fichiers"]["corpus_exploitable.parquet"]:
        raise ValueError("Le corpus 19 diffère du manifeste validé")
    corpus = pd.read_parquet(path)
    if (not corpus.document_id.is_unique or not corpus.statut_corpus.eq("exploitable").all()
            or corpus.doublon_exact.any()):
        raise ValueError("Le lot doit contenir les documents uniques exploitables du notebook 19")
    for row in corpus.itertuples():
        if empreinte(root / row.chemin_original) != row.sha256_original:
            raise ValueError("Document brut modifié : " + row.chemin_original)
    return corpus


def texte_indexe(row):
    period = row.get("periode_reference")
    period = "" if period is None or pd.isna(period) else str(period)
    return f"{row['titre']}\n{period}\n\n{row['texte']}"


def decouper_documents(corpus, tokenizer, taille=256, chevauchement=48):
    """Découpage par tokens, sans traverser une page PDF ; offsets dans le texte 19."""
    if not 0 <= chevauchement < taille or taille < 4 or not tokenizer.is_fast:
        raise ValueError("Tokenizer rapide et tailles de passages cohérentes requis")
    rows = []
    for document in corpus.to_dict(orient="records"):
        pages = json.loads(document["pages_json"]) if document["format"] == "pdf" else [{"page": None, "texte": document["texte"]}]
        for page in pages:
            text = page["texte"]
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                truncation=False, verbose=False)["offset_mapping"]
            start, size = 0, len(offsets)
            while start < size:
                end = min(start + taille, size)
                # Préférer une fin de paragraphe dans la seconde moitié du passage.
                if end < size:
                    lower, upper = offsets[min(start + taille // 2 - 1, end - 1)][1], offsets[end - 1][1]
                    breaks = list(re.finditer(r"\n\s*\n", text[lower:upper]))
                    if breaks:
                        boundary = lower + breaks[-1].start()
                        eligible = [i for i in range(start + 1, end) if offsets[i - 1][1] <= boundary]
                        if eligible:
                            end = eligible[-1]
                left, right = offsets[start][0], offsets[end - 1][1]
                snippet = text[left:right]
                identity = f"{document['document_id']}:{page['page']}:{left}:{right}:{snippet}"
                metadata = {k: None if pd.isna(document[k]) else document[k] for k in CHAMPS_SOURCE}
                rows.append(metadata | {"passage_id": "pass_" + hashlib.sha256(identity.encode()).hexdigest()[:24],
                    "page": page["page"], "char_start": left, "char_end": right,
                    "texte": snippet, "nombre_tokens": end - start})
                if end == size:
                    break
                start = max(start + 1, end - chevauchement)
    result = pd.DataFrame(rows)
    if result.empty or not result.passage_id.is_unique:
        raise ValueError("Passages vides ou identifiants dupliqués")
    result["page"] = pd.array(result.page, dtype="Int64")
    return result


def tokenizer_bm25(text):
    """Même normalisation aux documents et questions ; pas de racinisation des noms."""
    text = "".join(c for c in unicodedata.normalize("NFD", str(text).lower())
                   if not unicodedata.combining(c))
    text = re.sub(r"\b(?:l|d|j|qu|s|n|m|t|c)[’']", " ", text)
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)


class EncodeurCPU:
    def __init__(self, root, config):
        self.root, self.config = Path(root).resolve(), config
        self.tokenizer, self.model = None, None

    def charger_tokenizer(self):
        if self.tokenizer is None:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_FLAX", "0")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from transformers import AutoTokenizer
            path = self.root / self.config["model_path"]
            for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
                if empreinte(path / name) != self.config["model_sha256"][name]:
                    raise ValueError("Tokenizer différent de la version figée : " + name)
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)
        return self.tokenizer

    def charger_modele(self):
        if self.model is None:
            self.charger_tokenizer()
            import torch
            from transformers import AutoModel
            for name, sha in self.config["model_sha256"].items():
                if empreinte(self.root / self.config["model_path"] / name) != sha:
                    raise ValueError("Encodeur différent de la version figée : " + name)
            torch.set_num_threads(self.config["cpu_threads"])
            self.model = AutoModel.from_pretrained(self.root / self.config["model_path"], local_files_only=True,
                trust_remote_code=False, use_safetensors=True).to("cpu")
            self.model.eval()
            self.model.requires_grad_(False)
        return self.model

    def encoder(self, texts, role):
        if role not in {"query", "passage"} or not texts:
            raise ValueError("Liste non vide et rôle query/passage requis")
        import torch
        model = self.charger_modele()
        inputs = [self.config[role + "_prefix"] + t for t in texts]
        lengths = self.tokenizer(inputs, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        if max(map(len, lengths)) > self.config["max_length"]:
            raise ValueError("Entrée trop longue : aucune troncature silencieuse n'est autorisée")
        vectors = []
        with torch.inference_mode():
            for first in range(0, len(inputs), self.config["batch_size"]):
                batch = self.tokenizer(inputs[first:first + self.config["batch_size"]],
                                       padding=True, truncation=False, return_tensors="pt")
                states = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(states.dtype)
                pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(normalized.cpu().numpy())
        array = np.concatenate(vectors).astype(np.float32)
        if (not np.isfinite(array).all() or array.shape[1] != self.config["embedding_dimension"]
                or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5)):
            raise ValueError("Embeddings invalides")
        return array


class IndexRecherche:
    def __init__(self, root, dossier, encoder=None):
        self.root, self.dossier = Path(root).resolve(), Path(dossier).resolve()
        self.manifeste = json.loads((self.dossier / "manifest.json").read_text(encoding="utf-8"))
        for name, sha in self.manifeste["fichiers"].items():
            if empreinte(self.dossier / name) != sha:
                raise ValueError("Index altéré : " + name)
        self.config = self.manifeste["configuration"]
        self.passages = pd.read_parquet(self.dossier / "passages.parquet")
        self.vecteurs = np.load(self.dossier / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        tokens = json.loads((self.dossier / "bm25_tokens.json").read_text(encoding="utf-8"))
        if (self.vecteurs.shape != (len(self.passages), self.config["embedding_dimension"])
                or len(tokens) != len(self.passages) or not self.passages.passage_id.is_unique):
            raise ValueError("L'index et les passages ne sont pas alignés")
        self.bm25 = BM25Okapi(tokens, k1=self.config["bm25_k1"], b=self.config["bm25_b"])
        self.encodeur = encoder if encoder is not None else EncodeurCPU(self.root, self.config)

    def rechercher(self, question, methode="dense", k=5, vecteur_question=None):
        if not str(question).strip() or (k is not None and (type(k) is not int or k < 1)):
            raise ValueError("Question non vide et k entier positif requis")
        if methode == "dense":
            vector = self.encodeur.encoder([question], "query")[0] if vecteur_question is None else vecteur_question
            if np.asarray(vector).shape != (self.vecteurs.shape[1],) or not np.isfinite(vector).all():
                raise ValueError("Vecteur de question invalide")
            scores = self.vecteurs @ vector
        elif methode == "bm25":
            scores = self.bm25.get_scores(tokenizer_bm25(question))
        else:
            raise ValueError("Méthodes : dense ou bm25")
        order = np.argsort(-scores, kind="stable")
        if methode == "bm25":
            order = order[scores[order] > 0]
        if k is not None:
            order = order[:k]
        results = self.passages.iloc[order].copy()
        results["rang"] = np.arange(1, len(results) + 1)
        results["score"] = scores[order]
        results["methode"] = methode
        return results.reset_index(drop=True)


def construire_ou_charger_index(root, fichier_config="config/pharmasentinel/rag20_v1.json"):
    root = Path(root).resolve()
    config_path = root / fichier_config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    corpus = charger_corpus(root, config)
    contract = {"config_sha256": empreinte(config_path), "corpus_sha256": empreinte(root / config["corpus_path"]),
                "corpus_manifest_sha256": empreinte(root / config["corpus_manifest"]),
                "code_sha256": empreinte(Path(__file__))}
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    destination = root / "data/processed/pharmasentinel" / ("rag20_index_" + signature[:16])
    if destination.exists():
        index = IndexRecherche(root, destination)
        if index.manifeste["signature"] != signature:
            raise ValueError("Contrat de l'index incompatible")
        return index
    start = time.perf_counter()
    encoder = EncodeurCPU(root, config)
    passages = decouper_documents(corpus, encoder.charger_tokenizer(), config["chunk_tokens"], config["overlap_tokens"])
    texts = [texte_indexe(row) for row in passages.to_dict(orient="records")]
    # Les textes d'index strictement identiques partagent leur calcul, sans perdre les citations.
    unique = list(dict.fromkeys(texts))
    vectors = encoder.encoder(unique, "passage")
    mapping = dict(zip(unique, range(len(unique)), strict=True))
    matrix = vectors[[mapping[t] for t in texts]]
    tokens = [tokenizer_bm25(t) for t in texts]
    destination.mkdir(parents=True, exist_ok=False)
    passages.to_parquet(destination / "passages.parquet", index=False)
    np.save(destination / "embeddings.npy", matrix, allow_pickle=False)
    ecrire_json(destination / "bm25_tokens.json", tokens)
    manifest = {"schema_version": 1, "signature": signature, "contrat": contract,
        "configuration": config, "cree_le_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "documents": len(corpus), "passages": len(passages), "textes_encodes_uniques": len(unique),
        "dimension": matrix.shape[1], "device": "cpu", "entrainement_execute": False,
        "normalisation_l2": True, "recherche_dense": "cosinus exact par produit scalaire, sans index approximatif",
        "parametres_encodeur": sum(p.numel() for p in encoder.model.parameters()),
        "parametres_entrainables": sum(p.numel() for p in encoder.model.parameters() if p.requires_grad),
        "duree_construction_secondes": time.perf_counter() - start,
        "versions": {n: importlib.metadata.version(n) for n in ["torch", "transformers", "rank-bm25", "numpy", "pandas", "tokenizers", "huggingface-hub", "safetensors", "sentencepiece"]},
        "limites": ["Pas de génération Gemma", "Pas de filtrage historique : les dates inconnues restent absentes",
            "Les scores de similarité ne sont pas des probabilités de pertinence", "Artefacts d'extraction PDF hérités du corpus 19"],
        "fichiers": {p.name: empreinte(p) for p in destination.iterdir() if p.is_file()}}
    ecrire_json(destination / "manifest.json", manifest)
    return IndexRecherche(root, destination, encoder)
