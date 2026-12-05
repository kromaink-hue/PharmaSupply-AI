"""Veille officielle incrémentale, versions archivées et publication atomique du corpus/RAG."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pharmasupply.pharmasentinel.collecteurs_publications import (
    HTML_MAX,
    PDF_MAX,
    SOURCES,
    USER_AGENT,
    Candidat,
    Collecte,
    html_like,
    is_allowed,
    normalize_url,
    pdf_like,
)
from pharmasupply.pharmasentinel.corpus import Inventaire, extraire_corpus, nettoyer_texte
from pharmasupply.pharmasentinel.recherche import empreinte
from pharmasupply.pharmasentinel.veille_index import actualiser_index

DEFAULT_CONFIG = "config/pharmasentinel/veille23.json"


def maintenant():
    return datetime.now(UTC).isoformat()


def lire(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ecrire(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(sans_manquants(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sans_manquants(value):
    """Les dates absentes lues depuis Parquet deviennent null, jamais une date inventée."""
    if isinstance(value, dict):
        return {k: sans_manquants(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sans_manquants(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomique(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    ecrire(temp, data)
    os.replace(temp, path)


@contextmanager
def verrou(path):
    """Un seul écrivain ; un verrou après interruption se résout explicitement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Synchronisation déjà active ou verrou résiduel : " + str(path)) from error
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "debut": maintenant()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def signature_contenu(row):
    """Ignorer les changements de navigation HTML ; conserver texte, titre et dates réelles."""
    data = [nettoyer_texte("" if pd.isna(row.get(k)) else str(row.get(k))) for k in
            ["titre", "texte", "date_publication", "date_modification", "periode_reference"]]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


class CollecteurVeille(Collecte):
    """Adaptateur des découvertes V2 existantes : contrôle HTTP et instantanés par exécution."""

    def __init__(self, root, config, dossier):
        self.project, self.config, self.dossier = Path(root), config, Path(dossier)
        self.args = SimpleNamespace(pages_ansm=config["pages_ansm"], pages_spf=config["pages_spf"],
                                    pause=config["pause_seconds"])
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "fr-FR,fr;q=0.8"})
        retry = Retry(total=config["retries"], backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                      allowed_methods=["GET"], respect_retry_after_header=False)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.candidates = {source: [] for source in SOURCES}
        self.erreurs_decouverte, self.http, self.robots = [], [], {}
        self.last_request = 0.0
        self.seen = set()
        self.doublons_liens = 0

    def _request(self, url, max_size, headers=None):
        if not is_allowed(url):
            raise ValueError("URL non officielle : " + url)
        for _ in range(6):
            time.sleep(max(0, self.config["pause_seconds"] - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            with self.session.get(url, headers=headers or {}, timeout=(10, self.config["timeout_seconds"]),
                                  allow_redirects=False, stream=True) as response:
                if response.is_redirect:
                    target = urljoin(url, response.headers["Location"])
                    if not is_allowed(target):
                        raise ValueError("Redirection hors des sources officielles")
                    url = target
                    continue
                response.raise_for_status()
                blocks, size = [], 0
                for block in response.iter_content(128 * 1024):
                    size += len(block)
                    if size > max_size:
                        raise ValueError("Réponse trop volumineuse")
                    blocks.append(block)
                item = {"url": url, "statut_http": response.status_code,
                        "date_collecte": maintenant(), "etag": response.headers.get("ETag"),
                        "last_modified_http": response.headers.get("Last-Modified"),
                        "content_type": response.headers.get("Content-Type", "")}
                self.http.append(item)
                return b"".join(blocks), item
        raise ValueError("Trop de redirections")

    def _respect_robots(self, url):
        host = urlparse(url).netloc
        if host not in self.robots:
            robots_url = f"https://{host}/robots.txt"
            try:
                data, _ = self._request(robots_url, HTML_MAX)
                parser = RobotFileParser(robots_url)
                parser.parse(data.decode("utf-8", errors="replace").splitlines())
                self.robots[host] = parser
            except requests.HTTPError as error:
                if error.response.status_code == 404:
                    self.robots[host] = None
                else:
                    self.robots[host] = False
            except (requests.RequestException, ValueError):
                self.robots[host] = False
        state = self.robots[host]
        return state is None or (state is not False and state.can_fetch(USER_AGENT, url))

    def telecharger(self, url, max_size, headers=None):
        if not is_allowed(url) or not self._respect_robots(url):
            raise ValueError("Domaine interdit ou robots.txt non vérifiable")
        return self._request(url, max_size, headers)

    def get(self, url, max_size):
        data, meta = self.telecharger(url, max_size)
        folder = self.dossier / "decouverte"
        folder.mkdir(exist_ok=True)
        sha = hashlib.sha256(data).hexdigest()
        path = folder / (sha + ".html")
        if not path.exists():
            path.write_bytes(data)
        self.http[-1]["instantane"] = path.relative_to(self.project).as_posix()
        return data, meta["url"], meta["content_type"]

    def add(self, source, url, kind, title, date="", from_url="", period=""):
        url = normalize_url(url)
        if not url or source not in SOURCES or kind not in {"html", "pdf"}:
            return
        if url in self.seen:
            self.doublons_liens += 1
            return
        self.seen.add(url)
        self.candidates[source].append(Candidat(source, url, kind, title, date, from_url, period))

    def decouvrir(self):
        for method in [self.discover_ansm, self.discover_spf, self.discover_sentinelles]:
            try:
                before = sum(len(values) for values in self.candidates.values())
                method()
                if sum(len(values) for values in self.candidates.values()) == before:
                    self.erreurs_decouverte.append({"url": method.__name__,
                        "erreur": "Aucun lien documentaire détecté : vérifier la disponibilité ou la structure de la source."})
            except Exception as error:  # noqa: BLE001 — une source ne bloque pas les deux autres.
                self.erreurs_decouverte.append({"url": method.__name__, "erreur": str(error)})
        return [c for source in SOURCES for c in self.candidates[source]]


def initialiser(root, config):
    base = lire(root / config["base_corpus_pointer"])
    all_docs = pd.read_parquet(root / base["dossier"] / "inventaire_documents.parquet")
    all_docs = all_docs.drop_duplicates("document_id").copy()
    documents = {r["document_id"]: r for r in all_docs.to_dict("records")}
    urls = {}
    for row in documents.values():
        for url in [row.get("url_officielle"), *json.loads(row.get("urls_alias_json") or "[]")]:
            url = normalize_url(str(url or ""))
            if url:
                urls[url] = {"document_id": row["document_id"], "sha256": row["sha256_original"],
                             "contenu_sha256": signature_contenu(row), "premiere_observation": row["date_collecte"]}
    return {"urls": urls}, all_docs, config["base_index_path"], str(
        Path(base["dossier"]) / "corpus_exploitable.parquet")


def extraire_document(root, path, candidate, meta, sha):
    record = {"document_id": "doc_" + sha, "organisme_source": candidate.organisme,
              "titre_collecte": candidate.titre, "url_officielle": meta["url"],
              "urls_alias_json": json.dumps([candidate.url, meta["url"]]),
              "chemin_original": path.relative_to(root).as_posix(), "format": candidate.type_fichier,
              "sha256_original": sha, "taille_octets": path.stat().st_size,
              "date_collecte": meta["date_collecte"], "date_publication_declaree": candidate.date_publication or None,
              "periode_declaree": candidate.periode_reference or None,
              "inventaires_json": json.dumps([asdict(candidate)], ensure_ascii=False),
              "flags_inventaire_json": "[]", "doublon_exact": False,
              "chemin_canonique": path.relative_to(root).as_posix()}
    row = extraire_corpus(root, Inventaire(pd.DataFrame([record]), pd.DataFrame(), pd.DataFrame(), {})).iloc[0].to_dict()
    row["decouvert_depuis"] = candidate.decouvert_depuis
    row["last_modified_http"] = meta.get("last_modified_http")
    row["etag"] = meta.get("etag")
    # HTTP Last-Modified n'est jamais transformé en date de publication.
    return row


def synchroniser(root, fichier_config=DEFAULT_CONFIG, *, collecteur=None, index_builder=actualiser_index):
    root = Path(root).resolve()
    config = lire(root / fichier_config)
    pointer_path = root / config["pointer_path"]
    with verrou(pointer_path.with_suffix(".lock")):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        dossier = root / config["output_path"] / stamp
        dossier.mkdir(parents=True, exist_ok=False)
        ecrire(dossier / "configuration.json", config)
        if pointer_path.exists():
            previous = lire(pointer_path)
            state = lire(root / previous["registre"])
            all_docs = pd.read_parquet(root / previous["inventaire"])
            previous_index, corpus_path = previous["index"], previous["corpus"]
        else:
            state, all_docs, previous_index, corpus_path = initialiser(root, config)
        records = {r["document_id"]: r for r in all_docs.to_dict("records")}
        content_ids = {signature_contenu(r): r["document_id"] for r in records.values()
                       if r.get("statut_corpus") == "exploitable"}
        raw_ids = {r["sha256_original"]: r["document_id"] for r in records.values()}
        raw_ids.update({v["sha256"]: v["document_id"] for v in state["urls"].values()})
        collector = collecteur or CollecteurVeille(root, config, dossier)
        candidates = collector.decouvrir()
        ecrire(dossier / "candidats.json", [asdict(c) for c in candidates])
        journal, updates, additions = [], 0, 0

        def enregistrer(event):
            journal.append(event)
            with (dossier / "journal_progressif.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(sans_manquants(event), ensure_ascii=False, allow_nan=False) + "\n")

        before_ids = {v["document_id"] for v in state["urls"].values()
                      if records[v["document_id"]]["statut_corpus"] == "exploitable"}
        for c in candidates:
            old = state["urls"].get(c.url)
            event = asdict(c) | {"verifie_le": maintenant()}
            try:
                headers = {}
                if old:
                    if old.get("etag"):
                        headers["If-None-Match"] = old["etag"]
                    if old.get("last_modified_http"):
                        headers["If-Modified-Since"] = old["last_modified_http"]
                body, meta = collector.telecharger(c.url, PDF_MAX if c.type_fichier == "pdf" else HTML_MAX, headers)
                if meta["statut_http"] == 304:
                    if not old:
                        raise ValueError("Réponse 304 sans version locale")
                    old["derniere_verification"] = meta["date_collecte"]
                    event.update(statut="inchange_http", document_id=old["document_id"])
                    enregistrer(event)
                    continue
                if not (pdf_like(body) if c.type_fichier == "pdf" else html_like(body)):
                    raise ValueError("Format reçu incompatible avec le document annoncé")
                sha = hashlib.sha256(body).hexdigest()
                if sha in raw_ids:
                    doc_id = raw_ids[sha]
                    content = signature_contenu(records[doc_id])
                    status = "inchange_sha256" if old and old["document_id"] == doc_id else "doublon_exact"
                else:
                    folder = root / config["raw_path"] / c.organisme
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / (sha + "." + c.type_fichier)
                    if not path.exists():
                        path.write_bytes(body)
                    row = extraire_document(root, path, c, meta, sha)
                    content = signature_contenu(row)
                    if row["statut_corpus"] != "exploitable":
                        # Une erreur n'écrase jamais une version exploitable déjà connue.
                        ecrire(dossier / "extractions_a_verifier" / (sha + ".json"), row)
                        event.update(statut="extraction_a_verifier", qualite=row["qualite_json"],
                                     erreur=row["erreur"], chemin_original=row["chemin_original"],
                                     date_collecte=meta["date_collecte"], date_publication=row["date_publication"])
                        enregistrer(event)
                        continue
                    if content in content_ids:
                        doc_id = content_ids[content]
                        status = "inchange_contenu" if old and old["document_id"] == doc_id else "doublon_contenu"
                    else:
                        doc_id = row["document_id"]
                        records[doc_id] = row
                        content_ids[content] = doc_id
                        status = "mis_a_jour" if old else "ajoute"
                        updates += int(bool(old))
                        additions += int(not old)
                    raw_ids[sha] = doc_id
                if old and old["document_id"] != doc_id and status != "mis_a_jour":
                    status = "mis_a_jour"
                    updates += 1
                new_state = {"document_id": doc_id, "sha256": sha, "contenu_sha256": content,
                             "premiere_observation": old["premiere_observation"] if old else meta["date_collecte"],
                             "derniere_verification": meta["date_collecte"], "etag": meta.get("etag"),
                             "last_modified_http": meta.get("last_modified_http")}
                state["urls"][c.url] = new_state
                final = normalize_url(meta["url"])
                if final:
                    state["urls"][final] = new_state.copy()
                event.update(statut=status, document_id=doc_id, sha256=sha, url_finale=meta["url"],
                             date_collecte=meta["date_collecte"], date_publication=records[doc_id]["date_publication"])
            except Exception as error:  # noqa: BLE001 — frontière documentaire, retentée au prochain passage.
                event.update(statut="erreur", erreur=f"{type(error).__name__}: {error}")
            enregistrer(event)
        active_ids = {v["document_id"] for v in state["urls"].values()
                      if records[v["document_id"]]["statut_corpus"] == "exploitable"}
        inventory = pd.DataFrame(records.values())
        corpus = inventory.loc[inventory.document_id.isin(active_ids)].copy()
        inventory.to_parquet(dossier / "inventaire_documents.parquet", index=False)
        ecrire(dossier / "registre.json", state)
        ecrire(dossier / "journal.json", journal)
        ecrire(dossier / "erreurs_decouverte.json", collector.erreurs_decouverte)
        ecrire(dossier / "http.json", collector.http)
        changed = active_ids != before_ids
        if changed:
            corpus.to_parquet(dossier / "corpus_exploitable.parquet", index=False)
            corpus_path = (dossier / "corpus_exploitable.parquet").relative_to(root).as_posix()
            index_stats = index_builder(root, previous_index, corpus, dossier / "index", root / corpus_path)
            index_path = (dossier / "index").relative_to(root).as_posix()
        else:
            index_path = previous_index
            index_stats = {"passages_ajoutes": 0, "textes_encodes": 0, "index_reutilise": True}
        counts = pd.Series([r["statut"] for r in journal], dtype=str).value_counts().to_dict()
        report = {"execution": stamp, "date_fin_utc": maintenant(), "publications_trouvees": len(candidates),
                  "documents_ajoutes": additions, "documents_mis_a_jour": updates,
                  "documents_actifs_avant": len(before_ids), "documents_actifs_apres": len(corpus),
                  "doublons_evites": sum(counts.get(k, 0) for k in
                      ["inchange_http", "inchange_sha256", "inchange_contenu", "doublon_exact", "doublon_contenu"]),
                  "doublons_liens_decouverte": collector.doublons_liens,
                  "erreurs_documents": counts.get("erreur", 0),
                  "extractions_a_verifier": counts.get("extraction_a_verifier", 0),
                  "erreurs_decouverte": len(collector.erreurs_decouverte), "statuts": counts,
                  "index": index_stats, "par_source": {}, "dossier": dossier.relative_to(root).as_posix()}
        for source in SOURCES:
            events = [r for r in journal if r["organisme"] == source]
            report["par_source"][source] = {"trouves": len(events),
                "ajoutes": sum(r["statut"] == "ajoute" for r in events),
                "mis_a_jour": sum(r["statut"] == "mis_a_jour" for r in events),
                "inchanges_ou_doublons": sum(r["statut"].startswith(("inchange", "doublon")) for r in events),
                "erreurs_ou_a_verifier": sum(r["statut"] in {"erreur", "extraction_a_verifier"} for r in events)}
        ecrire(dossier / "bilan.json", report)
        ecrire(dossier / "manifest.json", {"configuration_sha256": empreinte(root / fichier_config),
            "implementations_sha256": {name: empreinte(Path(__file__).with_name(name)) for name in
                ["veille.py", "veille_index.py", "collecteurs_publications.py", "corpus.py", "recherche.py", "documents_v2.py"]},
            "index": index_path, "corpus": corpus_path, "entrainement_execute": False,
            "fichiers": {p.relative_to(dossier).as_posix(): empreinte(p)
                         for p in dossier.rglob("*") if p.is_file()}})
        pointer = {"dossier": dossier.relative_to(root).as_posix(), "index": index_path, "corpus": corpus_path,
                   "inventaire": (dossier / "inventaire_documents.parquet").relative_to(root).as_posix(),
                   "registre": (dossier / "registre.json").relative_to(root).as_posix()}
        atomique(pointer_path, pointer)  # Seul point de publication : corpus, registre et index cohérents.
        return report


def main():
    parser = argparse.ArgumentParser(description="Synchroniser les publications officielles PharmaSentinel")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    report = synchroniser(args.root, args.config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if report["erreurs_documents"] or report["erreurs_decouverte"] or report["extractions_a_verifier"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
