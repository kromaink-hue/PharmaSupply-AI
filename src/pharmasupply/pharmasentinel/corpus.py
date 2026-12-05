"""Corpus documentaire local : extraction, qualité et provenance, sans accès réseau."""

import hashlib
import importlib.metadata
import io
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
from bs4 import BeautifulSoup
from pypdf import PdfReader

DOMAINES = {"ansm": {"ansm.sante.fr"},
            "sante_publique_france": {"santepubliquefrance.fr", "www.santepubliquefrance.fr"},
            "sentinelles": {"sentiweb.fr", "www.sentiweb.fr"}}
MOIS = {m: i for i, m in enumerate(
    ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
     "septembre", "octobre", "novembre", "decembre"], 1)}


def empreinte(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def nettoyer_texte(text):
    """Nettoyer les espaces et les accents séparés par l'extracteur, sans réécrire."""
    text = text.translate(str.maketrans({"\xa0": " ", "\u202f": " ", "\u200b": "",
        "\ufeff": "", "\xad": "", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}))
    for accent, combining in [("´", "\u0301"), ("`", "\u0300"), ("¨", "\u0308")]:
        text = re.sub(re.escape(accent) + r"([aeiouAEIOU])",
                      lambda m, combining=combining: unicodedata.normalize("NFC", m[1] + combining), text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cc" or c in "\n\t")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Les répétitions adjacentes très courtes sont souvent des titres techniques.
    result = []
    for line in lines:
        if not result or line != result[-1] or len(line) > 120:
            result.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(result)).strip()


def _sans_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                   if not unicodedata.combining(c))


def lire_date(text):
    """Lire une date explicite du contenu ; aucun recours au chemin ou à l'URL."""
    value = _sans_accents(str(text)).strip()
    pattern = (r"\b(?:(?P<iso>\d{4}-\d{2}-\d{2})(?!\d)|"
               r"(?P<num>\d{1,2}[/.]\d{1,2}[/.]\d{4})\b|"
               r"(?P<fr>\d{1,2}(?:er)?\s+(?:" + "|".join(MOIS) + r")\s+\d{4})\b)")
    match = re.search(pattern, value)
    if not match:
        return None
    if match["iso"]:
        y, m, d = map(int, match["iso"].split("-"))
    elif match["num"]:
        d, m, y = map(int, re.split(r"[/.]", match["num"]))
    else:
        day, month, year = match["fr"].split()
        d, m, y = int(day.removesuffix("er")), MOIS[month], int(year)
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def _dates_explicites(text):
    dates = {}
    for key, pattern in [("publication", r"(?:publi[eé]e?\s+le|date\s+de\s+publication)\s*:?\s*([^\n]{1,75})"),
                         ("modification", r"mis(?:e)?\s+[àa]\s+jour\s*(?:le)?\s*:?\s*([^\n]{1,75})")]:
        match = re.search(pattern, text, re.IGNORECASE)
        if match and re.match(r"\d", match[1]) and (value := lire_date(match[1].split(" - ")[0])):
            dates[key] = {"date": value, "preuve": match[0].strip()}
    return dates


def _periode(text):
    patterns = [r"semaine\s+\d{1,2}\s+de\s+l[’']ann[eé]e\s+\d{4}[^\n]{0,90}",
                r"(?:en\s+)?semaine\s+\d{1,2}\s*\(du\s+[^)]+\d{4}\)",
                r"\b\d{4}s\d{2}\b", r"saison\s*:?\s*\d{4}\s*[-–/]\s*\d{2,4}"]
    for pattern in patterns:
        match = re.search(pattern, text[:6500], re.IGNORECASE)
        if match:
            return match[0].strip()
    return None


def _html_texte(node):
    clone = BeautifulSoup(str(node), "html.parser")
    for tag in clone.select("script,style,noscript,nav,header,footer,form,button,svg,aside,.breadcrumb,.share,.article-relation,.article__last-news,.node-full__content__bottom__push"):
        tag.decompose()
    # Les éléments en ligne restent dans leur phrase, les blocs restent séparés.
    for tag in clone.select("p,div,h1,h2,h3,h4,li,tr,section,br"):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return nettoyer_texte(clone.get_text(" ", strip=False))


def extraire_html(path):
    soup = BeautifulSoup(Path(path).read_bytes(), "html.parser")
    h1 = soup.find("h1")
    title = (h1 or soup.title)
    title = title.get_text(" ", strip=True) if title else None
    if re.search(r"page (?:introuvable|not found)|404 not found|403 forbidden|access denied|just a moment|service unavailable", title or "", re.IGNORECASE):
        raise ValueError("Page d'erreur ou de protection, pas un document")
    flags, roots, dates = [], [], {}
    if soup.select_one(".news-card-excerpt h1"):
        header = h1.find_parent(class_="news-card-excerpt")
        date_node = header.select_one(".nce-date")
        if date_node:
            dates = _dates_explicites(date_node.get_text(" ", strip=True))
        candidates = soup.select(".wysiwyg-content")
        roots = [n for n in candidates if not n.find_parent(class_="wysiwyg-content")]
        selector = ".wysiwyg-content"
    elif soup.select_one(".node-full__content"):
        roots, selector = soup.select(".node-full__content"), ".node-full__content"
        header = soup.select_one(".node-full__header__content")
        if header:
            dates = _dates_explicites(header.get_text(" ", strip=True))
    elif soup.select_one("#wrapper .thematic-header h1.page-header-title") and soup.select_one("#wrapper .panel"):
        # Les fiches ANSM de disponibilité n'utilisent ni <main> ni <article>.
        # Ce conteneur identifié exclut la navigation et conserve situation/mesures/produits.
        roots, selector = [soup.select_one("#wrapper")], "#wrapper : fiche ANSM de disponibilité"
        dates = _dates_explicites(roots[0].get_text("\n", strip=True)[:900])
    else:
        selector = "article ou main"
        node = soup.find("article") or soup.find("main") or soup.find(attrs={"role": "main"})
        if node:
            roots = [node]
            dates = _dates_explicites(node.get_text("\n", strip=True)[:900])
        else:
            roots = [soup.body or soup]
            flags.append("contenu_principal_non_identifie")
    if not roots:
        roots = [h1.parent if h1 else soup.body or soup]
        flags.append("contenu_principal_non_identifie")
    text = nettoyer_texte("\n\n".join(filter(None, [title] + [_html_texte(n) for n in roots])))
    if ((title or "").startswith("Bulletins hebdomadaires du réseau Sentinelles")
            or _sans_accents(title or "").startswith("disponibilites des produits de sante")):
        flags.append("page_index_documentaire")
    links = sorted({a.get("href") for node in roots for a in node.find_all("a", href=True)
                    if ".pdf" in a.get("href", "").lower()})
    return {"texte": text, "titre_extrait": title, "dates": dates, "pages": [],
            "nb_pages": None, "pages_sans_texte": [], "selecteur_html": selector,
            "flags": flags, "liens_pdf": links, "avertissements": []}


def extraire_pdf(path):
    data = Path(path).read_bytes()
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise ValueError("Le contenu n'est pas un PDF")
    logger = logging.getLogger("pypdf")
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    previous = logger.handlers[:], logger.propagate, logger.level
    logger.handlers, logger.propagate, logger.level = [handler], False, logging.WARNING
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF chiffré non accessible")
        pages, empty, flags = [], [], []
        if b"%%EOF" not in data[-2048:]:
            flags.append("fin_pdf_absente")
        for i, page in enumerate(reader.pages, 1):
            try:
                text = nettoyer_texte(page.extract_text() or "")
            except Exception as error:  # noqa: BLE001 — erreur de page conservée dans les métadonnées.
                text = ""
                flags.append(f"page_{i}_erreur_{type(error).__name__}")
            if len(re.findall(r"\w", text)) < 20:
                empty.append(i)
            pages.append({"page": i, "texte": text})
        text = "\n\n".join(p["texte"] for p in pages if p["texte"])
        if empty:
            flags.append("pages_sans_texte_ocr_ou_verification_a_prevoir")
        if output.getvalue():
            flags.append("avertissement_parseur_pdf")
        dates = _dates_explicites(pages[0]["texte"][:2000]) if pages else {}
        # Le cartouche de citation du document prime sur les dates de sa bibliographie.
        for page in pages:
            citation = re.search(r"pour nous citer\s*:", page["texte"], re.IGNORECASE)
            if citation:
                own_dates = _dates_explicites(page["texte"][citation.end():citation.end() + 1200])
                if "publication" in own_dates:
                    own_dates["publication"]["preuve"] = f"Page {page['page']}, cartouche de citation : " + own_dates["publication"]["preuve"]
                    dates["publication"] = own_dates["publication"]
        return {"texte": text, "titre_extrait": None, "dates": dates,
                "pages": pages, "nb_pages": len(pages), "pages_sans_texte": empty,
                "selecteur_html": None, "flags": flags, "liens_pdf": [],
                "avertissements": output.getvalue().splitlines()}
    finally:
        logger.handlers, logger.propagate, logger.level = previous


@dataclass
class Inventaire:
    documents: pd.DataFrame
    collecte: pd.DataFrame
    candidats: pd.DataFrame
    empreintes_sources: dict


def inventorier_corpus(root):
    root = Path(root).resolve()
    raw, metadata = root / "data/raw/pharmasentinel", root / "data/metadata"
    journals, hashes = [], {}
    for path in sorted(metadata.glob("pharmasentinel_collecte_v*.csv")):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        table["inventaire_source"] = path.relative_to(root).as_posix()
        journals.append(table)
    collecte = pd.concat(journals, ignore_index=True).fillna("") if journals else pd.DataFrame()
    inventory_paths = (sorted(metadata.glob("pharmasentinel_collecte_v*.json"))
                       + sorted(metadata.glob("pharmasentinel_collecte_v*.csv"))
                       + sorted(metadata.glob("pharmasentinel_candidats_v*.csv")))
    for path in inventory_paths:
        hashes[path.relative_to(root).as_posix()] = empreinte(path)
    candidate_path = metadata / "pharmasentinel_candidats_v2.csv"
    candidats = pd.read_csv(candidate_path, dtype=str, keep_default_na=False) if candidate_path.exists() else pd.DataFrame()
    records = []
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        sha = empreinte(path)
        matches = collecte.loc[collecte.chemin_local.str.replace("\\", "/", regex=False).eq(relative)].copy() if len(collecte) else pd.DataFrame()
        aliases = collecte.loc[collecte.sha256.eq(sha)] if len(collecte) else pd.DataFrame()
        urls = []
        for column in ["url_officielle", "url", "url_finale"]:
            if column in aliases:
                urls += [u for u in aliases[column] if u]
        org = path.relative_to(raw).parts[0]
        urls = list(dict.fromkeys(urls))
        official = [u for u in urls if urlparse(u).scheme in {"https", "http"}
                    and urlparse(u).hostname in DOMAINES.get(org, set())]
        coherent = matches.loc[matches.sha256.eq(sha)] if len(matches) else pd.DataFrame()
        row = coherent.iloc[0].to_dict() if len(coherent) else {}
        collected = pd.to_datetime(coherent.date_collecte_utc, utc=True, errors="coerce").dropna() if len(coherent) else pd.Series(dtype="datetime64[ns, UTC]")
        flags = []
        if not len(matches):
            flags.append("fichier_absent_des_inventaires")
        elif not len(coherent):
            flags.append("empreinte_collecte_divergente")
        if not official:
            flags.append("url_officielle_non_verifiee")
        records.append({"document_id": "doc_" + sha, "organisme_source": org,
            "titre_collecte": row.get("titre") or None, "url_officielle": official[0] if official else None,
            "urls_alias_json": _json(urls), "chemin_original": relative, "format": path.suffix.lower().lstrip("."),
            "sha256_original": sha, "taille_octets": path.stat().st_size,
            "date_collecte": collected.min().isoformat() if len(collected) else None,
            "date_publication_declaree": row.get("date_publication") or None,
            "periode_declaree": row.get("periode_reference") or None,
            "inventaires_json": _json(matches.to_dict(orient="records")), "flags_inventaire_json": _json(flags)})
        hashes[relative] = sha
    documents = pd.DataFrame(records)
    if documents.empty:
        raise FileNotFoundError("Aucun document dans data/raw/pharmasentinel/")
    documents["doublon_exact"] = documents.document_id.duplicated()
    canonical = documents.drop_duplicates("document_id").set_index("document_id").chemin_original
    documents["chemin_canonique"] = documents.document_id.map(canonical)
    if len(collecte):
        def fichier_present(local):
            path = (root / local.replace("\\", "/")).resolve()
            return bool(local) and path.is_relative_to(raw) and path.is_file()
        collecte["fichier_present"] = collecte.chemin_local.map(fichier_present)
        collecte["document_id_associe"] = collecte.sha256.map(
            documents.drop_duplicates("sha256_original").set_index("sha256_original").document_id)
    return Inventaire(documents, collecte, candidats, hashes)


def extraire_corpus(root, inventaire):
    root, rows = Path(root).resolve(), []
    for record in inventaire.documents.to_dict(orient="records"):
        path = root / record["chemin_original"]
        flags = json.loads(record["flags_inventaire_json"])
        error, data = None, {}
        if empreinte(path) != record["sha256_original"]:
            raise RuntimeError("Une source a changé pendant la lecture : " + str(path))
        try:
            if record["format"] == "pdf":
                data = extraire_pdf(path)
            elif record["format"] in {"html", "htm"}:
                data = extraire_html(path)
            else:
                raise ValueError("Format non pris en charge")
            flags += data["flags"]
        except Exception as exc:  # noqa: BLE001 — frontière documentaire, échec conservé et explicite.
            error = f"{type(exc).__name__}: {exc}"
        text = data.get("texte", "")
        words = len(re.findall(r"\b\w+\b", text))
        if text.count("\ufffd") / max(len(text), 1) > .005:
            flags.append("caracteres_de_remplacement")
        if error or not text:
            state = "non_extractible"
        elif len(text) < 250 or words < 40:
            flags.append("texte_trop_court")
            state = "a_verifier"
        else:
            state = "a_verifier" if flags else "exploitable"
        dates = data.get("dates", {})
        publication = dates.get("publication", {})
        modification = dates.get("modification", {})
        if publication and record["date_publication_declaree"] and publication["date"] != record["date_publication_declaree"]:
            flags.append("publication_declaree_differe_du_document")
        first_page = data.get("pages", [{}])[0].get("texte", "") if data.get("pages") else text
        period = _periode(first_page)
        rows.append(record | {"titre": data.get("titre_extrait") or record["titre_collecte"],
            "date_publication": publication.get("date"), "preuve_publication": publication.get("preuve"),
            "date_modification": modification.get("date"), "preuve_modification": modification.get("preuve"),
            "qualite_date_publication": "verifiee_dans_document" if publication else "inconnue",
            "periode_reference": period,
            "preuve_periode": ("premiere_page_pdf" if data.get("pages") else "texte_html_principal") if period else None,
            "texte": text, "nombre_caracteres": len(text), "nombre_mots": words,
            "nb_pages": data.get("nb_pages"), "pages_sans_texte_json": _json(data.get("pages_sans_texte", [])),
            "pages_json": _json(data.get("pages", [])), "selecteur_html": data.get("selecteur_html"),
            "liens_pdf_json": _json([urljoin(record["url_officielle"] or "", link) for link in data.get("liens_pdf", [])]),
            "avertissements_json": _json(data.get("avertissements", [])),
            "statut_extraction": "echec" if error or not text else "texte_extrait",
            "statut_corpus": state, "qualite_json": _json(list(dict.fromkeys(flags))), "erreur": error,
            "version_observee_le": record["date_collecte"]})
    return pd.DataFrame(rows)


def exporter_corpus(root, inventaire, documents):
    root = Path(root).resolve()
    for relative, expected in inventaire.empreintes_sources.items():
        if empreinte(root / relative) != expected:
            raise RuntimeError("Une source a changé avant l'export : " + relative)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / "data/processed/pharmasentinel" / ("corpus19_" + stamp)
    destination.mkdir(parents=True, exist_ok=False)
    groups = {"corpus_exploitable": documents.loc[documents.statut_corpus.eq("exploitable") & ~documents.doublon_exact],
              "documents_a_verifier": documents.loc[documents.statut_corpus.eq("a_verifier")],
              "documents_non_extractibles": documents.loc[documents.statut_corpus.eq("non_extractible")]}
    documents.to_parquet(destination / "inventaire_documents.parquet", index=False)
    for name, table in groups.items():
        table.to_parquet(destination / (name + ".parquet"), index=False)
        table.to_json(destination / (name + ".jsonl"), orient="records", lines=True, force_ascii=False)
    inventaire.collecte.to_parquet(destination / "journal_collecte.parquet", index=False)
    schema = {"document_id": "Identifiant stable du contenu : doc_ suivi du SHA-256 original",
        "organisme_source": "Organisme diffuseur ; il n'est pas nécessairement l'auteur du document",
        "titre": "Titre visible HTML ou titre déclaré dans le journal de collecte",
        "url_officielle": "URL du journal dont l'empreinte correspond au document et le domaine à l'organisme",
        "chemin_original": "Fichier brut conservé intact, chemin relatif au projet",
        "date_publication": "Date civile explicitement libellée dans le contenu ; précision au jour, sinon absente",
        "preuve_publication": "Mention textuelle qui justifie la date de publication",
        "date_modification": "Date explicite de mise à jour de la page, distincte de la publication initiale",
        "date_publication_declaree": "Date fournie à la collecte, sans promotion automatique en date vérifiée",
        "date_collecte": "Première lecture du journal correspondant au SHA-256, horodatage UTC",
        "version_observee_le": "Date de collecte de cette version ; aucune reconstitution de son contenu passé",
        "periode_reference": "Semaine ou saison identifiée textuellement, sans l'assimiler à la publication",
        "sha256_original": "Empreinte du fichier brut, utilisée aussi pour les doublons exacts",
        "texte": "Texte du document complet extrait, sans OCR ni réécriture par modèle",
        "pages_json": "Texte et numéro de chaque page PDF pour la citation future, sans découpage sémantique",
        "statut_corpus": "exploitable techniquement, a_verifier, ou non_extractible",
        "qualite_json": "Anomalies d'extraction et avertissements de métadonnées ; les dates inconnues restent nulles",
        "doublon_exact": "Copie supplémentaire d'un fichier présent, dédoublonnée seulement dans le corpus exploitable"}
    (destination / "schema_corpus.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"schema_version": 1, "cree_le_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "dossier": destination.relative_to(root).as_posix(), "documents_presents": len(documents),
        "statuts": {str(k): int(v) for k, v in documents.statut_corpus.value_counts().items()},
        "corpus_exploitable_unique": len(groups["corpus_exploitable"]),
        "doublons_exacts_fichiers": int(documents.doublon_exact.sum()),
        "collecte_statuts": {str(k): int(v) for k, v in inventaire.collecte.statut.value_counts().items()},
        "candidats_reperes": len(inventaire.candidats),
        "publications_verifiees": int(documents.date_publication.notna().sum()),
        "debut_publications_verifiees": documents.date_publication.dropna().min() if documents.date_publication.notna().any() else None,
        "fin_publications_verifiees": documents.date_publication.dropna().max() if documents.date_publication.notna().any() else None,
        "empreintes_sources": inventaire.empreintes_sources,
        "code_sha256": empreinte(Path(__file__)),
        "versions": {n: importlib.metadata.version(n) for n in ["pypdf", "beautifulsoup4", "pandas", "pyarrow"]},
        "regles": {"seuil_caracteres": 250, "seuil_mots": 40, "ocr_execute": False,
            "telechargement_execute": False, "embeddings_crees": False, "entrainement_execute": False,
            "date_publication": "mention explicite dans le document uniquement ; sinon absente",
            "date_collecte": "journal dont le SHA-256 correspond au fichier, jamais le mtime",
            "version_historique": "la publication initiale ne prouve pas le contenu disponible à cette date",
            "doublons": "SHA-256 exact uniquement ; les sources originales restent intactes"},
        "fichiers": {p.name: empreinte(p) for p in destination.iterdir() if p.is_file()}}
    manifest_path = root / "data/metadata" / ("pharmasentinel_corpus19_" + stamp + ".json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (destination / "manifest.json").write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    pointer = {"dossier": destination.relative_to(root).as_posix(),
               "manifeste": manifest_path.relative_to(root).as_posix()}
    (root / "data/metadata/pharmasentinel_corpus19_export_courant.json").write_text(
        json.dumps(pointer, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination, manifest_path
