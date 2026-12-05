# Collecteur V2 existant, promu depuis collecte_pharmasentinel_150/collecter_150_documents.py.
# Les extractions de liens ANSM/SPF/Sentinelles sont conservées.
# -*- coding: utf-8 -*-
"""Découverte officielle reprise du collecteur V2, sans collecte ni export historiques.

Origine : collecte_pharmasentinel_150/collecter_150_documents.py.
Les sélecteurs et parcours ANSM/SPF/Sentinelles sont conservés. La veille injecte
son transport HTTP et conserve les dates absentes. Les anciennes collectes restent intactes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    raise SystemExit("Dépendances manquantes : python -m pip install requests beautifulsoup4")

BASE_ANSM = "https://ansm.sante.fr"
BASE_SPF = "https://www.santepubliquefrance.fr"
BASE_SENT = "https://www.sentiweb.fr"
ALLOWED = {
    "ansm.sante.fr", "www.ansm.sante.fr",
    "santepubliquefrance.fr", "www.santepubliquefrance.fr", "invs.santepubliquefrance.fr",
    "sentiweb.fr", "www.sentiweb.fr", "sentiweb2.sentiweb.fr",
}
SOURCES = ("ansm", "sante_publique_france", "sentinelles")
HTML_MAX = 3 * 1024 * 1024
PDF_MAX = 18 * 1024 * 1024
USER_AGENT = "PharmaSupplyAI-PublicationWatch/1.0 (educational research)"
WORDS_ANSM = re.compile(r"ruptur|tension|approvision|disponibilit|p[eé]nur|stock|m[eé]dicament|remise|contingent", re.IGNORECASE)
WORDS_SPF = re.compile(r"respirat|grippe|bronchiol|covid|oscour|sos m[eé]decins|gastro|diarrh|surveillance|ira|bulletin", re.IGNORECASE)
BAD_PAGES = ("page demandée non disponible", "aucune page ne correspond", "access denied", "error 404", "page not found", "forbidden")


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")




def clean_text(x: str, limit: int = 270) -> str:
    return " ".join(str(x or "").split())[:limit]




def is_allowed(url: str) -> bool:
    p = urlparse(url)
    return p.scheme == "https" and (p.hostname or "").lower() in ALLOWED and not p.username


def normalize_url(url: str) -> str:
    p = urlparse(url)
    if not is_allowed(url):
        return ""
    params = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
              if k.lower() not in ("utm_source", "utm_medium", "utm_campaign", "fbclid")]
    return urlunparse((p.scheme, p.netloc.lower(), p.path.rstrip("/") or "/", "", urlencode(params), ""))


def pdf_like(data: bytes) -> bool:
    return data[:5] == b"%PDF-" and len(data) > 1000


def html_like(data: bytes) -> bool:
    lead = data[:25000].lower()
    return len(data) > 250 and (b"<html" in lead or b"<!doctype html" in lead)


def parse_date(s: str) -> str:
    """N'invente pas la date ; n'utilise qu'une date explicitement affichée."""
    s = clean_text(s, 1200)
    m = re.search(r"(?:publi[eé]\s+le|publication\s*[:\-]?)\s*(\d{1,2})[/-](\d{1,2})[/-](20\d{2})", s, re.IGNORECASE)
    if not m:
        m = re.search(r"(?:publi[eé]\s+le|publication\s*[:\-]?)\s*(20\d{2})-(\d{2})-(\d{2})", s, re.IGNORECASE)
        if m:
            y, mm, dd = m.groups()
            return f"{y}-{mm}-{dd}"
        return ""
    d, mm, y = m.groups()
    try:
        return datetime(int(y), int(mm), int(d)).strftime("%Y-%m-%d")
    except ValueError:
        return ""


@dataclass(frozen=True)
class Candidat:
    organisme: str
    url: str
    type_fichier: str
    titre: str
    date_publication: str = ""
    decouvert_depuis: str = ""
    periode_reference: str = ""


class Collecte:
    """Parcours de d?couverte ; le transport et add sont fournis par la veille."""

    def fetch_html(self, url: str) -> tuple[BeautifulSoup, str] | None:
        try:
            data, final, _ = self.get(url, HTML_MAX)
            if not html_like(data):
                raise ValueError("La page ne retourne pas du HTML")
            soup = BeautifulSoup(data, "html.parser")
            title = soup.title.get_text(" ", strip=True).lower() if soup.title else ""
            if any(word in title for word in BAD_PAGES):
                raise ValueError("Page indisponible")
            return soup, final
        except (requests.RequestException, ValueError, OSError) as e:
            self.erreurs_decouverte.append({"url": url, "erreur": str(e)[:260]})
            return None


    def discover_ansm(self):
        print("[Découverte] ANSM — actualités de disponibilité et fiches de médicaments")
        for page in range(1, self.args.pages_ansm + 1):
            params = urlencode({"filter[categories][0]": "53", "page": page})
            url = f"{BASE_ANSM}/actualites/?{params}"
            result = self.fetch_html(url)
            if result is None:
                continue
            soup, final = result
            n0 = len(self.candidates["ansm"])
            for a in soup.select('a[href]'):
                href = urljoin(final, a["href"])
                path = urlparse(href).path
                if not re.match(r"^/actualites/[^/]+/?$", path):
                    continue
                label = clean_text(a.get_text(" ", strip=True), 500)
                if not WORDS_ANSM.search(label + " " + path):
                    continue
                date = parse_date(label)
                title = re.sub(r"^PUBLI[EÉ]\s+LE\s+\d{1,2}/\d{1,2}/20\d{2}\s*", "", label, flags=re.IGNORECASE)
                self.add("ansm", href, "html", title or path.rsplit("/", 1)[-1], date, final)
            if page > 3 and len(self.candidates["ansm"]) == n0:
                break
        # Option de veille : les fiches individuelles restent accessibles sans imposer leur collecte.
        if not getattr(self, "config", {}).get("include_medicine_sheets", True):
            return
        url = f"{BASE_ANSM}/disponibilites-des-produits-de-sante/medicaments"
        result = self.fetch_html(url)
        if result:
            soup, final = result
            for a in soup.select('a[href]'):
                href = urljoin(final, a["href"])
                path = urlparse(href).path
                if re.match(r"^/disponibilites-des-produits-de-sante/medicaments/[^/]+/?$", path):
                    self.add("ansm", href, "html", a.get_text(" ", strip=True), "", final)


    def _spf_context(self, a):
        curr = a
        for _ in range(6):
            if curr is None:
                break
            curr = curr.parent
            if curr is None:
                break
            txt = clean_text(curr.get_text(" ", strip=True), 1400)
            if re.search(r"Publi[eé]\s+le\s+\d", txt, re.IGNORECASE) and (curr.find("h3") or curr.find("h2")):
                h = curr.find("h3") or curr.find("h2")
                return clean_text(h.get_text(" ", strip=True), 270), parse_date(txt)
        return "", ""


    def discover_spf(self):
        print("[Découverte] Santé publique France — bulletins IRA, OSCOUR et SOS Médecins")
        queries = getattr(self, "config", {}).get("spf_queries") or [
            "Infections respiratoires aiguës",
            "OSCOUR",
            "SOS Médecins",
            "bronchiolite",
            "grippe",
        ]
        for term in queries:
            for page in range(self.args.pages_spf):
                params = urlencode({"document_types[0]": "1099", "regions[0]": "974", "search": term,
                                     "sort": "date", "page": page})
                url = f"{BASE_SPF}/recherche?{params}"
                result = self.fetch_html(url)
                if result is None:
                    if page >= 2:
                        break
                    continue
                soup, final = result
                before = len(self.candidates["sante_publique_france"])
                for a in soup.select("a[href]"):
                    link = urljoin(final, a.get("href", ""))
                    path = urlparse(link).path.lower()
                    if not is_allowed(link) or path in ("/recherche", "/recherche/"):
                        continue
                    label = clean_text(a.get_text(" ", strip=True))
                    title, date = self._spf_context(a)
                    # Privilégier un bulletin réellement identifiable plutôt qu'une page de navigation.
                    combined = f"{title} {label} {path}"
                    if not WORDS_SPF.search(combined):
                        continue
                    if ("/content/download/" in path or path.endswith(".pdf") or
                            "/sites/default/files/" in path) and ("pdf" in path or "télécharger" in label.lower()):
                        self.add("sante_publique_france", link, "pdf", title or Path(path).stem, date, final)
                    elif label.lower().startswith("en savoir plus") and title and "/recherche" not in path:
                        self.add("sante_publique_france", link, "html", title, date, final)
                if page > 3 and len(self.candidates["sante_publique_france"]) == before:
                    break
        # Pages thématiques comportant des PDF nationaux.
        for url in [f"{BASE_SPF}/grippe/donnees", f"{BASE_SPF}/bronchiolite/donnees"]:
            result = self.fetch_html(url)
            if not result:
                continue
            soup, final = result
            for a in soup.select("a[href]"):
                href = urljoin(final, a.get("href", ""))
                path = urlparse(href).path.lower()
                label = a.get_text(" ", strip=True)
                if (path.endswith(".pdf") or "/content/download/" in path) and is_allowed(href):
                    self.add("sante_publique_france", href, "pdf", label or Path(path).name, "", final)


    def discover_sentinelles(self):
        print("[Découverte] Réseau Sentinelles — bulletins hebdomadaires nationaux")
        urls = [
            f"{BASE_SENT}/france/fr/?page=bulletin",
            f"{BASE_SENT}/france/fr/?option=calendrier&page=bulletin",
        ]
        # Plusieurs versions des pages d'archives utilisent des paramètres différents.
        # On ne conserve que des URLs effectivement présentes dans les pages retournées.
        for year in ([datetime.now(UTC).year - 1]
                     if getattr(self, "config", {}).get("include_previous_year", True) else []):
            urls.extend([
                f"{BASE_SENT}/france/fr/?option=calendrier&page=bulletin&annee={year}",
                f"{BASE_SENT}/france/fr/?option=calendrier&page=bulletin&year={year}",
            ])
        for url in urls:
            result = self.fetch_html(url)
            if not result:
                continue
            soup, final = result
            year_match = re.search(r"20\d{2}", soup.get_text(" ", strip=True)[:700])
            default_year = year_match.group() if year_match else ""
            for a in soup.select("a[href]"):
                href = urljoin(final, a["href"])
                m = re.search(r"/document/(\d+)", urlparse(href).path)
                if m:
                    # L'URL canonique /document/ID, réellement vérifiée avant enregistrement.
                    href = f"{BASE_SENT}/document/{m.group(1)}"
                elif not urlparse(href).path.lower().endswith(".pdf"):
                    continue
                label = clean_text(a.get_text(" ", strip=True), 120)
                if "bulletin" not in label.lower() and not re.fullmatch(r"\d{1,2}", label):
                    continue
                period_match = re.search(r"(20\d{2})[-sS]?(\d{1,2})", label)
                period = (f"{period_match.group(1)}-S{int(period_match.group(2)):02d}" if period_match else
                          (f"{default_year}-S{int(label):02d}" if default_year and label.isdigit() else ""))
                self.add("sentinelles", href, "pdf", f"Bulletin hebdomadaire Sentinelles {period}".strip(),
                         "", final, period)

