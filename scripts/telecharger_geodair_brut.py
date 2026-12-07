#!/usr/bin/env python3
"""Télécharger les fichiers Geod'air bruts avec preuve de provenance.

Sans argument : un CSV public, le plus récent dans l'index officiel disponible.
API authentifiée : https://www.geodair.fr/api-ext/swagger.yaml
Aucune agrégation, interpolation ou modification des fichiers reçus.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
from html.parser import HTMLParser
from itertools import chain
import json
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile
import time
from urllib.parse import unquote, urljoin, urlparse

import requests

CATALOGUE = (
    "https://www.data.gouv.fr/api/1/datasets/"
    "donnees-temps-reel-de-mesure-des-concentrations-de-polluants-atmospheriques-reglementes-1/"
)
PUBLIC_INDEX = (
    "https://files.data.gouv.fr/ineris/lcsqa/"
    "concentrations-de-polluants-atmospheriques-reglementes/temps-reel/"
)
PUBLIC_OBJECT_BASE = ('https://ineris.s3.rbx.io.cloud.ovh.net/lcsqa/'
                      'concentrations-de-polluants-atmospheriques-reglementes/temps-reel/')
API_BASE = "https://www.geodair.fr/api-ext"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = (20, 60)


def public_object_url(index_url: str) -> str:
    """Même stockage public direct que le collecteur mensuel, identité de l'index conservée."""
    if not index_url.startswith(PUBLIC_INDEX):
        raise ValueError('Objet absent de l\'index public Geodair attendu')
    relative=index_url.removeprefix(PUBLIC_INDEX)
    if not re.fullmatch(r'\d{4}/FR_E2_\d{4}-\d{2}-\d{2}\.csv',relative):
        raise ValueError('Chemin E2 public inattendu')
    return PUBLIC_OBJECT_BASE+relative


def now_iso() -> str:
    """Horodatage de collecte, distinct de la date des mesures."""
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def already_present(path: Path) -> bool:
    """Ne jamais écraser un fichier brut ; vérifier sa preuve si elle existe."""
    if not path.exists():
        return False
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Fichier existant vide ou invalide, à examiner manuellement : {path}")
    sidecar = path.with_name(path.name + ".provenance.json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("sha256") != sha256_file(path):
            raise RuntimeError(f"Empreinte différente de la provenance : {path}")
    else:
        print(f"ATTENTION : fichier existant sans provenance, laissé intact : {path}")
    print(f"Déjà présent, pas d'écrasement : {path}")
    return True


def record(path: Path, source_url: str, details: dict) -> None:
    metadata = {
        **details,
        "url_source": source_url,
        "telecharge_le_utc": now_iso(),
        "fichier": path.name,
        "taille_octets": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    sidecar = path.with_name(path.name + ".provenance.json")
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    print(f"FICHIER ENREGISTRÉ : {path} ({path.stat().st_size:,} octets)")


def is_csv(data: bytes) -> bool:
    """Écarte HTML, JSON et identifiants ; vérifie un en-tête tabulaire."""
    text = data.decode("utf-8-sig", errors="replace").lstrip()
    if not text or text.startswith(("<", "{", "[")):
        return False
    lines = text.splitlines()
    if not lines:
        return False
    return any(len(next(csv.reader([lines[0]], delimiter=d))) >= 2 for d in (";", ",", "\t"))


def save_response_raw(
    resp: requests.Response, target: Path, source_url: str, details: dict, *, kind: str = "csv"
) -> None:
    """Valide le préfixe puis écrit sans perdre de bloc ; publication sans écrasement."""
    try:
        if already_present(target):
            return
        resp.raise_for_status()
        chunks = resp.iter_content(chunk_size=65536)
        prefix = bytearray()
        # Un bloc HTTP peut être plus court que demandé : conserver le même itérateur.
        while len(prefix) < 4096:
            block = next(chunks, b"")
            if not block:
                break
            prefix.extend(block)
        if not prefix:
            raise RuntimeError("Réponse vide : aucun fichier sauvegardé")
        ctype = resp.headers.get("Content-Type", "").lower()
        if "html" in ctype or bytes(prefix).lstrip().lower().startswith(
            (b"<!doctype html", b"<html")
        ):
            raise RuntimeError("Page HTML reçue à la place du fichier attendu")
        if kind == "csv" and not is_csv(bytes(prefix)):
            raise RuntimeError("Réponse non tabulaire : aucun CSV sauvegardé")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=target.parent)
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                for block in chain([bytes(prefix)], chunks):
                    if block:
                        stream.write(block)
            expected = resp.headers.get("Content-Length")
            if expected and not resp.headers.get("Content-Encoding"):
                if temp.stat().st_size != int(expected):
                    raise RuntimeError(
                        "Téléchargement incomplet : taille différente de Content-Length"
                    )
            # Même dossier / même volume : création atomique, échoue si la cible existe.
            os.link(temp, target)
            record(target, source_url, details)
        finally:
            temp.unlink(missing_ok=True)
    finally:
        resp.close()


def get(session: requests.Session, url: str, **kwargs) -> requests.Response:
    """Appel borné, sans répétition automatique d'une génération d'export API."""
    allow_pending = kwargs.pop("allow_pending", False)
    response = session.get(url, timeout=TIMEOUT, **kwargs)
    if allow_pending and response.status_code == 412:
        return response
    if response.status_code in (401, 403, 429):
        status = response.status_code
        response.close()
        messages = {
            401: "Authentification refusée (HTTP 401)",
            403: "Accès refusé (HTTP 403)",
            429: "Limite d'appels atteinte (HTTP 429), reprendre plus tard",
        }
        raise RuntimeError(messages[status])
    if response.is_redirect and kwargs.get("allow_redirects") is False:
        response.close()
        raise RuntimeError("Redirection API inattendue : requête arrêtée")
    try:
        response.raise_for_status()
    except requests.RequestException:
        response.close()
        raise
    return response


def download_catalogue(session: requests.Session, root: Path) -> dict:
    """Le catalogue reste une métadonnée, jamais une mesure de pollution."""
    with get(session, CATALOGUE) as response:
        obj = response.json()
        if not isinstance(obj, dict) or not isinstance(obj.get("resources"), list):
            raise RuntimeError("Structure du catalogue inattendue")
        # Un instantané distinct pour ne pas figer un catalogue mutable au premier lancement.
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        save_response_raw(
            response,
            root / "catalogue" / f"geodair_{stamp}.json",
            response.url,
            {"nature": "metadonnees_catalogue_pas_mesures"},
            kind="json",
        )
        return obj


class IndexLinks(HTMLParser):
    """Lit les liens de l'index HTTP officiel sans dépendance supplémentaire."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        if tag == "a":
            self.links.extend(v for k, v in attrs if k == "href" and v)


def index_links(session: requests.Session, url: str) -> list[str]:
    with get(session, url) as response:
        parser = IndexLinks()
        parser.feed(response.text)
    base = urlparse(PUBLIC_INDEX)
    links = set()
    for href in parser.links:
        absolute = urljoin(url, href)
        parsed = urlparse(absolute)
        if (
            parsed.scheme == base.scheme
            and parsed.netloc == base.netloc
            and parsed.path.startswith(base.path)
            and not parsed.query
            and not parsed.fragment
            and ".." not in unquote(parsed.path).split("/")
        ):
            links.add(absolute)
    return sorted(links)


def list_public_objects(
    session: requests.Session, limit: int, year: int | None = None
) -> list[str]:
    """Parcourt les années annoncées par l'index, des plus récentes aux plus anciennes."""
    years = [
        url
        for url in index_links(session, PUBLIC_INDEX)
        if re.fullmatch(r"\d{4}/", url.removeprefix(PUBLIC_INDEX))
    ]
    if year is not None:
        years = [url for url in years if url.endswith(f"/{year}/")]
    files = []
    for folder in reversed(years):
        candidates = [
            url
            for url in index_links(session, folder)
            if re.fullmatch(r"FR_E2_\d{4}-\d{2}-\d{2}\.csv", url.rsplit("/", 1)[-1])
        ]
        files.extend(sorted(candidates, reverse=True))
        if len(files) >= limit:
            break
    if not files:
        raise RuntimeError("Aucun CSV E2 dans l'index pour les critères demandés")
    return files[:limit]


def download_public(
    session: requests.Session, root: Path, limit: int, year: int | None = None
) -> None:
    download_catalogue(session, root)
    urls = list_public_objects(session, limit, year)
    print(f"CSV publics sélectionnés : {len(urls)} (ordre des dates de mesure décroissant)")
    for url in urls:
        relative = url.removeprefix(PUBLIC_INDEX)
        target = root / "temps_reel" / relative
        if already_present(target):
            continue
        response = get(session, url, stream=True)
        save_response_raw(
            response,
            target,
            response.url,
            {"nature": "mesures_horaires_flux_E2", "chemin_index": relative},
        )


def stored_api_key() -> str:
    """Lit une clé protégée par Windows DPAPI, liée au compte utilisateur courant."""
    secret_path = PROJECT_ROOT / "data/metadata/geodair_api_key.dpapi"
    if os.name != "nt" or not secret_path.is_file():
        return ""
    command = (
        "$ErrorActionPreference='Stop'; "
        "$encrypted=(Get-Content -Raw -LiteralPath $env:PHARMASUPPLY_GEODAIR_SECRET).Trim(); "
        "$secure=ConvertTo-SecureString -String $encrypted; "
        "[Console]::Write(([System.Net.NetworkCredential]::new('', $secure)).Password)"
    )
    env = os.environ.copy()
    env["PHARMASUPPLY_GEODAIR_SECRET"] = str(secret_path)
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Impossible de lire la clé Windows locale") from exc
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(
            "Clé Windows illisible : relancer scripts/configurer_geodair.ps1 avec ce compte"
        )
    return result.stdout.strip()


def api_headers() -> dict[str, str]:
    key = os.environ.get("GEODAIR_API_KEY", "").strip() or stored_api_key()
    if not key:
        raise RuntimeError(
            "Clé absente : exécuter scripts/configurer_geodair.ps1 ou définir GEODAIR_API_KEY. "
            "Demande d'accès : https://www.geodair.fr/donnees/api"
        )
    return {"apikey": key, "accept": "text/csv; charset=UTF-8"}


def export_reference(
    session: requests.Session, root: Path, endpoint: str, filename: str, params: dict | None = None
) -> None:
    target = root / "references" / filename
    if already_present(target):
        return
    response = get(
        session,
        API_BASE + endpoint,
        headers=api_headers(),
        params=params or {},
        stream=True,
        allow_redirects=False,
    )
    save_response_raw(response, target, response.url, {"nature": "referentiel_brut_API"})


def parse_date(value: str) -> dt.datetime:
    try:
        return dt.datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Date attendue : AAAA-MM-JJ, reçu : {value}") from exc


def export_id(response: requests.Response) -> str:
    """N'accepte ni JSON d'erreur, ni booléen, ni page HTML comme identifiant."""
    try:
        obj = response.json()
    except ValueError:
        obj = response.text.strip()
    if isinstance(obj, dict):
        obj = next((obj[k] for k in ("id", "identifiant", "fileid") if k in obj), None)
    if not isinstance(obj, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,299}", obj):
        raise RuntimeError("Identifiant d'export absent ou réponse API inattendue")
    return obj


def download_historical(
    session: requests.Session,
    root: Path,
    polluant: str,
    type_donnee: str,
    date_debut: dt.datetime,
    date_fin: dt.datetime,
    *,
    ident: str | None = None,
) -> None:
    if date_fin <= date_debut:
        raise RuntimeError("La date de fin doit être après la date de début")
    if not re.fullmatch(r"[0-9A-Za-z]{2}", polluant):
        raise RuntimeError("Code polluant à deux caractères attendu")
    if not re.fullmatch(r"[0-9A-Za-z]{2,4}", type_donnee):
        raise RuntimeError("Type de données invalide : consulter le mode types")
    if ident is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,299}", ident):
        raise RuntimeError("Identifiant d'export invalide")
    target = (
        root
        / "historique"
        / f"geodair_{polluant}_{type_donnee}_{date_debut:%Y%m%d}_{date_fin:%Y%m%d}.csv"
    )
    if already_present(target):
        return
    headers = api_headers()
    params = {
        "date_debut": date_debut.strftime("%d/%m/%Y %H:%M"),
        "date_fin": date_fin.strftime("%d/%m/%Y %H:%M"),
        "type_donnee": type_donnee,
        "polluant": polluant,
        "date_calcul": "true",
    }
    if ident is None:
        with get(
            session,
            API_BASE + "/statistique/export",
            headers=headers,
            params=params,
            allow_redirects=False,
        ) as response:
            # La spécification officielle retourne un ID ; tolérer un CSV direct vérifié.
            if is_csv(response.content[:65536]):
                save_response_raw(
                    response,
                    target,
                    response.url,
                    {"nature": "mesures_historiques_brutes", "params": params},
                )
                return
            ident = export_id(response)
    print(f"Identifiant d'export : {ident} (réutilisable avec --id-export, mêmes critères)")
    for attempt in range(1, 7):
        with get(
            session,
            API_BASE + "/download",
            params={"id": ident},
            headers=headers,
            stream=True,
            allow_redirects=False,
            allow_pending=True,
        ) as response:
            if response.status_code == 200:
                save_response_raw(
                    response,
                    target,
                    response.url,
                    {"nature": "mesures_historiques_brutes", "params": params, "id_export": ident},
                )
                return
            if response.status_code not in (204, 412):
                raise RuntimeError(f"Statut de téléchargement inattendu : {response.status_code}")
        print(f"Export non prêt, essai {attempt}/6")
        if attempt < 6:
            time.sleep(10)
    raise RuntimeError(f"Export non prêt. Reprendre avec --id-export {ident} et les mêmes critères")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Télécharge des fichiers Geod'air bruts")
    parser.add_argument(
        "mode",
        nargs="?",
        default="public",
        choices=["catalogue", "public", "polluants", "types", "historique"],
    )
    parser.add_argument("--dossier", type=Path, default=PROJECT_ROOT / "data/raw/geodair")
    parser.add_argument("--limite", type=int, default=1, help="Nombre de CSV publics, défaut : 1")
    parser.add_argument("--annee", type=int, help="Année à sélectionner dans l'index public")
    parser.add_argument("--polluant", default="03", help="Code à confirmer avec le mode polluants")
    parser.add_argument("--type-donnee", default="a1", help="Code à confirmer avec le mode types")
    parser.add_argument("--debut", type=parse_date, default=dt.datetime(2025, 1, 1))
    parser.add_argument("--fin", type=parse_date, default=dt.datetime(2025, 1, 2))
    parser.add_argument("--id-export", help="Reprendre un export existant, avec les mêmes critères")
    args = parser.parse_args(argv)
    if args.limite < 1:
        parser.error("--limite doit être supérieur ou égal à 1")
    if args.annee is not None and not 1900 <= args.annee <= 2100:
        parser.error("--annee doit être comprise entre 1900 et 2100")
    if args.id_export and args.mode != "historique":
        parser.error("--id-export nécessite le mode historique")
    root = args.dossier.resolve()
    print(f"Mode : {args.mode} | Dossier : {root}")
    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent": "PharmaSupplyAI/0.1 (recherche, donnees brutes)"})
            if args.mode == "catalogue":
                download_catalogue(session, root)
            elif args.mode == "public":
                download_public(session, root, args.limite, args.annee)
            elif args.mode == "polluants":
                export_reference(session, root, "/polluant/export", "polluants_geodair.csv")
            elif args.mode == "types":
                export_reference(
                    session,
                    root,
                    "/type-donnees/export",
                    f"types_geodair_{args.polluant}.csv",
                    {"codes_polluants": args.polluant},
                )
            else:
                download_historical(
                    session,
                    root,
                    args.polluant,
                    args.type_donnee,
                    args.debut,
                    args.fin,
                    ident=args.id_export,
                )
    except requests.Timeout:
        print(
            "ERREUR : le serveur Geodair n'a pas répondu dans le délai prévu. "
            "La configuration locale est conservée ; la validité de la clé n'est pas confirmée. "
            "Réessayer la même commande plus tard.",
            file=sys.stderr,
        )
        return 1
    except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
