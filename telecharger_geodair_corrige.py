#!/usr/bin/env python3
"""Collecte Geod'air par l'API officielle, sans stocker ni afficher la clé.

Usage (depuis le projet PharmaSupply_AI):
    python telecharger_geodair.py --annee 2013
    python telecharger_geodair.py --tout
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from getpass import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import unicodedata

import requests

BASE = "https://www.geodair.fr/api-ext"
POLLUTANTS = {"NO2": "03", "PM2.5": "39"}  # Codes officiels Geod'air
MAX_CALLS = 14  # marge conservatrice sous la limite officielle de 15/h
RATE_WINDOW_SECONDS = 3600


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", value.lower()).strip()


def rows_csv(content: bytes) -> list[dict]:
    txt = content.decode("utf-8-sig", errors="replace")
    sample = txt[:15000]
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=";,\t").delimiter
    except csv.Error:
        sep = ";"
    return list(csv.DictReader(io.StringIO(txt), delimiter=sep))


def daily_type_code(content: bytes) -> str:
    rows = rows_csv(content)
    choices = []
    for row in rows:
        fields = {normalize(k): str(v or "").strip() for k, v in row.items() if k}
        label = " ".join(v for k, v in fields.items() if k != "identifiant")
        if "journali" not in normalize(label) or "moy" not in normalize(label):
            continue
        candidate = fields.get("identifiant") or fields.get("id") or fields.get("code")
        if candidate and re.fullmatch(r"[a-zA-Z0-9_-]{1,10}", candidate):
            choices.append((candidate, label))
    distinct = sorted({code for code, _ in choices})
    if len(distinct) != 1:
        raise ValueError(
            "Type 'moyenne journalière' non identifié sans ambiguïté. "
            "Consulte data/metadata/geodair_api/types_*.csv et la documentation officielle."
        )
    return distinct[0]


class Client:
    def __init__(self, key: str, metadata: Path):
        self.session = requests.Session()
        self.session.headers.update({"apikey": key, "Accept": "text/csv; charset=UTF-8"})
        self.metadata = metadata
        self.metadata.mkdir(parents=True, exist_ok=True)
        self.rate_file = metadata / "appels_sans_secrets.json"

    def rate_limit(self):
        while True:
            now = datetime.now(timezone.utc)
            try:
                events = [datetime.fromisoformat(x) for x in json.loads(self.rate_file.read_text(encoding="utf-8"))]
            except (OSError, json.JSONDecodeError, ValueError):
                events = []
            events = [d for d in events if 0 <= (now - d).total_seconds() < RATE_WINDOW_SECONDS]
            if len(events) < MAX_CALLS:
                events.append(now)
                self.rate_file.write_text(json.dumps([d.isoformat() for d in events], indent=2), encoding="utf-8")
                return
            wait = max(1, int((events[0] + timedelta(seconds=RATE_WINDOW_SECONDS) - now).total_seconds()) + 2)
            print(f"Limite Geod'air : nouvelle requête dans {wait} secondes.", flush=True)
            time.sleep(wait)

    def get(self, path: str, params: dict | None = None, timeout: int = 180) -> requests.Response:
        """Relance au maximum deux fois en cas de problème temporaire du serveur.

        Chaque tentative respecte le journal de quota Geod'air (14 requêtes/h).
        La clé API reste dans l'en-tête HTTP et n'est jamais écrite sur disque.
        """
        for tentative in range(1, 3):
            self.rate_limit()
            try:
                response = self.session.get(BASE + path, params=params, timeout=(15, timeout))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as erreur:
                if tentative == 1:
                    print(f"Connexion temporairement indisponible ({type(erreur).__name__}). Un nouvel essai dans 20 secondes.", flush=True)
                    time.sleep(20)
                    continue
                raise RuntimeError(
                    "Geod'air reste inaccessible après deux essais. "
                    "Réessaie plus tard ou utilise l'export avancé sur le site."
                ) from None
            except requests.RequestException as erreur:
                raise RuntimeError(f"Échec de connexion ({type(erreur).__name__}).") from None

            if response.status_code in (401, 403):
                raise RuntimeError(f"HTTP {response.status_code} : accès non autorisé ou clé refusée.")
            if response.status_code == 429:
                raise RuntimeError("HTTP 429 : quota Geod'air atteint. Réessaie après une heure.")
            if response.status_code in (502, 503, 504):
                if tentative == 1:
                    print(f"Serveur Geod'air : HTTP {response.status_code}. Un nouvel essai dans 20 secondes.", flush=True)
                    time.sleep(20)
                    continue
                raise RuntimeError(
                    f"Geod'air renvoie encore HTTP {response.status_code} pour {path}. "
                    "Le serveur n'a pas pu traiter la requête ; réessaie plus tard "
                    "ou utilise l'export avancé sur le site."
                )
            if response.status_code not in (200, 202, 204, 412):
                raise RuntimeError(
                    f"Erreur Geod'air HTTP {response.status_code} pour {path} : "
                    f"{response.text[:180]}"
                )
            return response
        raise AssertionError("Inaccessible : les deux tentatives ont échoué.")


def job_id(content: bytes) -> str:
    txt = content.decode("utf-8-sig", errors="replace").strip().strip('"')
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            txt = str(obj.get("id") or obj.get("identifier") or obj.get("jobId") or "")
        elif isinstance(obj, str):
            txt = obj
    except (ValueError, TypeError):
        pass
    if not txt or len(txt) > 350 or re.search(r"[\s<>]", txt):
        raise RuntimeError("Réponse inattendue lors de la génération de l'export (identifiant invalide).")
    return txt


def date_range(year: int) -> tuple[str, str]:
    if year == 2026:
        return "01/01/2026 00:00", "01/08/2026 00:00"  # 175 mois Medic'AM jusqu'en juillet
    return f"01/01/{year} 00:00", f"01/01/{year+1} 00:00"


def download_one(client: Client, output: Path, year: int, pollutant: str, type_code: str):
    name = f"geodair_{pollutant.replace('.', '_')}_journalier_{year}.csv"
    target = output / name
    if target.exists() and target.stat().st_size > 100:
        print("Déjà présent, conservé :", target)
        return
    id_file = output / f"{name}.job.json"
    if id_file.exists():
        task = json.loads(id_file.read_text(encoding="utf-8"))
        identifier = task["id"]
    else:
        begin, end = date_range(year)
        print("Demande :", pollutant, year, begin, end, flush=True)
        answer = client.get("/statistique/export", {
            "date_debut": begin, "date_fin": end,
            "type_donnee": type_code, "polluant": POLLUTANTS[pollutant],
        })
        if answer.status_code != 200:
            raise RuntimeError(f"L'export n'a pas été créé (HTTP {answer.status_code}).")
        identifier = job_id(answer.content)
        id_file.write_text(json.dumps({"id": identifier, "polluant": pollutant, "annee": year}, indent=2), encoding="utf-8")
    for attempt in range(8):
        result = client.get("/download", {"id": identifier}, timeout=300)
        if result.status_code in (202, 204, 412):
            print("Fichier Geod'air en préparation; nouvelle consultation dans la limite du quota.", flush=True)
            continue
        if len(result.content) <= 100 or result.content.lstrip().startswith(b"<"):
            raise RuntimeError("La réponse n'est pas un export CSV exploitable; conserver l'identifiant du job pour diagnostic.")
        # L'API produit du CSV; les caractères 'Date de début', 'Polluant' peuvent varier selon l'encodage.
        first = result.content[:4096].decode("utf-8-sig", errors="replace").lower()
        if "polluant" not in first and "date" not in first and not result.content.startswith(b"PK\x03\x04"):
            raise RuntimeError("Format reçu inattendu; aucun fichier brut écrasé.")
        is_zip = result.content.startswith(b"PK\x03\x04")
        final = target.with_suffix(".zip") if is_zip else target
        temp = final.with_suffix(final.suffix + ".part")
        temp.write_bytes(result.content)
        temp.replace(final)
        digest = hashlib.sha256(result.content).hexdigest()
        (output / (final.name + ".sha256")).write_text(f"{digest}  {final.name}\n", encoding="utf-8")
        id_file.unlink(missing_ok=True)
        print(f"OK : {final} ({len(result.content):,} octets)", flush=True)
        return
    raise RuntimeError("Export non prêt après huit consultations. Le .job.json permet de reprendre sans redemander l'export.")


def main():
    parser = argparse.ArgumentParser(description="Télécharge NO2 et PM2.5 journaliers via l'API officielle Geod'air.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--annee", type=int, help="Tester une seule année (ex. 2013)")
    mode.add_argument("--tout", action="store_true", help="Télécharger 2013–juillet 2026 avec reprise et quota")
    parser.add_argument("--racine", type=Path, default=Path.cwd(), help="Racine du projet PharmaSupply_AI")
    args = parser.parse_args()
    if args.annee is not None and not (2013 <= args.annee <= 2026):
        parser.error("Geod'air commence en 2013; choisir une année entre 2013 et 2026.")
    root = args.racine.resolve()
    out = root / "data/raw/pollution/geodair_api"
    meta = root / "data/metadata/geodair_api"
    out.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    print("Collecte officielle, sans transformation. Les données 2012 ne sont pas disponibles dans cette source.")
    print("La clé est saisie masquée, jamais enregistrée dans le programme ni les résultats.")
    key = (os.environ.get("GEODAIR_API_KEY") or getpass("Clé API Geod'air : ")).strip()
    if not key:
        raise SystemExit("Clé API absente.")
    client = Client(key, meta)
    years = list(range(2013, 2027)) if args.tout else [args.annee]
    for pollutant, code in POLLUTANTS.items():
        path = meta / f"types_{code}.csv"
        if not path.exists():
            print(f"Récupération des types de statistiques pour {pollutant}...")
            response = client.get("/type-donnees/export", {"codes_polluants": code})
            if response.status_code != 200:
                raise RuntimeError(f"Types indisponibles pour {pollutant} (HTTP {response.status_code}).")
            path.write_bytes(response.content)
        code_type = daily_type_code(path.read_bytes())
        for year in years:
            download_one(client, out, year, pollutant, code_type)
    print("Collecte terminée. Vérifier les dates et la qualité des CSV avant de calculer des moyennes mensuelles.")


if __name__ == "__main__":
    main()
