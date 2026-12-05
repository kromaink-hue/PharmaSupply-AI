"""Vérifier les seize intitulés ATC et récupérer les signaux officiels BDPM/ANSM."""

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import requests
from bs4 import BeautifulSoup

from pharmasupply.application.jobs import ecrire
from pharmasupply.pharmademand.actualisation import date_paris
from pharmasupply.referentiels.atc3 import NOMS, source_atc
from pharmasupply.referentiels.bdpm import actualiser


def verifier_atc(code):
    url = source_atc(code)
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    labels = [a.get_text(" ", strip=True) for a in soup.select("a[href]")
              if parse_qs(urlparse(a["href"]).query).get("code") == [code]
              and a.get_text(" ", strip=True).isupper()]
    if not labels:
        raise ValueError("Intitulé ATC officiel introuvable : " + code)
    folder = ROOT / "data/raw/referentiels27/atc2026"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (code + ".html")
    path.write_bytes(response.content)
    return {"atc3": code, "nom_fr": NOMS[code], "libelle_original_en": labels[0], "source": url,
            "consulte_le": date_paris().isoformat(), "sha256": hashlib.sha256(response.content).hexdigest(),
            "statut_traduction": "Intitulé français de présentation rapproché du libellé original anglais."}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        classes = list(pool.map(verifier_atc, NOMS))
    ecrire(ROOT / "data/metadata/referentiels27/atc3_verifie.json", {"classification": "ATC/DDD 2026", "classes": classes})
    print("ATC :", len(classes), "codes vérifiés", flush=True)
    report = actualiser(ROOT)
    print({k: report[k] for k in ["date_fichier", "specialites_stock", "specialites_classees", "couverture_complete"]}, flush=True)
    print("Alertes dans les 16 classes :", len(report["alertes"]), flush=True)
