"""Référentiel public CIP13 → CIS → ATC, indépendant de tout fichier d'officine."""

import hashlib
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from pharmasupply.application.jobs import ecrire, lire
from pharmasupply.referentiels.bdpm import BASE, POINTER, tableau

POINTER_CIP = "data/metadata/referentiels27/cip13_courant.json"
VERROU = threading.Lock()


def exporter(root, folder, mappings, names, preuves):
    root, folder = Path(root), Path(folder)
    presentations = tableau(folder / "CIS_CIP_bdpm.txt", [
        "cis", "cip7", "presentation", "statut", "commercialisation", "date_commercialisation",
        "cip13", "agrement", "remboursement", "prix", "prix_honoraires", "honoraires", "indications"])
    rows, ambiguities = {}, set()
    for item in presentations.to_dict("records"):
        cip, cis = item["cip13"].strip(), item["cis"].strip()
        if not re.fullmatch(r"\d{13}", cip):
            continue
        mapping = mappings.get(cis, {})
        atc = mapping.get("atc")
        row = {"cip13": cip, "cis": cis, "nom": names.get(cis), "atc": atc,
               "atc3": atc[:4] if atc and len(atc) >= 4 else None,
               "preuve_atc": mapping.get("preuve_atc")}
        if cip in rows and rows[cip] != row:
            ambiguities.add(cip)
        rows[cip] = row
    report = {"consulte_le": datetime.now(timezone.utc).isoformat(), "sources": preuves,
              "medicaments": [r for cip, r in rows.items() if cip not in ambiguities],
              "cip_ambigus_exclus": len(ambiguities)}
    output = root / "data/processed/referentiels27" / (folder.name + "_cip13.json")
    ecrire(output, report)
    ecrire(root / POINTER_CIP, {"fichier": output.relative_to(root).as_posix()})
    return report


def _initialiser(root):
    """Amorçage des seuls fichiers officiels nécessaires, sans relancer la veille/RAG."""
    now = datetime.now(timezone.utc)
    folder = root / "data/raw/referentiels27" / (now.strftime("%Y%m%dT%H%M%S%fZ") + "_cip13")
    folder.mkdir(parents=True, exist_ok=True)
    response = requests.get(BASE + "/telechargement", timeout=35)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    proofs = []
    for name in ["CIS_bdpm.txt", "CIS_CIP_bdpm.txt", "CIS_MITM.txt"]:
        anchor = soup.find("a", href=lambda h: h and h.endswith("/" + name))
        if anchor is None:
            raise ValueError("Fichier officiel BDPM indisponible.")
        url = BASE + anchor["href"]
        match = re.search(r"(\d{2}/\d{2}/\d{4})", anchor.get_text(" ", strip=True))
        download = requests.get(url, timeout=60)
        download.raise_for_status()
        (folder / name).write_bytes(download.content)
        proofs.append({"url": url, "date_source": pd.to_datetime(match[1], dayfirst=True).date().isoformat() if match else None,
                       "consulte_le": now.isoformat(), "sha256": hashlib.sha256(download.content).hexdigest()})
    drugs = tableau(folder / "CIS_bdpm.txt", ["cis", "nom", "forme", "voie", "autorisation", "procedure", "commercialisation", "date_amm", "statut_bdm", "europe", "titulaire", "surveillance"])
    mitm = tableau(folder / "CIS_MITM.txt", ["cis", "atc", "nom_mitm", "titulaire", "exploitant", "date_publication", "url_bdpm"])
    mappings = {}
    # Réutilise aussi les correspondances RCP déjà établies par le collecteur.
    if (root / POINTER).exists():
        current = lire(root / lire(root / POINTER)["fichier"])
        for alert in current.get("alertes", []):
            mappings[alert["cis"]] = {k: alert[k] for k in ("atc", "preuve_atc")}
    for cis, group in mitm.groupby("cis"):
        codes = {str(x).strip().upper() for x in group.atc if re.fullmatch(r"[A-Z]\d{2}[A-Z]{1,2}\d{0,2}", str(x).strip().upper())}
        if len(codes) == 1:
            mappings[cis] = {"atc": codes.pop(), "preuve_atc": BASE + "/download/file/CIS_MITM.txt"}
        elif len(codes) > 1:
            mappings.pop(cis, None)
    return exporter(root, folder, mappings, drugs.drop_duplicates("cis").set_index("cis").nom.to_dict(), proofs)


def correspondances(root):
    """Renvoie uniquement des données publiques ; aucun CIP utilisateur n'est reçu."""
    root = Path(root)
    with VERROU:
        pointer = root / POINTER_CIP
        report = lire(root / lire(pointer)["fichier"]) if pointer.exists() else _initialiser(root)
    report = {**report, "alertes": [], "date_alertes": None, "alertes_disponibles": False}
    if (root / POINTER).exists():
        alerts = lire(root / lire(root / POINTER)["fichier"])
        report.update(alertes=alerts["alertes"], date_alertes=alerts["date_fichier"], alertes_disponibles=True)
    return report
