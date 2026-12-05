"""Signaux ANSM via la BDPM : lien CIS–ATC documenté, aucun classement par similarité."""

import hashlib
import io
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from pharmasupply.application.jobs import ecrire, lire
from pharmasupply.referentiels.atc3 import NOMS

BASE = "https://base-donnees-publique.medicaments.gouv.fr"
POINTER = "data/metadata/referentiels27/bdpm_courant.json"
STATUS = {"1": "rupture_confirmee", "2": "tension", "3": "arret_commercialisation", "4": "remise_a_disposition"}


def tableau(path, columns):
    frame = pd.read_csv(path, sep="\t", encoding="cp1252", header=None, dtype=str, keep_default_na=False)
    if frame.shape[1] != len(columns):
        raise ValueError("Schéma du fichier BDPM non reconnu.")
    frame.columns = columns
    return frame


def actualiser(root):
    root = Path(root)
    now = datetime.now(timezone.utc)
    folder = root / "data/raw/referentiels27" / now.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=True)
    page = requests.get(BASE + "/telechargement", timeout=35)
    page.raise_for_status()
    soup = BeautifulSoup(page.text, "html.parser")
    dates, proofs = {}, []
    for name in ["CIS_bdpm.txt", "CIS_CIP_Dispo_Spec.txt", "CIS_MITM.txt", "CIS_CIP_bdpm.txt"]:
        anchor = soup.find("a", href=lambda h: h and h.endswith("/" + name))
        if anchor is None:
            raise ValueError("Lien BDPM officiel absent.")
        match = re.search(r"(\d{2}/\d{2}/\d{4})", anchor.get_text(" ", strip=True))
        dates[name] = pd.to_datetime(match[1], dayfirst=True).date().isoformat() if match else None
        url = BASE + anchor["href"]
        path = folder / name
        if not path.exists():
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
        proof = {"url": url, "date_source": dates[name], "consulte_le": now.isoformat(),
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        ecrire(path.with_name(name + ".source.json"), proof)
        proofs.append(proof)
    drugs = tableau(folder / "CIS_bdpm.txt", ["cis", "nom", "forme", "voie", "autorisation", "procedure", "commercialisation", "date_amm", "statut_bdm", "europe", "titulaire", "surveillance"])
    stock = tableau(folder / "CIS_CIP_Dispo_Spec.txt", ["cis", "cip13", "code_statut", "statut_source", "date_debut", "date_maj", "date_remise", "url"])
    mitm = tableau(folder / "CIS_MITM.txt", ["cis", "atc", "nom_mitm", "titulaire", "exploitant", "date_publication", "url_bdpm"])
    mappings = {}
    for cis, rows in mitm.groupby("cis"):
        codes = sorted(set(x.strip().upper() for x in rows.atc if re.fullmatch(r"[A-Z]\d{2}[A-Z]{1,2}\d{0,2}", x.strip().upper())))
        if len(codes) == 1:
            mappings[cis] = {"atc": codes[0], "preuve_atc": BASE + "/download/file/CIS_MITM.txt", "methode_atc": "BDPM CIS_MITM : jointure exacte CIS"}
    unresolved = sorted(set(stock.cis) - set(mappings))
    rcp_folder = root / "data/raw/referentiels27" / now.strftime("%Y%m%d") / "rcp"
    rcp_folder.mkdir(parents=True, exist_ok=True)

    def rcp(cis):
        path = rcp_folder / (cis + ".html")
        url = BASE + "/medicament/" + cis + "/extrait#tab-rcp"
        try:
            if not path.exists():
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                path.write_bytes(r.content)
            text = BeautifulSoup(path.read_bytes(), "html.parser").get_text(" ", strip=True)
            found = sorted(set(re.findall(r"code\s+ATC\s*[:：]?\s*([A-Z]\d{2}[A-Z]{2}\d{2})\b", text, flags=re.I)))
            if len(found) == 1:
                return cis, {"atc": found[0].upper(), "preuve_atc": url, "methode_atc": "RCP BDPM : code ATC explicite, CIS exact"}
        except (OSError, requests.RequestException):
            pass
        return cis, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for cis, mapping in pool.map(rcp, unresolved):
            if mapping:
                mappings[cis] = mapping
    names = drugs.drop_duplicates("cis").set_index("cis").nom.to_dict()
    alerts, missing = [], []
    for row in stock.to_dict("records"):
        if row["code_statut"] not in STATUS or not row["url"].startswith("https://ansm.sante.fr/"):
            continue
        mapping = mappings.get(row["cis"])
        if not mapping:
            missing.append(row["cis"])
            continue
        code = mapping["atc"][:4]
        if code not in NOMS:
            continue
        parsed_dates = {key: (pd.to_datetime(row[key], dayfirst=True, errors="coerce").date().isoformat() if row[key] and not pd.isna(pd.to_datetime(row[key], dayfirst=True, errors="coerce")) else None)
                        for key in ["date_debut", "date_maj", "date_remise"]}
        alerts.append({"id": hashlib.sha256((row["cis"] + row["cip13"] + row["url"]).encode()).hexdigest()[:20],
            "atc3": code, "atc": mapping["atc"], "cis": row["cis"], "cip13": row["cip13"] or None,
            "medicament": names.get(row["cis"], "Spécialité CIS " + row["cis"]), "organisme": "ANSM", "relais": "BDPM",
            "statut": STATUS[row["code_statut"]], "statut_source": row["statut_source"], "url": row["url"],
            **parsed_dates, **mapping, "date_fichier": dates["CIS_CIP_Dispo_Spec.txt"],
            "consulte_le": now.isoformat(), "verification": "Code CIS exact et ATC officiel ; statut publié ANSM via BDPM"})
    output = root / "data/processed/referentiels27" / now.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=True)
    report = {"consulte_le": now.isoformat(), "date_fichier": dates["CIS_CIP_Dispo_Spec.txt"], "sources": proofs,
              "alertes": alerts, "cis_non_classes": sorted(set(missing)), "couverture_complete": not missing,
              "specialites_stock": len(set(stock.cis)), "specialites_classees": len(set(stock.cis) & set(mappings)),
              "limite": "Fichier des spécialités signalées par l'ANSM, pas une mesure des stocks des officines ni une garantie d'exhaustivité."}
    ecrire(output / "alertes.json", report)
    ecrire(root / POINTER, {"fichier": (output / "alertes.json").relative_to(root).as_posix()})
    from pharmasupply.referentiels.cip13 import exporter
    exporter(root, folder, mappings, names, proofs)
    return report


def contexte(root, code):
    if code not in NOMS:
        raise ValueError("Classe ATC3 inconnue.")
    path = Path(root) / POINTER
    if not path.exists():
        return {"alertes": [], "couverture_complete": False, "date_fichier": None,
                "consulte_le": None, "etat": "Référentiel officiel non disponible."}
    report = lire(Path(root) / lire(path)["fichier"])
    return {k: report[k] for k in ["couverture_complete", "date_fichier", "consulte_le", "limite"]} | {
        "alertes": [a for a in report["alertes"] if a["atc3"] == code],
        "associations_non_resolues": len(report["cis_non_classes"])}
