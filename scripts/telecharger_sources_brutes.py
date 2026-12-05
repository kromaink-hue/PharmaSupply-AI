#!/usr/bin/env python3
"""Téléchargement SANS transformation des sources publiques PharmaSupply AI.
Python 3.11+, bibliothèque standard uniquement. Pas de téléchargement Medic'AM/Geod'air.
Fichiers stockés sous data/raw/... depuis la racine du projet.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

HEADERS = {"User-Agent": "PharmaSupplyAI-collecte-recherche/1.0 (https://www.data.gouv.fr/)", "Accept": "*/*"}
DG = "https://www.data.gouv.fr/api/1/datasets/"
SENT = "https://sentiweb2.sentiweb.fr/api/v1/datasets/rest"
ODISSE = "https://odisse.santepubliquefrance.fr/api/explore/v2.1/catalog/datasets"


def normalise(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s).lower() if not unicodedata.combining(ch))


def chemin_sur(nom: str) -> str:
    nom = nom.strip().replace("\\", "_").replace("/", "_")
    nom = re.sub(r'[^a-zA-Z0-9_.-]+', '_', nom)
    nom = nom.strip("._")
    return (nom[:170] or "ressource")


def nom_ressource(r: dict) -> str:
    url = r.get("url") or ""
    base = r.get("title") or r.get("filename") or urlparse(url).path.split("/")[-1]
    ext = (r.get("format") or "").lower().lstrip(".")
    if not ext and urlparse(url).path.endswith(".gz"):
        ext = "gz"
    if ext and not base.lower().endswith("." + ext):
        # Respecter les archives déjà suffixées .csv.gz ou .zip.
        if not (base.lower().endswith(".gz") or base.lower().endswith(".zip") or base.lower().endswith(".xlsx")):
            base += "." + ext
    # ID obligatoire pour éviter collisions de ressources
    rid = str(r.get("id", ""))[:10]
    return chemin_sur((rid + "__" if rid else "") + base)


class Collecteur:
    def __init__(self, projet: Path, forcer: bool):
        self.projet = projet
        self.raw = projet / "data" / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.forcer = forcer
        self.resultats = []
        self.nb_ok = 0
        self.nb_err = 0
        self.nb_exist = 0

    def journal(self, statut: str, categorie: str, fichier: Path | str, url: str, taille=0, sha256="", erreur=""):
        record = {
            "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "statut": statut,
            "categorie": categorie,
            "fichier": str(fichier),
            "url": url,
            "octets": taille,
            "sha256": sha256,
            "erreur": str(erreur)[:500],
        }
        self.resultats.append(record)
        if statut == "ok":
            self.nb_ok += 1
        elif statut == "existant":
            self.nb_exist += 1
        else:
            self.nb_err += 1
        print(f"[{statut.upper():8}] {categorie:<18} {str(fichier)[-85:]}" + (f" : {str(erreur)[:110]}" if erreur else ""), flush=True)

    def telecharge(self, categorie: str, url: str, relatif: str, *, ajouter_headers=None) -> Path | None:
        destination = self.raw / relatif
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and destination.stat().st_size > 0 and not self.forcer:
            self.journal("existant", categorie, destination, url, destination.stat().st_size)
            return destination
        temporaire = destination.with_name(destination.name + ".part")
        derniere_erreur = None
        for essai in range(3):
            try:
                req = Request(url, headers={**HEADERS, **(ajouter_headers or {})})
                with urlopen(req, timeout=75) as resp:
                    ctype = resp.headers.get("Content-Type", "").lower()
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    # Éviter de stocker une page d'erreur HTML en guise de CSV.
                    if "text/html" in ctype and not destination.suffix.lower() in (".html", ".htm"):
                        raise RuntimeError("Serveur a renvoyé une page HTML au lieu des données")
                    sha = hashlib.sha256()
                    taille = 0
                    with temporaire.open("wb") as fo:
                        while True:
                            b = resp.read(1024 * 1024)
                            if not b:
                                break
                            fo.write(b)
                            sha.update(b)
                            taille += len(b)
                    if taille == 0:
                        raise RuntimeError("Réponse vide")
                    if destination.suffix == ".json":
                        try:
                            json.loads(temporaire.read_text(encoding="utf-8"))
                        except (UnicodeError, json.JSONDecodeError) as e:
                            raise RuntimeError(f"Réponse JSON invalide : {e}")
                    temporaire.replace(destination)
                    self.journal("ok", categorie, destination, url, taille, sha.hexdigest())
                    return destination
            except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as e:
                derniere_erreur = e
                temporaire.unlink(missing_ok=True)
                if isinstance(e, RuntimeError):
                    break
                if isinstance(e, HTTPError) and e.code not in (408, 429, 500, 502, 503, 504):
                    break
                if essai < 2:
                    attente = 3 * (essai + 1)
                    if isinstance(e, HTTPError) and e.code == 429:
                        try:
                            attente = min(60, max(attente, int(e.headers.get("Retry-After", attente))))
                        except (TypeError, ValueError):
                            pass
                    time.sleep(attente)
        self.journal("erreur", categorie, destination, url, erreur=derniere_erreur)
        return None

    def api_json(self, categorie: str, url: str, relatif: str):
        p = self.telecharge(categorie, url, relatif, ajouter_headers={"Accept": "application/json"})
        if not p:
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            self.journal("erreur", categorie, p, url, erreur=f"Métadonnées non lisibles : {e}")
            return None

    def data_gouv(self, slug: str, dossier: str):
        obj = self.api_json(dossier, DG + slug + "/", f"{dossier}/catalogue_dataset.json")
        return obj.get("resources", []) if isinstance(obj, dict) else []

    def sentinelles(self):
        self.telecharge("sentinelles", SENT + "/version", "sentinelles/version.txt")
        indicators = self.api_json("sentinelles", SENT + "/indicators", "sentinelles/indicators.json")
        if not isinstance(indicators, list):
            return
        by_type = {"ira": [], "diarrhee_aigue": [], "syndrome_grippal_historique": []}
        for i in indicators:
            nom = normalise(str(i.get("name", "")))
            iid = str(i.get("id", ""))
            if "diarrh" in nom or iid == "6":
                cat = "diarrhee_aigue"
            elif "infection" in nom and "respiratoire" in nom:
                cat = "ira"
            elif "syndrome gripp" in nom or iid == "3":
                cat = "syndrome_grippal_historique"
            else:
                continue
            for ds in i.get("datasets", []):
                ds_id = ds.get("id") or ds.get("dsid")
                if (not ds_id or ds.get("geo") != "PAY"
                    or ds.get("time_scale") != "week"
                    or ds.get("type", "inc") not in ("inc", None)
                    or "all" not in ds.get("spans", ["all"])):
                    continue
                by_type[cat].append(str(ds_id))
        for cat, ids in by_type.items():
            if not ids:
                self.journal("erreur", "sentinelles", cat, SENT + "/indicators", erreur="Aucun indicateur national hebdomadaire correspondant dans le catalogue")
            for dsid in dict.fromkeys(ids):
                q = urlencode({"id": dsid, "span": "all", "$format": "csv"})
                self.telecharge("sentinelles", f"{SENT}/dataset?{q}",
                                f"sentinelles/{cat}/{chemin_sur(dsid)}.csv",
                                ajouter_headers={"Accept": "text/csv"})
                time.sleep(1.2)  # respect du serveur

    def calendriers(self):
        for annee in range(2012, 2027):
            url = f"https://calendrier.api.gouv.fr/jours-feries/metropole/{annee}.json"
            self.telecharge("jours_feries", url, f"jours_feries/metropole_{annee}.json")
        url = "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/fr-en-calendrier-scolaire/exports/csv"
        self.telecharge("vacances_scolaires", url, "vacances_scolaires/calendrier_scolaire_complet.csv")

    def pollens(self):
        for r in self.data_gouv("donnees-historiques-de-surveillance-des-pollens-et-des-moisissures", "pollens"):
            titre = normalise(str(r.get("title", "")))
            if not r.get("url"):
                continue
            if ("bdd" in titre or "documentation" in titre or "liste des stations" in titre
                or "station" in titre) and r.get("format", "").lower() in {"zip", "xlsx", "xls", "csv"}:
                self.telecharge("pollens", r["url"], "pollens/" + nom_ressource(r))

    def meteo(self, departement: str | None = None):
        ressources = self.data_gouv("donnees-climatologiques-de-base-quotidiennes", "meteo_france")
        selection = []
        for r in ressources:
            titre = normalise(str(r.get("title", ""))).replace(" ", "_")
            match = re.search(r"departement_([0-9]{2}|2a|2b)_", titre)
            if not match or not r.get("url"):
                continue
            dept = match.group(1).upper()
            if dept not in {"2A", "2B"} and (not dept.isdigit() or not 1 <= int(dept) <= 95):
                continue
            if departement and dept != departement.upper():
                continue
            if not ("rr-t-vent" in titre or "rr_t_vent" in titre):
                continue
            if not ("1950-2024" in titre or "2025-2026" in titre):
                continue
            selection.append(r)
        if not selection:
            self.journal("erreur", "meteo_france", "catalogue", DG, erreur="Aucune ressource correspondant au filtre des années et départements")
            return
        print(f"Météo-France : {len(selection)} fichiers officiels CSV.GZ sélectionnés. Volume total potentiellement important.")
        for i, r in enumerate(sorted(selection, key=lambda x: x.get("title", "")), 1):
            self.telecharge("meteo_france", r["url"], "meteo_france/" + nom_ressource(r))
            if i % 20 == 0:
                self.sauvegarde_journal()

    def odisse(self):
        # Slugs trouvés dans le catalogue public Odissé ; on télécharge chaque CSV original.
        slugs = {
            "grippe": "grippe-passages-aux-urgences-et-actes-sos-medecins-france",
            "bronchiolite": "bronchiolite-passages-aux-urgences-et-actes-sos-medecins-france",
            "covid19": "covid-19-passages-aux-urgences-et-actes-sos-medecins-france",
            "ira": "infections-respiratoires-aigues-ira-passages-aux-urgences-et-actes-sos-medecins-france",
        }
        for cat, slug in slugs.items():
            self.api_json("odisse", f"{ODISSE}/{slug}", f"odisse/{cat}/metadonnees.json")
            self.telecharge("odisse", f"{ODISSE}/{slug}/exports/csv", f"odisse/{cat}/{cat}_france_original.csv")
        # Jeu complémentaire de laboratoire VRS/grippe/Covid : découverte via catalogue.
        base = "https://odisse.santepubliquefrance.fr/api/explore/v2.1/catalog/datasets"
        candidats = []
        offset = 0
        while offset < 1000:
            catalogue = self.api_json("odisse", base + f"?limit=100&offset={offset}",
                                      f"odisse/catalogue_{offset:04d}.json")
            if not isinstance(catalogue, dict):
                break
            resultats = catalogue.get("results", [])
            for ds in resultats:
                meta = ds.get("metas", {}).get("default", {})
                titre = normalise(str(meta.get("title", "")))
                if "virologie" in titre and ("ira" in titre or "renal" in titre):
                    dsid = ds.get("dataset_id")
                    if dsid:
                        candidats.append(dsid)
            if not resultats or len(resultats) < 100:
                break
            offset += 100
        for dsid in dict.fromkeys(candidats):
            self.api_json("odisse", f"{ODISSE}/{dsid}", f"odisse/virologie/{chemin_sur(dsid)}_metadonnees.json")
            self.telecharge("odisse", f"{ODISSE}/{dsid}/exports/csv", f"odisse/virologie/{chemin_sur(dsid)}.csv")
        # Les indicateurs bronchiolite sont un proxy clinique, pas une mesure VRS virologique.

    def sauvegarde_journal(self):
        out = self.projet / "data" / "raw" / "etat_collecte.json"
        contenu = {"date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "telecharges": self.nb_ok, "deja_presents": self.nb_exist, "erreurs": self.nb_err,
                   "fichiers": self.resultats}
        out.write_text(json.dumps(contenu, indent=2, ensure_ascii=False), encoding="utf-8")
        return out


def main():
    parser = argparse.ArgumentParser(description="Télécharge et conserve les fichiers BRUTS pour PharmaSupply AI")
    parser.add_argument("--source", choices=["toutes", "sentinelles", "calendriers", "pollens", "meteo", "odisse"], default="toutes")
    parser.add_argument("--projet", default=".", help="Dossier racine PharmaSupply_AI (défaut: dossier courant)")
    parser.add_argument("--departement-meteo", default=None, help="Test facultatif : un département (ex. 75) ; absent=tous les départements de métropole")
    parser.add_argument("--forcer", action="store_true", help="Retélécharger les fichiers déjà présents")
    args = parser.parse_args()
    projet = Path(args.projet).expanduser().resolve()
    if not (projet / "data").exists():
        print(f"ERREUR : le dossier {projet} ne contient pas de dossier data. Lance le script à la racine du projet ou utilise --projet.", file=sys.stderr)
        return 2
    collector = Collecteur(projet, args.forcer)
    actions = {"sentinelles": collector.sentinelles,
               "calendriers": collector.calendriers,
               "pollens": collector.pollens,
               "odisse": collector.odisse,
               "meteo": lambda: collector.meteo(args.departement_meteo)}
    try:
        for source in actions if args.source == "toutes" else (args.source,):
            print(f"\n===== SOURCE {source.upper()} =====", flush=True)
            try:
                actions[source]()
            except Exception as e:
                collector.journal("erreur", source, "exception", "", erreur=f"{type(e).__name__}: {e}")
            finally:
                collector.sauvegarde_journal()
    except KeyboardInterrupt:
        print("Interruption : les fichiers complets déjà téléchargés sont conservés.")
        collector.sauvegarde_journal()
        return 130
    print(f"\nTerminé : {collector.nb_ok} téléchargements nouveaux, {collector.nb_exist} existants, {collector.nb_err} erreurs")
    print("Journal :", collector.sauvegarde_journal())
    return 0 if collector.nb_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
