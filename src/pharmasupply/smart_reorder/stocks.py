"""Import et calculs en mémoire uniquement : aucun accès réseau, disque ou modèle."""

import csv
import io
import math
import os
import re
import unicodedata
import zipfile
from copy import deepcopy
from collections.abc import MutableMapping
from typing import Any
from urllib.parse import urlparse

MAX_OCTETS = 5 * 1024 * 1024
MAX_LIGNES = 10_000
COLONNES = (
    "cip13",
    "nom",
    "stock",
    "ventes_30j",
    "ventes_90j",
    "delai_fournisseur_j",
    "commandes_en_cours",
)
ALIASES = {
    "cip": "cip13",
    "code_cip13": "cip13",
    "code_cip": "cip13",
    "medicament": "nom",
    "nom_medicament": "nom",
    "nom_du_medicament": "nom",
    "stock_actuel": "stock",
    "stock_disponible": "stock",
    "ventes_30_jours": "ventes_30j",
    "ventes_sur_30_jours": "ventes_30j",
    "ventes_30": "ventes_30j",
    "ventes_90_jours": "ventes_90j",
    "ventes_sur_90_jours": "ventes_90j",
    "ventes_90": "ventes_90j",
    "delai_fournisseur": "delai_fournisseur_j",
    "delai_fournisseur_jours": "delai_fournisseur_j",
    "delai_fournisseur_en_jours": "delai_fournisseur_j",
    "commandes": "commandes_en_cours",
}
ACTIFS = {"rupture_confirmee", "tension", "risque_rupture", "arret_commercialisation"}


def autorise() -> bool:
    """Démonstration publique fictive, ou installation locale explicitement activée."""
    if os.environ.get("PHARMASUPPLY_DEPLOYMENT", "").lower() == "public":
        return True
    url = urlparse(os.environ.get("PHARMASUPPLY_API_URL", "http://127.0.0.1:8000"))
    return (
        os.environ.get("PHARMASUPPLY_OFFICINE_LOCAL") == "1"
        and url.scheme in {"http", "https"}
        and url.hostname in {"127.0.0.1", "localhost", "::1", "api"}
        and not url.username
        and not url.password
    )


def _titre(value: object) -> str:
    value = (
        unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().lower()
    )
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return ALIASES.get(value, value)


def _excel(contenu: bytes) -> list[list[Any]]:
    try:
        with zipfile.ZipFile(io.BytesIO(contenu)) as archive:
            files = archive.infolist()
            if len(files) > 200 or sum(f.file_size for f in files) > 30 * 1024 * 1024:
                raise ValueError("Classeur trop volumineux après décompression.")
            for info in files:
                if any(
                    x in info.filename.lower()
                    for x in ("vbaproject", "externallinks/", "embeddings/")
                ):
                    raise ValueError(
                        "Les macros, liens externes et objets incorporés sont refusés."
                    )
                if info.filename.endswith(".xml"):
                    xml = archive.read(info).upper()
                    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
                        raise ValueError("Contenu XML non autorisé.")
        from openpyxl import load_workbook

        workbook = load_workbook(
            io.BytesIO(contenu), read_only=True, data_only=False, keep_links=False
        )
        try:
            if len(workbook.worksheets) != 1:
                raise ValueError("Utilisez un classeur avec une seule feuille de stocks.")
            sheet = workbook.worksheets[0]
            if (sheet.max_row or 0) > MAX_LIGNES + 1:
                raise ValueError("Limite : 10 000 médicaments.")
            result = []
            for row in sheet.iter_rows():
                if len(result) > MAX_LIGNES:
                    raise ValueError("Classeur trop volumineux.")
                values = []
                for cell in row:
                    if cell.data_type in {"f", "e"}:
                        raise ValueError(
                            "Remplacez les formules et erreurs Excel par leurs valeurs."
                        )
                    value = cell.value
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        and value == int(value)
                    ):
                        value = str(int(value))
                    values.append("" if value is None else str(value))
                result.append(values)
            return result
        finally:
            workbook.close()
    except (zipfile.BadZipFile, KeyError, OSError) as error:
        raise ValueError("Classeur Excel illisible ou invalide.") from error


def importer(contenu: bytes, nom_fichier: str) -> list[dict[str, Any]]:
    """Validation atomique ; données facultatives absentes conservées à None."""
    if not contenu or len(contenu) > MAX_OCTETS:
        raise ValueError("Choisissez un fichier non vide de 5 Mo maximum.")
    extension = str(nom_fichier).rsplit(".", 1)[-1].lower()
    if extension == "xlsx":
        rows = _excel(contenu)
    elif extension == "csv":
        try:
            text = contenu.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = contenu.decode("cp1252")
        try:
            dialect = csv.Sniffer().sniff(text[:8192], delimiters=";,\t")
            reader = csv.reader(io.StringIO(text), dialect, strict=True)
            rows = []
            for row in reader:
                if len(rows) > MAX_LIGNES:
                    raise ValueError("Limite de 10 000 médicaments dépassée.")
                rows.append(row)
        except csv.Error as error:
            raise ValueError(
                "CSV illisible : utilisez un séparateur point-virgule, virgule ou tabulation."
            ) from error
    else:
        raise ValueError("Formats acceptés : CSV et Excel .xlsx sans macros.")
    if not rows:
        raise ValueError("Le fichier est vide.")
    headers = [_titre(x) for x in rows[0]]
    recognised = [h for h in headers if h in COLONNES]
    if len(recognised) != len(set(recognised)):
        raise ValueError(
            "Colonnes d'analyse répétées : utilisez une seule colonne par champ reconnu."
        )
    if not {"cip13", "stock"} <= set(headers):
        raise ValueError("Les colonnes cip13 et stock sont obligatoires.")
    output, seen = [], set()
    for numero, values in enumerate(rows[1:], 2):
        if not any(str(v).strip() for v in values):
            continue
        if len(values) != len(headers):
            raise ValueError(f"Ligne {numero} : nombre de colonnes incorrect.")
        # Les colonnes supplémentaires ne rejoignent jamais les lignes de session.
        source = {k: v for k, v in zip(headers, values) if k in COLONNES}
        row = {key: None for key in COLONNES}
        cip = str(source["cip13"]).strip()
        if (
            not re.fullmatch(r"\d{13}", cip)
            or sum(int(x) * (1 if i % 2 == 0 else 3) for i, x in enumerate(cip)) % 10
        ):
            raise ValueError(
                f"Ligne {numero} : CIP13 invalide (13 chiffres et clé de contrôle attendus)."
            )
        if cip in seen:
            raise ValueError(
                f"Ligne {numero} : CIP13 en doublon ; consolidez cette présentation avant l'import."
            )
        seen.add(cip)
        row["cip13"] = cip
        row["nom"] = str(source.get("nom", "")).strip() or None
        if row["nom"] and len(row["nom"]) > 300:
            raise ValueError(f"Ligne {numero} : nom trop long.")
        for key in COLONNES[2:]:
            value = str(source.get(key, "")).strip()
            if not value:
                if key == "stock":
                    raise ValueError(f"Ligne {numero} : stock obligatoire.")
                continue
            try:
                number = float(value.replace("\u00a0", "").replace(" ", "").replace(",", "."))
            except ValueError:
                raise ValueError(
                    f"Ligne {numero} : valeur numérique attendue pour {key}."
                ) from None
            if not math.isfinite(number) or not 0 <= number <= 1_000_000_000:
                raise ValueError(
                    f"Ligne {numero} : valeur négative, non finie ou excessive pour {key}."
                )
            row[key] = number
        output.append(row)
    if not output:
        raise ValueError("Aucun médicament à importer.")
    return output


def analyser(
    lignes: list[dict[str, Any]], referentiel: dict[str, Any], national: dict[str, Any]
) -> list[dict[str, Any]]:
    """Jointures exactes uniquement ; les tendances nationales restent du contexte."""
    index = {}
    for medicine in referentiel.get("medicaments", []):
        cip = medicine["cip13"]
        if cip in index and index[cip] != medicine:
            raise ValueError("Correspondances officielles ambiguës ; actualisez le référentiel.")
        index[cip] = medicine
    classes = {r["atc3"]: r for r in national.get("lignes", [])}
    alerts_by_cis = {}
    for alert in referentiel.get("alertes", []):
        alerts_by_cis.setdefault(alert.get("cis"), []).append(alert)
    result = []
    for source in lignes:
        row = deepcopy(source)
        medicine = index.get(row["cip13"], {})
        row.update(
            {
                "cis": medicine.get("cis"),
                "atc3": medicine.get("atc3"),
                "nom_officiel": medicine.get("nom"),
                "preuve_atc": medicine.get("preuve_atc"),
            }
        )
        window = (
            30 if row["ventes_30j"] is not None else 90 if row["ventes_90j"] is not None else None
        )
        daily = row[f"ventes_{window}j"] / window if window else None
        coverage = row["stock"] / daily if daily is not None and daily > 0 else None
        lead = row["delai_fournisseur_j"]
        insufficient = coverage < lead if coverage is not None and lead is not None else None
        alerts = []
        for alert in alerts_by_cis.get(medicine.get("cis"), []):
            url = urlparse(alert.get("url", ""))
            if (
                not medicine.get("cis")
                or alert.get("cis") != medicine["cis"]
                or (alert.get("cip13") and alert["cip13"] != row["cip13"])
                or url.scheme != "https"
                or url.hostname != "ansm.sante.fr"
            ):
                continue
            alerts.append(deepcopy(alert))
        active = {a["statut"] for a in alerts} & ACTIFS
        if insufficient or active & {"rupture_confirmee", "arret_commercialisation"}:
            vigilance = "élevée"
        elif active or (coverage is not None and lead is not None and coverage == lead):
            vigilance = "modérée"
        elif insufficient is None or not medicine.get("atc3"):
            vigilance = "indéterminée"
        else:
            vigilance = "faible"
        if daily is None:
            etat = "Ventes manquantes"
        elif daily == 0:
            etat = "Aucune vente déclarée"
        elif lead is None:
            etat = "Délai fournisseur manquant"
        else:
            etat = (
                "Stock insuffisant pour le délai" if insufficient else "Délai couvert par le stock"
            )
        actions = []
        if insufficient:
            actions.append(
                "Vérifier le stock utilisable et les disponibilités fournisseur ; envisager un réapprovisionnement après vérification des commandes."
            )
        elif insufficient is False:
            actions.append(
                "Le stock déclaré couvre le délai renseigné au rythme de vente observé ; surveiller les prochaines sorties."
            )
        else:
            actions.append(
                "Compléter les ventes et le délai fournisseur ; sans rythme positif et délai connu, le besoin de réapprovisionnement reste indéterminé."
            )
        if active:
            actions.append(
                "Consulter les statuts et dates des alertes ANSM de cette spécialité avant toute décision d'approvisionnement."
            )
        if row["commandes_en_cours"] is not None and row["commandes_en_cours"] > 0:
            actions.append(
                "Confirmer les dates et quantités des commandes en cours : sans date de réception, elles ne sont pas intégrées à la couverture disponible."
            )
        if not medicine.get("atc3"):
            actions.append(
                "Association CIP13–ATC3 non établie dans le référentiel disponible : aucun rapprochement par le nom n'est effectué."
            )
        context = classes.get(row["atc3"], {})
        row.update(
            {
                "fenetre_jours": window,
                "consommation_journaliere": daily,
                "couverture_jours": coverage,
                "stock_insuffisant": insufficient,
                "etat_stock": etat,
                "vigilance": vigilance,
                "alertes": alerts,
                "recommandations": actions,
                "previsions_nationales": deepcopy(context.get("previsions", [])),
                "evolutions_nationales": deepcopy(context.get("evolutions", [])),
            }
        )
        result.append(row)
    return result


def oublier_session(state: MutableMapping[str, Any]) -> None:
    """Supprime uniquement les données privées de cette session, jamais celles des autres."""
    for key in list(state):
        if str(key).startswith("officine_") and key != "officine_generation":
            del state[key]
    state["officine_generation"] = state.get("officine_generation", 0) + 1
