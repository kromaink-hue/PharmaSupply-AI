"""Formats et lectures descriptives pour l'interface, sans modifier les moteurs."""

import json
import math
from pathlib import Path

import pandas as pd

MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)


def mois(value, court=False):
    if value is None or pd.isna(value):
        return "Date non renseignée"
    date = pd.Timestamp(value)
    label = MONTHS[date.month - 1]
    return f"{label[:3] if court else label} {date.year}"


def nombre(value):
    if value is None or not math.isfinite(float(value)):
        return "Non disponible"
    return f"{float(value):,.0f}".replace(",", "\u202f")


def tendance(prevision, historique, atc3, cible):
    """Comparaison d'affichage au même mois de l'an passé ; aucun score de rupture."""
    reference_month = pd.Timestamp(cible).to_period("M") - 12
    selected = historique.loc[historique.atc3.eq(atc3)].copy()
    selected = selected.loc[pd.to_datetime(selected.periode).dt.to_period("M").eq(reference_month)]
    if selected.empty or pd.isna(prevision):
        return {
            "libelle": "Comparaison indisponible",
            "variation": None,
            "sens": "inconnu",
            "reference": str(reference_month),
        }
    reference = selected.nombre_boites.iloc[0]
    if pd.isna(reference) or reference <= 0:
        return {
            "libelle": "Comparaison indisponible",
            "variation": None,
            "sens": "inconnu",
            "reference": str(reference_month),
        }
    variation = (float(prevision) / float(reference) - 1) * 100
    rounded = round(variation, 1)
    rounded = 0.0 if rounded == 0 else rounded
    direction = "hausse" if rounded > 0 else "baisse" if rounded < 0 else "stable"
    label = ("+" if rounded > 0 else "") + f"{rounded:.1f}".replace(".", ",") + " %"
    return {
        "libelle": label + " sur un an",
        "variation": variation,
        "sens": direction,
        "reference": str(reference_month),
    }


def dernier_job_enregistre(root, classes, origine):
    """Repère un résultat existant ; son contenu sera toujours relu par l'API."""
    candidates = []
    for path in (Path(root) / "data/processed/application24/jobs").glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8-sig"))
            params = job.get("parametres", {})
            if (
                job.get("service") == "demand"
                and job.get("statut") == "termine"
                and not job.get("resultat", {}).get("repli")
                and params.get("origine") == origine
                and set(classes) <= set(params.get("classes", []))
                and {1, 3, 6} <= set(params.get("horizons", []))
            ):
                candidates.append(job)
        except (OSError, ValueError, TypeError):
            continue
    return max(candidates, key=lambda r: r["creation"])["id"] if candidates else None
