"""Lecture des références du notebook 10, sans recalcul ni écriture des exports.

La préparation initiale conserve ses paramètres et ses fichiers. Le notebook
pédagogique les réutilise pour expliquer les transformations et reconstruire
une fenêtre d'exemple. Les chemins et le manifeste restent gérés ici.
"""

import json
from pathlib import Path

import joblib


def charger_preparation10(racine: Path) -> dict:
    """Retrouver le lot préparé et la version 09 qui a réellement servi d'entrée.

    Les objets sklearn proviennent du lot local produit par le projet. Les
    recharger évite de réajuster les paramètres ou de créer un second lot.
    La référence 09 est celle du manifeste du lot 10, même si le pointeur
    courant de consolidation change ultérieurement.
    """
    pointeur = racine / "data/metadata/preparation_modeles_export_courant.json"
    reference = json.loads(pointeur.read_text(encoding="utf-8"))
    dossier = racine / reference["dossier"]
    manifeste = json.loads((dossier / "manifeste_preparation.json").read_text(encoding="utf-8"))
    parametres = json.loads((dossier / "parametres_preparation.json").read_text(encoding="utf-8"))
    return {
        "dossier": dossier,
        "source09": racine / manifeste["reference09"]["dossier"],
        "parametres": parametres,
        "pretraitements": joblib.load(dossier / "pretraitements.joblib"),
    }
