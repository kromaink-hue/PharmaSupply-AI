"""Contrats réutilisables entre les deux modules, sans troisième module."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from pharmasupply.application.jobs import lire
from pharmasupply.pharmademand.actualisation import FOLDER, PROTOCOL, echeances
from pharmasupply.pharmademand.donnees_moteur import EngineConfig
from pharmasupply.referentiels.atc3 import NOMS, SUJETS
from pharmasupply.referentiels.bdpm import POINTER, contexte


def empreinte_sources(root, previsions_seules=False):
    root = Path(root)
    config = EngineConfig.load(root)
    from pharmasupply.pharmademand.automatisation18b import active_folder, read_optional, current_signature
    auto=active_folder()
    if previsions_seules and auto:
        pointer=read_optional(auto/'current.json')
        return current_signature(pointer) if pointer else 'snapshot_indisponible'
    paths = [config.path("data_path"), config.path("calendar_path")]
    if os.environ.get('PHARMASUPPLY_MONTHLY_SNAPSHOT'):
        paths.append(Path(os.environ['PHARMASUPPLY_MONTHLY_SNAPSHOT']))
    if not previsions_seules:
        paths += [root / "data/metadata/pharmasentinel_veille23_courant.json", root / POINTER]
    values = [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.exists()]
    return hashlib.sha256(json.dumps([PROTOCOL, config.file_sha256, values], sort_keys=True).encode()).hexdigest()


def actualite(root, classes=None, reference=None):
    root = Path(root)
    selected = list(classes or NOMS)
    if not selected or not set(selected) <= set(NOMS):
        raise ValueError("Classe ATC3 inconnue.")
    return {**echeances(reference), "classes": [{"atc3": code, "nom_fr": NOMS[code]} for code in selected],
            "empreinte_sources": empreinte_sources(root), "empreinte_previsions": empreinte_sources(root, True),
            "modele": "Chronos-2 Small + LoRA V1"}


def question_classe(code, root=None):
    if code not in NOMS:
        raise ValueError("Classe ATC3 inconnue.")
    if root:
        from pharmasupply.application.services import publications
        urls = set(publications(root).url_officielle)
        alerts = contexte(root, code)["alertes"]
        linked = [a for a in alerts if a["url"] in urls and a["statut"] in {"rupture_confirmee", "tension"}]
        if linked:
            return "Que signale l'ANSM concernant " + linked[0]["medicament"] + " ?"
    return "Que signalent les publications concernant " + NOMS[code] + " : " + SUJETS[code] + " ?"


def synthese(code, result, documentaire, official, reference):
    """Une synthèse RAG ne décide jamais du statut de disponibilité d'un médicament."""
    rows = [r for r in result.get("previsions", []) if r["atc3"] == code]
    expected = {r["horizon"]: r["mois_cible"] for r in echeances(reference)["echeances"]}
    if any(r.get("date_reference") != reference or r["mois_cible"] != expected[r["horizon"]] for r in rows):
        rows = []  # Ne jamais réétiqueter une prévision historique comme une prévision actuelle.
    history = pd.DataFrame(result.get("historique", []))
    evolutions = []
    for row in rows:
        target = pd.Period(row["mois_cible"], freq="M") - 12
        value = None
        if not history.empty:
            candidates = history.loc[history.atc3.eq(code) & pd.to_datetime(history.periode).dt.to_period("M").eq(target)]
            if not candidates.empty and candidates.nombre_boites.iloc[0] > 0:
                value = (row["prevision_boites"] / float(candidates.nombre_boites.iloc[0]) - 1) * 100
        evolutions.append({"horizon": row["horizon"], "mois_cible": row["mois_cible"], "reference_observee": str(target), "variation_pct": value})
    alerts = official.get("alertes", [])
    active = [a for a in alerts if a["statut"] in {"rupture_confirmee", "tension", "risque_rupture", "arret_commercialisation"}]
    ruptures = [a for a in active if a["statut"] == "rupture_confirmee"]
    tensions = [a for a in active if a["statut"] == "tension"]
    rising = any(x["variation_pct"] is not None and x["variation_pct"] > 0 for x in evolutions)
    date_file = official.get("date_fichier")
    age = (pd.Timestamp(reference) - pd.Timestamp(date_file)).days if date_file else None
    fresh = age is not None and 0 <= age <= 7
    if fresh and (ruptures or (tensions and rising)):
        level = "élevée"
        reason = "Rupture documentée pour au moins une spécialité, ou tension documentée associée à une hausse prévue."
    elif fresh and active:
        level = "modérée"
        reason = "Signal officiel de disponibilité concernant au moins une spécialité."
    elif len(rows) != 3 or not fresh or not official.get("couverture_complete"):
        level = "indéterminée"
        reason = "Prévision, fraîcheur des sources ou couverture des associations médicament–ATC insuffisante."
    elif rising:
        level = "modérée"
        reason = "Hausse de demande prévue, sans preuve de rupture."
    else:
        level = "faible"
        reason = "Pas de hausse sur les points comparables ni de signal actif dans le périmètre vérifié."
    h3 = next((e for e in evolutions if e["horizon"] == 3 and e["variation_pct"] is not None), None)
    if h3:
        v = h3["variation_pct"]
        forecast_text = f"La consommation nationale prévue à trois mois est {'en hausse de' if v > 0 else 'en baisse de'} {abs(v):.1f} % par rapport au même mois observé de l'année précédente."
    elif rows:
        forecast_text = "Les prévisions Chronos LoRA sont disponibles ; la comparaison annuelle à trois mois manque."
    else:
        forecast_text = "Les prévisions actuelles ne sont pas encore disponibles."
    if ruptures and fresh:
        signal = f"Une rupture est officiellement documentée pour {len(set(a['cis'] for a in ruptures))} spécialité(s) de cette classe. Cela ne signifie pas que toute la classe est en rupture."
    elif tensions and fresh:
        signal = "Une tension est documentée pour un ou plusieurs médicaments de cette classe ; elle ne constitue pas une rupture confirmée."
    elif active and fresh:
        signal = "Un signal de disponibilité est documenté pour une spécialité de cette classe."
    elif not fresh:
        signal = "Les données de disponibilité doivent être actualisées avant de conclure."
    else:
        signal = "Aucune alerte active identifiée pour cette classe dans les données classées ; cette absence ne prouve pas une disponibilité générale."
    actions = ["Vérifier le stock et les ventes récentes des médicaments concernés dans l'officine."]
    if active:
        actions += ["Consulter la fiche ANSM et les disponibilités fournisseurs.", "Anticiper les besoins locaux et envisager un réapprovisionnement si la couverture est insuffisante."]
    elif rising:
        actions += ["Comparer la hausse nationale prévue aux besoins locaux et aux commandes en cours.", "Envisager un réapprovisionnement si la couverture locale est insuffisante."]
    else:
        actions += ["Maintenir le suivi des disponibilités fournisseurs et des alertes officielles."]
    if level == "indéterminée":
        actions.append("Compléter les informations manquantes avant toute décision d'approvisionnement.")
    return {"atc3": code, "nom_fr": NOMS[code], "date_reference": reference, "previsions": rows,
        "evolutions": evolutions, "alertes": alerts, "sources": [{"organisme": a["organisme"], "url": a["url"], "preuve_atc": a["preuve_atc"]} for a in alerts],
        "vigilance": level, "regle_vigilance": reason, "conclusion": forecast_text + " " + signal,
        "recommandations": actions, "signal_officiel": signal, "couverture": official,
        "synthese_documentaire": documentaire,
        "limites": "Projection nationale indicative ; aucune quantité d'achat sans données de l'officine. Le RAG ne certifie pas un statut de rupture."}
