"""Lancer une prévision mensuelle Chronos V1 depuis la racine du projet."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.pharmademand.donnees_moteur import ConfigurationError, DataAvailabilityError
from pharmasupply.pharmademand.moteur import PharmaDemandEngine


def main():
    parser = argparse.ArgumentParser(description="PharmaDemand AI — Chronos-2 Small + LoRA V1")
    parser.add_argument("--origine", help="Mois clos AAAA-MM")
    parser.add_argument("--classes", nargs="+", help="Sous-ensemble des 16 ATC3 ; toutes par défaut")
    parser.add_argument("--horizons", nargs="+", type=int, choices=[1, 3, 6], help="1 3 6 par défaut")
    parser.add_argument("--config", type=Path, help="Configuration versionnée, sinon config/pharmademand/actif.json")
    parser.add_argument("--sortie", type=Path, help="Dossier vide ; lot horodaté par défaut")
    parser.add_argument("--couverture", action="store_true", help="Afficher les origines compatibles sans charger Chronos")
    args = parser.parse_args()
    try:
        engine = PharmaDemandEngine(ROOT, args.config)
        if args.couverture:
            print(json.dumps(engine.available_origins(args.classes, args.horizons), ensure_ascii=False, indent=2))
            return
        if args.origine is None:
            parser.error("--origine est nécessaire pour produire une prévision")
        resultat = engine.forecast(args.origine, args.classes, args.horizons)
        if args.sortie is None:
            import pandas as pd
            sortie = ROOT / "data/processed" / ("pharmademand_v1_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
        else:
            sortie = args.sortie if args.sortie.is_absolute() else ROOT / args.sortie
        chemin = resultat.export(sortie)
        colonnes = ["atc3", "mois_cible", "horizon", "prevision_boites", "p10", "p90", "prevision_naive", "statut_inference"]
        print(resultat.forecasts[colonnes].head(6).round(2).to_string(index=False))
        print("Statuts :", resultat.provenance["effectifs_statuts"])
        if resultat.provenance["erreur_modele"]:
            print("Repli saisonnier :", resultat.provenance["erreur_modele"])
        print("Résultats :", chemin)
    except (ConfigurationError, DataAvailabilityError, FileNotFoundError, FileExistsError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
