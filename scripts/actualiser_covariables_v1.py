"""Actualiser les sources compatibles puis inférer une seule classe, sans entraîner."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pharmasupply.pharmademand.covariables_actualisees import execute, now

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, required=True, help='Projet local contenant les actifs V1 privés')
parser.add_argument('--sortie', type=Path)
parser.add_argument('--classe', default='R06A')
args = parser.parse_args()
output = args.sortie or args.root / 'data/processed/covariables_actualisees_v1' / now().strftime('%Y%m%dT%H%M%SZ')
report = execute(args.root, output, args.classe)
print(json.dumps({k: report[k] for k in ['statut', 'sortie', 'erreur', 'previsions', 'manques_contexte'] if k in report}, ensure_ascii=False, indent=2))
raise SystemExit(1 if report['statut'] == 'bloque' else 0)
