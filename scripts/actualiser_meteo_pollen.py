"""Collecte quotidienne autonome ; aucune inférence ni modification des poids."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.ingestion.meteo_actualisee import update_weather
from pharmasupply.ingestion.pollen_actualise import update_pollen
from pharmasupply.ingestion.public_archive import atomic_json,utcnow

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args()
report={'cree_le':utcnow(),'inference_executee':False,'sources':{}}
for name,collect in [('meteo',update_weather),('pollen',update_pollen)]:
    try:
        result=collect(args.root)
        report['sources'][name]={k:result[k] for k in ['statut','erreur','mois_actualises','dernier_mois','lignes_mensuelles'] if k in result}
    except Exception as e:
        report['sources'][name]={'statut':'erreur','erreur':type(e).__name__+': '+str(e)}
atomic_json(args.root/'data/processed/collecte_meteo_pollen/dernier_passage.json',report)
print(json.dumps(report,ensure_ascii=False,indent=2))
ok=(report['sources']['meteo']['statut'].startswith('compatible')
    and report['sources']['pollen']['statut']=='termine')
raise SystemExit(0 if ok else 2)
