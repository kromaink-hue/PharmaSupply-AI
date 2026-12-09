"""Collecte quotidienne autonome ; aucune inférence ni modification des poids."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.ingestion.meteo_actualisee import update_weather
from pharmasupply.ingestion.pollen_actualise import update_pollen
from pharmasupply.ingestion.geodair_actualise import update_pollution
from pharmasupply.ingestion.public_archive import atomic_json,utcnow

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--pharmasupply-run',type=Path,help='Après les collectes existantes, publier le snapshot mensuel et vérifier les prévisions V1')
args=parser.parse_args()
report={'cree_le':utcnow(),'inference_executee':False,'sources':{}}
for name,collect in [('meteo',update_weather),('pollution',update_pollution),('pollen',update_pollen)]:
    try:
        result=collect(args.root)
        report['sources'][name]={k:result[k] for k in ['statut','erreur','motif','raccordement_autorise','mois_actualises','dernier_mois','dernier_mois_accepte','dernier_fichier','dernier_mois_candidat','lignes_mensuelles'] if k in result}
    except Exception as e:
        report['sources'][name]={'statut':'erreur','erreur':type(e).__name__+': '+str(e)}
ok=(report['sources']['meteo']['statut'].startswith('compatible')
    and report['sources']['pollution']['statut'] in ['compatible','compatible_sous_tolerance','partiel_e2_incompatible']
    and report['sources']['pollen']['statut']=='termine')
report['statut']=('termine_raccordement_pollution_partiel' if ok and report['sources']['pollution']['statut']!='compatible'
                  else 'termine' if ok else 'collecte_partielle')
atomic_json(args.root/'data/processed/collecte_meteo_pollen/dernier_passage.json',report)
if args.pharmasupply_run:
    from actualiser_pharmasupply18b import execute
    report['pharmasupply18b']=execute(args.root,args.pharmasupply_run)
    ok=ok and report['pharmasupply18b']['status']!='failed' and report['pharmasupply18b'].get('forecast_status')=='termine'
    atomic_json(args.root/'data/processed/collecte_meteo_pollen/dernier_passage.json',report)
print(json.dumps(report,ensure_ascii=False,indent=2))
raise SystemExit(0 if ok else 2)
