"""Collecter les quotidiens Météo-France et publier les mois conformes à la V1."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.ingestion.meteo_actualisee import update_weather
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
a=p.parse_args();r=update_weather(a.root)
print(json.dumps({k:v for k,v in r.items() if k not in ['sources','catalogue']},ensure_ascii=False,indent=2))
raise SystemExit(0 if r['statut'].startswith('compatible') else 2)
