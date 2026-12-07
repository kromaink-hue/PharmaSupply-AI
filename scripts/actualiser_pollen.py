"""Archiver automatiquement le WFS Atmo et les CSV RNSA, sans injection Chronos."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.ingestion.pollen_actualise import update_pollen
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
a=p.parse_args();r=update_pollen(a.root)
print(json.dumps({**r,'sources':{k:{x:y for x,y in v.items() if x not in ['snapshots','catalogue','rejets']} for k,v in r['sources'].items()}},ensure_ascii=False,indent=2))
raise SystemExit(0 if r['statut']=='termine' else 2)
