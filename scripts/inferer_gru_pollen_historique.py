"""Préparer, ou explicitement relire, les GRU pollen historiques sans toucher à Chronos."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.pharmademand.pollen_gru_historique import prepare,infer
from pharmasupply.ingestion.public_archive import atomic_json
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True);parser.add_argument('--origine',help='AAAA-MM historique uniquement')
parser.add_argument('--executer',action='store_true',help='Exécuter explicitement les trois inférences historiques ; sinon vérifier seulement')
args=parser.parse_args();report=prepare(args.root,args.origine)
if args.executer:report=infer(args.root,report)
atomic_json(args.root/'data/processed/validation_pollen_v1/gru_historique_prepare.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='cas'},ensure_ascii=False,indent=2))
