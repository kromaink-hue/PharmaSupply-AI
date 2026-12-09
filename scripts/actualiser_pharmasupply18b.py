"""Actualiser le snapshot qualifié puis demander le job V1 idempotent aux seize classes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.pharmademand.automatisation18b import update
from pharmasupply.application.client import ApiClient
from pharmasupply.ingestion.public_archive import atomic_json,utcnow
from pharmasupply.referentiels.atc3 import NOMS


def execute(root,run,inference=True):
    root,run=Path(root).resolve(),Path(run).resolve()
    state=update(root,run)
    if inference and (run/'automation/current.json').exists():
        try:
            client=ApiClient(root,url='http://127.0.0.1:8018',key=(run/'state/api.key').read_text().strip())
            job_id=client.previsions_actuelles(list(NOMS))
            job=client.wait(job_id)
            atomic_json(run/'automation/last_inference_check.json',{'checked_at':utcnow(),'job_id':job_id,
                'status':job['statut'],'error':job.get('erreur')})
            state['forecast_job']=job_id;state['forecast_status']=job['statut']
        except Exception as error:
            atomic_json(run/'automation/last_inference_check.json',{'checked_at':utcnow(),'status':'unreachable','error':str(error)})
            state['forecast_status']='API inaccessible ; snapshot conservé, reprise au prochain passage'
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--sans-inference',action='store_true')
    args=parser.parse_args()
    result=execute(args.root,args.run,not args.sans_inference)
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},ensure_ascii=False,indent=2))
    raise SystemExit(2 if result['status']=='failed' else 0)
