

# Alimentation mensuelle de V1

# Cellule 1
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys
import pandas as pd
from IPython.display import display
ROOT=Path(os.environ.get('PHARMASUPPLY_DATA_ROOT',Path.cwd())).resolve()
if ROOT.name=='notebooks': ROOT=ROOT.parent
CODE=Path(os.environ.get('PHARMASUPPLY_CODE_ROOT',ROOT/'tmp/connexion_api_moteur_v1'))
RUN=ROOT/'reports/pharmasupply18b/validation_locale_v1'
GENERATED=RUN/'code_modifiable'
GENERATED.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(CODE/'src'),str(CODE),str(GENERATED)]
os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
FILES=['pyproject.toml', 'config/pharmademand/geodair_e2_policy18b.json', 'src/pharmasupply/pharmademand/alimentation18b.py', 'src/pharmasupply/pharmademand/sources18b.py', 'src/pharmasupply/pharmademand/automatisation18b.py', 'src/pharmasupply/pharmademand/diagnostics18b.py', 'scripts/actualiser_pharmasupply18b.py', 'scripts/actualiser_meteo_pollen.py', 'scripts/raccorder_tache_pharmasupply18b.ps1', 'app/pharmasupply18b.py', 'deploy/pharmasupply18b/Dockerfile', 'deploy/pharmasupply18b/compose.yaml', 'tests/test_pharmasupply18b_reel.py', 'tests/test_automatisation18b.py', 'tests/test_geodair_tolerance18b.py']
for number,relative in enumerate(FILES):
    file=GENERATED/relative;file.parent.mkdir(parents=True,exist_ok=True)
    globals()['FILE_'+str(number)]=str(file)

# Réutilisation des fichiers applicatifs existants.
for relative in FILES:
    shutil.copy2(CODE / relative, GENERATED / relative)

## Contrat V1 réutilisé

# Cellule 2
from pharmasupply.pharmademand.donnees_moteur import EngineConfig
config=EngineConfig.load(ROOT)
display(pd.DataFrame([{'Modèle':config.values['model_id'],'Adaptateur':config.values['adapter_version'],'Fenêtre':config.values['context_length'],'Classes':len(config.values['atc3'])}]))
display(pd.DataFrame({'Covariables':config.values['covariates']}))

### Image Docker et actifs privés

# Cellule 6
shutil.copy2(CODE/'uv.lock',GENERATED/'uv.lock')
checked=subprocess.run(['uv','lock','--check','--offline','--project',str(GENERATED),'--python',sys.executable,'--no-python-downloads'],capture_output=True,text=True,encoding='utf-8')
checked.check_returncode()
print('uv.lock vérifié ; environnement fonctionnel non modifié.')
import tomllib
locked=tomllib.loads((GENERATED/'uv.lock').read_text(encoding='utf-8'))
versions={p['name']:p['version'] for p in locked['package']}
display(pd.DataFrame([{'Paquet':name,'Version verrouillée':versions[name]} for name in ['torch','chronos-forecasting','fastapi','transformers','peft','pandas','numpy']]))

## Collecte indépendante de l’interface

# Cellule 7
import pharmasupply.pharmademand as package
package.__path__.insert(0,str(GENERATED/'src/pharmasupply/pharmademand'))
from scripts.actualiser_pharmasupply18b import execute as actualiser
from pharmasupply.ingestion.public_archive import digest
from pharmasupply.application.client import ApiClient
before=digest(RUN/'automation/current.json')
first=actualiser(ROOT,RUN); second=actualiser(ROOT,RUN)
display(pd.DataFrame([{'Collecte':second['status'],'Même snapshot':before==digest(RUN/'automation/current.json'),'Même job':first.get('forecast_job')==second.get('forecast_job'),'Prévisions':second.get('forecast_status')}]))
client=ApiClient(ROOT,url='http://127.0.0.1:8018',key=(RUN/'state/api.key').read_text().strip())
state=client.request('GET','/v1/alimentation')
display(pd.DataFrame([{'Source':name,**value} for name,value in state['sources'].items()]))
for message in state.get('alerts',[]): print('Alerte :',message)

# Cellule 8
from pharmasupply.pharmademand.diagnostics18b import geodair
diagnostic=geodair(ROOT,RUN/'automation/diagnostic_geodair.json')
display(pd.DataFrame([{k:v for k,v in diagnostic.items() if not isinstance(v,(list,dict))}]))
display(pd.DataFrame(diagnostic['mensuels_v1_et_E2']))

# Cellule 9
state=client.request('GET','/v1/alimentation')
result=client.result(state['forecasts']['job_id'])
forecasts=pd.DataFrame(result['previsions'])
display(forecasts.pivot(index='atc3',columns='horizon',values='prevision_boites'))
display(forecasts.loc[forecasts.atc3.eq('R06A'),['date_reference','mois_cible','horizon','prevision_boites','p10','p90','adaptateur_version']])
from app.charts import forecast_figure
history=pd.DataFrame(result['historique']);history['periode']=pd.to_datetime(history.periode)
display(forecast_figure(forecasts,history,'R06A'))

### Services Docker

# Cellule 10
BUILD=RUN/'contexte_docker_modifiable'
for name in ['src','config','app']:
    shutil.copytree(CODE/name,BUILD/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.key','secrets.toml','.env'))
for relative in FILES:
    target=BUILD/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(GENERATED/relative,target)
shutil.copy2(GENERATED/'uv.lock',BUILD/'uv.lock')
env=dict(os.environ,PHARMASUPPLY_18B_DATA=str(ROOT),PHARMASUPPLY_18B_RUN=str(RUN),PHARMASUPPLY_18B_HF_CACHE=str(Path.home()/'.cache/huggingface'))
compose=['docker','compose','--project-directory',str(BUILD),'-f',str(BUILD/'deploy/pharmasupply18b/compose.yaml')]
build=subprocess.run(['docker','build','-t','pharmasupply-ai18b:local','-f',str(BUILD/'deploy/pharmasupply18b/Dockerfile'),str(BUILD)],env=env,capture_output=True,text=True,encoding='utf-8')
(RUN/'automation/docker_modifiable.log').write_text(build.stdout+build.stderr,encoding='utf-8');build.check_returncode()
started=subprocess.run(compose+['up','-d','--wait'],env=env,capture_output=True,text=True,encoding='utf-8');started.check_returncode()
container=subprocess.check_output(compose+['ps','-q','api'],env=env,text=True).strip()
inspection=json.loads(subprocess.check_output(['docker','inspect',container],text=True))[0]
(RUN/'docker_pharmasupply_api.json').write_text(json.dumps({k:inspection[k] for k in ['Id','Image','Mounts']},indent=2),encoding='utf-8')
print('PharmaSupply AI : http://127.0.0.1:8518 — FastAPI : http://127.0.0.1:8018/docs')

## Tests ciblés et invariants

# Cellule 11
test_env=dict(env,PYTHONPATH=os.pathsep.join([str(CODE/'src'),str(CODE)]),UV_PROJECT_ENVIRONMENT=sys.prefix)
tests=subprocess.run(['uv','run','--project',str(CODE),'--frozen','--no-sync','python','-m','pytest','-c',str(CODE/'pyproject.toml'),'--rootdir',str(CODE),str(GENERATED/'tests/test_pharmasupply18b_reel.py'),str(GENERATED/'tests/test_automatisation18b.py'),str(GENERATED/'tests/test_geodair_tolerance18b.py'),'-q','--tb=short'],cwd=CODE,env=test_env,capture_output=True,text=True,encoding='utf-8')
(RUN/'automation/tests_presentation.log').write_text(tests.stdout+tests.stderr,encoding='utf-8');print(tests.stdout);tests.check_returncode()
ui_code="import json; from streamlit.testing.v1 import AppTest; at=AppTest.from_file('/workspace/app/pharmasupply18b.py',default_timeout=45).run(); print(json.dumps({'exceptions':len(at.exception),'tables':len(at.dataframe),'graphiques':len(at.get('plotly_chart'))})); assert not at.exception and len(at.get('plotly_chart'))>=1"
ui=subprocess.run(['docker','exec','pharmasupply-ai18b-interface-1','python','-c',ui_code],capture_output=True,text=True,encoding='utf-8');ui.check_returncode();print(ui.stdout)
protected=json.loads((RUN/'protected.json').read_text())
intact=all(digest(ROOT/name)==value for name,value in protected.items())
display(pd.DataFrame([{'V1 et poids intacts':intact,'Tests réussis':tests.returncode==0,'Interface AppTest':ui.returncode==0,'Classes':int(forecasts.atc3.nunique()),'Prévisions':len(forecasts)}]))
