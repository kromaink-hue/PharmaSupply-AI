"""Générer et exécuter 18b avec de vraies cellules éditables, sans écraser le moteur existant."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import nbformat
from nbclient import NotebookClient

FILES=[
('pyproject.toml','Déclarer les dépendances avec uv','Les versions du runtime fonctionnel sont conservées. Chronos reste sur son archive Git exacte et PyTorch sur l’index CPU officiel, pour Windows et Linux x86_64.'),
('config/pharmademand/geodair_e2_policy18b.json','Déclarer la tolérance E2','Tolérance opérationnelle explicitement retenue : écart journalier maximal de 0,5 µg/m³ sur le même panel. L’historique V1 et les valeurs E2 ne sont pas réarrondis.'),
('src/pharmasupply/pharmademand/alimentation18b.py','Raccorder les mensuels qualifiés','Lit les lots autorisés, vérifie les empreintes et prépare le moteur en mémoire. Aucun poids ni historique n’est réécrit.'),
('src/pharmasupply/pharmademand/sources18b.py','Cadencer les sources et lire Medic’AM','Réutilise les caches et les connecteurs. La feuille ATC3 total est contrôlée dans le classeur, pas dans son nom. Les liens officiels directs ne contournent pas les vérifications humaines.'),
('src/pharmasupply/pharmademand/automatisation18b.py','Publier les snapshots et invalider le cache','Signe les valeurs qualifiées, publie atomiquement et réutilise le job si ses entrées sont identiques. Les métadonnées seules ne déclenchent pas d’inférence.'),
('src/pharmasupply/pharmademand/diagnostics18b.py','Diagnostiquer Geod’air','Compare les mêmes jours et stations archivés, sans collecte ni injection de candidats incompatibles.'),
('scripts/actualiser_pharmasupply18b.py','Actualiser sans interface','Exécute la préparation puis demande le job V1 à FastAPI. Streamlit n’est pas nécessaire.'),
('scripts/actualiser_meteo_pollen.py','Réutiliser la tâche quotidienne','Appelle les collecteurs existants puis le raccordement V1. Le pollen archivé ne fait pas partie des dix covariables.'),
('scripts/raccorder_tache_pharmasupply18b.ps1','Conserver la planification','Sauvegarde l’action précédente et conserve la tâche existante à 9 h, Europe/Paris.'),
('app/pharmasupply18b.py','Afficher les prévisions et la fraîcheur','Le frontend consulte FastAPI. Les calculs, données qualifiées, alertes et dates restent séparés.'),
('deploy/pharmasupply18b/Dockerfile','Construire sans données ni poids','Réutilise l’image de dépendances et ajoute uniquement le code.'),
('deploy/pharmasupply18b/compose.yaml','Relier les services Docker','Conserve les ports 8018/8518 et les volumes de données, résultats et clés.'),
('tests/test_pharmasupply18b_reel.py','Tester les données et HTTP','Contrôle les résultats réels, les dates, l’authentification, les quantiles et les volumes Docker.'),
('tests/test_automatisation18b.py','Tester les changements et les pannes','Contrôle les signatures, doublons, erreurs et caches dans des copies temporaires, sans prédictions simulées.'),
('tests/test_geodair_tolerance18b.py','Contrôler la tolérance explicite','Accepte la limite demandée, refuse les dépassements, valeurs non finies et changements de panel.')]


def execute(root,run):
    root,run=Path(root),Path(run)
    repo=Path(__file__).resolve().parents[1]
    cells=[]
    def md(s):cells.append(nbformat.v4.new_markdown_cell(s))
    def code(s):cells.append(nbformat.v4.new_code_cell(s))
    md('''# 18b — PharmaSupply AI : moteur V1 alimenté et déploiement MLOps

**PharmaSupply AI est l’application ; Alyra est l’organisme de formation.** Le parcours suit : données → préparation mensuelle → inférence V1 → FastAPI → tests → Docker.

Les implémentations développées pour 18b figurent dans des cellules Jupyter **modifiables et exécutables**. Les cellules `%%writefile` écrivent dans un dossier de génération isolé. Elles n’écrasent ni le moteur historique ni les composants en service. Les modules existants sont importés, pas recopiés.

Les sorties de prévision déjà calculées sont réutilisées. Aucun entraînement, benchmark ou backtesting n’est lancé.''')
    code(f'''from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys
import pandas as pd
from IPython.display import display
ROOT=Path(os.environ.get('PHARMASUPPLY_DATA_ROOT',Path.cwd())).resolve()
if ROOT.name=='notebooks': ROOT=ROOT.parent
CODE=Path(os.environ.get('PHARMASUPPLY_CODE_ROOT',{str(repo)!r}))
RUN=ROOT/'reports/pharmasupply18b/validation_locale_v1'
GENERATED=RUN/'code_modifiable'
GENERATED.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(CODE/'src'),str(CODE),str(GENERATED)]
os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
FILES={ [x[0] for x in FILES]!r}
for number,relative in enumerate(FILES):
    file=GENERATED/relative;file.parent.mkdir(parents=True,exist_ok=True)
    globals()['FILE_'+str(number)]=str(file)
''')
    md('''## 1. Contrat V1 réutilisé

Entrées : configuration et checkpoints existants. Sortie : dix covariables, seize classes, horizons 1/3/6. Les valeurs brutes float32, la normalisation Chronos et le retard Medic’AM de trois mois restent inchangés.''')
    code('''from pharmasupply.pharmademand.donnees_moteur import EngineConfig
config=EngineConfig.load(ROOT)
display(pd.DataFrame([{'Modèle':config.values['model_id'],'Adaptateur':config.values['adapter_version'],'Fenêtre':config.values['context_length'],'Classes':len(config.values['atc3'])}]))
display(pd.DataFrame({'Covariables':config.values['covariates']}))
''')
    md('## 2. Code développé pour 18b\n\nChaque fichier ci-dessous est généré dans `code_modifiable`. Le checkout fonctionnel n’est pas écrasé. Les fichiers modifiés pourront être testés dans ce dossier puis utilisés pour une construction Docker explicite.')
    for i,(relative,title,explanation) in enumerate(FILES):
        md('### '+title+'\n\n'+explanation+'\n\n**Sortie :** `'+relative+'`.')
        code('%%writefile "{FILE_'+str(i)+'}"\n'+(repo/relative).read_text(encoding='utf-8'))
    md('''### Verrouiller et réutiliser l’environnement avec uv

`pyproject.toml` déclare les dépendances ; `uv.lock` fige leur résolution et les empreintes des distributions. Chronos conserve la révision `1224fafa91e1ecd6674f5204066b159e40b5e4a1`, PyTorch reste en **2.13.0+cpu** et FastAPI en **0.165.0**. Python 3.11.9 ou ultérieur dans la série 3.11 est utilisé. Les contraintes reprennent les versions du conteneur fonctionnel.

La cellule vérifie le verrou sans modifier l’environnement existant. Pour reconstruire un environnement distinct : `uv sync --frozen --extra chronos --extra app --extra corpus --group test --group notebook`. Les tests utilisent `uv run --frozen --no-sync` pour préserver l’environnement déjà validé. Voir le [guide uv](https://docs.astral.sh/uv/concepts/projects/sync/) et l’[index PyTorch CPU](https://docs.astral.sh/uv/guides/integration/pytorch/).''')
    code('''shutil.copy2(CODE/'uv.lock',GENERATED/'uv.lock')
checked=subprocess.run(['uv','lock','--check','--offline','--project',str(GENERATED),'--python',sys.executable,'--no-python-downloads'],capture_output=True,text=True,encoding='utf-8')
checked.check_returncode()
print('uv.lock vérifié ; environnement fonctionnel non modifié.')
import tomllib
locked=tomllib.loads((GENERATED/'uv.lock').read_text(encoding='utf-8'))
versions={p['name']:p['version'] for p in locked['package']}
display(pd.DataFrame([{'Paquet':name,'Version verrouillée':versions[name]} for name in ['torch','chronos-forecasting','fastapi','transformers','peft','pandas','numpy']]))
''')
    md('''## 3. Collecte indépendante de l’interface

[Sentinelles](https://www.sentiweb.fr/?page=api) publie chaque semaine : contrôle de version au plus une fois par jour. [Météo-France](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes) actualise quotidiennement ses fichiers récents. [Geod’air](https://www.data.gouv.fr/datasets/donnees-temps-reel-de-mesure-des-concentrations-de-polluants-atmospheriques-reglementes-1) fournit des observations horaires, mais seuls les mois compatibles V1 ou acceptés sous la tolérance E2 explicite sont injectés. Les calendriers sont vérifiés chaque semaine et selon leur couverture. [Medic’AM](https://www.assurance-maladie.ameli.fr/etudes-et-donnees/medicaments-classe-atc-medicam) est une série mensuelle.

Entrées du bloc : les caches et lots qualifiés. Sortie : un snapshot atomique et un job V1. Deux passages identiques doivent conserver le même snapshot et le même job. La tâche existante reste à 9 h, heure de Paris ; elle ne dépend pas de Streamlit.''')
    code('''import pharmasupply.pharmademand as package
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
''')
    md('''## 4. Blocages identifiés, sans substitution

**Medic’AM :** la page et les deux ZIP officiels renvoient HTTP 403 avec une vérification humaine. Un en-tête de navigateur ne suffit pas. Le collecteur prévoit les liens directs, mais n’essaie pas de contourner cette vérification. Les nouveaux mois restent exclus tant que le fichier n’est pas téléchargé puis validé : feuille ATC3 total, seize classes, volumes, doublons et recouvrement exact avec V1.

**Geod’air :** les 10 568 couples station/jour concordent et l’écart maximal est 0,5 µg/m³. Les E2 sont désormais conservés sous cette **tolérance opérationnelle explicite**, sans modifier l’historique V1. L’équivalence exacte n’est pas revendiquée : seules 316 valeurs sont identiques, et un arrondi à une décimale n’en reproduit que 7 765. La provenance signale « E2 provisoire accepté sous tolérance » ; le contrôle bloquera si cette limite ou le panel ne sont plus respectés.

Le code suivant relit seulement les archives existantes et produit un diagnostic. Il ne corrige aucune concentration.''')
    code('''from pharmasupply.pharmademand.diagnostics18b import geodair
diagnostic=geodair(ROOT,RUN/'automation/diagnostic_geodair.json')
display(pd.DataFrame([{k:v for k,v in diagnostic.items() if not isinstance(v,(list,dict))}]))
display(pd.DataFrame(diagnostic['mensuels_v1_et_E2']))
''')
    md('''## 5. Prévisions réelles R06A et seize classes

Entrée : résultat réel du job V1 via FastAPI. Sortie : 48 prévisions et le graphique R06A. La date reste celle du calcul effectif, même si le cache est réutilisé. Les quantiles ne sont pas calibrés et ne sont pas des quantités à commander.''')
    code('''state=client.request('GET','/v1/alimentation')
result=client.result(state['forecasts']['job_id'])
forecasts=pd.DataFrame(result['previsions'])
display(forecasts.pivot(index='atc3',columns='horizon',values='prevision_boites'))
display(forecasts.loc[forecasts.atc3.eq('R06A'),['date_reference','mois_cible','horizon','prevision_boites','p10','p90','adaptateur_version']])
from app.charts import forecast_figure
history=pd.DataFrame(result['historique']);history['periode']=pd.to_datetime(history.periode)
display(forecast_figure(forecasts,history,'R06A'))
''')
    md('''## 6. Docker : contexte isolé et volumes conservés

Les fichiers générés sont superposés à une copie de préparation du code existant. Cela ne réécrit pas le checkout. Le déploiement local utilise ces fichiers éditables, conserve les volumes et les ports 8018/8518, et ne copie aucune donnée ni aucun poids dans l’image.''')
    code('''BUILD=RUN/'contexte_docker_modifiable'
for name in ['src','config','app','front']:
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
''')
    md('''## 7. Tests ciblés et invariants

Les cellules de test ci-dessus restent modifiables. Leur exécution contrôle les données réelles, les erreurs, les signatures et HTTP. Les cas de panne n’affectent que des copies temporaires. AppTest interroge l’API réelle depuis le conteneur ; ce n’est pas un test navigateur. La clé n’est jamais affichée.''')
    code('''test_env=dict(env,PYTHONPATH=os.pathsep.join([str(CODE/'src'),str(CODE)]),UV_PROJECT_ENVIRONMENT=sys.prefix)
tests=subprocess.run(['uv','run','--project',str(CODE),'--frozen','--no-sync','python','-m','pytest','-c',str(CODE/'pyproject.toml'),'--rootdir',str(CODE),str(GENERATED/'tests/test_pharmasupply18b_reel.py'),str(GENERATED/'tests/test_automatisation18b.py'),str(GENERATED/'tests/test_geodair_tolerance18b.py'),'-q','--tb=short'],cwd=CODE,env=test_env,capture_output=True,text=True,encoding='utf-8')
(RUN/'automation/tests_presentation.log').write_text(tests.stdout+tests.stderr,encoding='utf-8');print(tests.stdout);tests.check_returncode()
ui_code="import json; from streamlit.testing.v1 import AppTest; at=AppTest.from_file('/workspace/app/pharmasupply18b.py',default_timeout=45).run(); print(json.dumps({'exceptions':len(at.exception),'tables':len(at.dataframe),'graphiques':len(at.get('plotly_chart'))})); assert not at.exception and len(at.get('plotly_chart'))>=1"
ui=subprocess.run(['docker','exec','pharmasupply-ai18b-interface-1','python','-c',ui_code],capture_output=True,text=True,encoding='utf-8');ui.check_returncode();print(ui.stdout)
protected=json.loads((RUN/'protected.json').read_text())
intact=all(digest(ROOT/name)==value for name,value in protected.items())
display(pd.DataFrame([{'V1 et poids intacts':intact,'Tests réussis':tests.returncode==0,'Interface AppTest':ui.returncode==0,'Classes':int(forecasts.atc3.nunique()),'Prévisions':len(forecasts)}]))
''')
    md('''## Conclusion

PharmaSupply AI conserve V1 et ses transformations. Les cellules éditables génèrent les fichiers dans un dossier isolé ; les composants historiques sont importés. La collecte alimente directement le moteur et fonctionne indépendamment de l’interface. Les anciens résultats et notebooks sont archivés, pas supprimés.

Les nouveaux mois Medic’AM restent bloqués par la vérification humaine. Geod’air E2 est retenu sous tolérance explicite de 0,5 µg/m³, avec sa provenance provisoire conservée. Le PC, la session et Docker doivent être disponibles pour le passage de 9 h. Aucun entraînement, hébergement distant ou merge Git n’est effectué.''')
    nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'pharmasupply18b','display_name':'PharmaSupply AI — Python','language':'python'}})
    path=root/'notebooks/18b_moteur_alimente_pharmasupply_ai.ipynb'
    old=root/'notebooks/18b_moteur_alimente_alyra.ipynb'
    archive=run/'archives_nommage';archive.mkdir(exist_ok=True)
    if old.exists() and not (archive/'18b_avant_cellules_editables.ipynb').exists():shutil.copy2(old,archive/'18b_avant_cellules_editables.ipynb')
    export=repo/'notebook_code/18b_moteur_alimente_pharmasupply_ai/code.py'
    export.write_text('\n\n'.join(c.source for c in cells if c.cell_type=='code' and not c.source.startswith('%%writefile')),encoding='utf-8')
    kernels=run/'jupyter/kernels/pharmasupply18b';kernels.mkdir(parents=True,exist_ok=True)
    (kernels/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'PharmaSupply AI','language':'python'}),encoding='utf-8')
    os.environ['JUPYTER_PATH']=str(run/'jupyter')
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule exécutée :',cell_index+1,flush=True)
    client=NotebookClient(nb,timeout=900,kernel_name='pharmasupply18b',resources={'metadata':{'path':str(root)}},on_cell_executed=progress)
    try:client.execute()
    finally:nbformat.write(nb,path)
    print('Notebook exécuté :',path,flush=True)


def main() -> None:
    """Partager les arguments des anciennes commandes de génération du 18b."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();execute(a.root,a.run)


if __name__=='__main__':
    main()
