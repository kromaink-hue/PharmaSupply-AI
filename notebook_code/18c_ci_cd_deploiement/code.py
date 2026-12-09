

# Cellule 1
from pathlib import Path
import hashlib, json, os, subprocess, sys
import pandas as pd
from IPython.display import display

ROOT=Path(os.environ.get('PHARMASUPPLY_DATA_ROOT',Path.cwd())).resolve()
if ROOT.name=='notebooks': ROOT=ROOT.parent
candidate=ROOT/'tmp/connexion_api_moteur_v1'
CODE=Path(os.environ.get('PHARMASUPPLY_CODE_ROOT',candidate if candidate.exists() else ROOT))
RUN=ROOT/'reports/ci18c'
RUN.mkdir(parents=True,exist_ok=True)
branch=subprocess.check_output(['git','branch','--show-current'],cwd=CODE,text=True).strip()
if branch!='feat/connexion-api-moteur-v1':
    raise RuntimeError('Utiliser la branche feat/connexion-api-moteur-v1')
notebook18b=ROOT/'notebooks/18b_moteur_alimente_pharmasupply_ai.ipynb'
sha18b=hashlib.sha256(notebook18b.read_bytes()).hexdigest() if notebook18b.exists() else None
print('Branche :',branch)

# Cellule 2
import tomllib
lock=tomllib.loads((CODE/'uv.lock').read_text(encoding='utf-8'))
versions={p['name']:p['version'] for p in lock['package']}
display(pd.DataFrame([{'Paquet':name,'Version verrouillée':versions[name]} for name in ['torch','chronos-forecasting','fastapi','pytest']]))

# Cellule 3
FILE_0=CODE/'.gitignore'
FILE_0.parent.mkdir(parents=True,exist_ok=True)

# Cellule 5
FILE_1=CODE/'.dockerignore'
FILE_1.parent.mkdir(parents=True,exist_ok=True)

# Cellule 7
FILE_2=CODE/'scripts/verifier_publication18c.py'
FILE_2.parent.mkdir(parents=True,exist_ok=True)

# Cellule 9
FILE_3=CODE/'tests/ci/test_api18c.py'
FILE_3.parent.mkdir(parents=True,exist_ok=True)

# Cellule 11
FILE_4=CODE/'tests/ci/test_snapshots18c.py'
FILE_4.parent.mkdir(parents=True,exist_ok=True)

# Cellule 13
FILE_5=CODE/'tests/ci/test_publication18c.py'
FILE_5.parent.mkdir(parents=True,exist_ok=True)

# Cellule 15
FILE_6=CODE/'deploy/pharmasupply18c/Dockerfile'
FILE_6.parent.mkdir(parents=True,exist_ok=True)

# Cellule 17
FILE_7=CODE/'scripts/verifier_image18c.py'
FILE_7.parent.mkdir(parents=True,exist_ok=True)

# Cellule 19
FILE_8=CODE/'.github/workflows/ci18c.yml'
FILE_8.parent.mkdir(parents=True,exist_ok=True)

# Cellule 21
FILE_9=CODE/'docs/ci18c.md'
FILE_9.parent.mkdir(parents=True,exist_ok=True)

# Cellule 23
env=dict(os.environ,UV_PROJECT_ENVIRONMENT=str(ROOT/'.venv-ci18c'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0')
def run(command,log):
    result=subprocess.run(command,cwd=CODE,env=env,capture_output=True,text=True,encoding='utf-8')
    (RUN/log).write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Échec : consulter le journal local '+log)
    return result

run(['uv','lock','--check','--python',sys.executable],'lock.log')
run(['uv','sync','--frozen','--python',sys.executable,'--extra','app','--extra','corpus','--extra','sources','--group','test'],'uv.log')
publication=run([sys.executable,'scripts/verifier_publication18c.py','--base','HEAD'],'publication.log')
print(publication.stdout.strip())
tests=run(['uv','run','--frozen','--no-sync','python','-m','pytest','tests/ci','-q','--tb=short'],'tests.log')
print(tests.stdout.strip())

# Cellule 24
run(['docker','build','--tag','pharmasupply-v1:ci','--file','deploy/pharmasupply18c/Dockerfile','.'],'docker.log')
image=run([sys.executable,'scripts/verifier_image18c.py','--image','pharmasupply-v1:ci'],'image.log')
print(image.stdout.strip())

# Cellule 25
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
push=run(['git','push','origin','HEAD:refs/heads/feat/connexion-api-moteur-v1'],'push.log')
remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/feat/connexion-api-moteur-v1'],cwd=CODE,text=True).split()[0]
if remote!=commit: raise RuntimeError('La branche distante ne correspond pas au commit local')
print('Branche publiée :',commit)

# Cellule 26
report_path=RUN/'github_run.json'
if report_path.exists():
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if report['head_sha']!=commit:
        raise RuntimeError('Bilan GitHub relatif à un autre commit ; actualiser sa vérification')
    display(pd.DataFrame(report['jobs']))
    print('Résultat GitHub Actions :',report['conclusion'])
    print('Exécution vérifiée :',report['html_url'])
else:
    print('Résultat GitHub Actions non encore vérifié : consulter Actions sur le SHA publié.')
if sha18b is not None:
    unchanged=hashlib.sha256(notebook18b.read_bytes()).hexdigest()==sha18b
    if not unchanged: raise RuntimeError('Le notebook 18b a changé')
    print('Notebook 18b inchangé.')
