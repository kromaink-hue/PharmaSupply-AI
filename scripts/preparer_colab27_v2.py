"""Assembler le bundle privé et le notebook Colab V2, sans entraîner ni inférer."""
import argparse
import ast
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
import uuid
import zipfile

import pandas as pd

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'experiments/chronos_v2_colab'))
from runner_v2 import sha,write_json,data_check,verify_tree,extend_availability


def extract_functions(source,names,imports):
    text=source.read_text(encoding='utf-8-sig');tree=ast.parse(text)
    functions=[ast.get_source_segment(text,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(functions)!=len(names):raise ValueError('Fonction V1 à réutiliser introuvable')
    return '# Code V1 réutilisé sans changement de fonction.\n'+imports+'\n\n'+'\n\n'.join(functions)+'\n'


def notebook(bundle_name,bundle_sha,bundle_id):
    cells=[]
    def add(kind,text):
        cell={'cell_type':kind,'id':uuid.uuid4().hex[:8],'metadata':{},'source':text.strip().splitlines(keepends=True)}
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    md=lambda t:add('markdown',t);py=lambda t:add('code',t)
    md('''# 27 Colab — Chronos-2 Small + LoRA V2 pollen

**Expérimentation rétrospective isolée. V1 inchangée. Aucun entraînement exécuté lors de la préparation locale.**

Profil : dix covariables V1 + GRAMINEE/BETULA/AMBROSIA RNSA (`moyenne_90`), données natives float32, NaN conservés, aucun Atmo ni pollen futur. Les agrégations de référence ont passé 540 contrôles mensuels.

Choisir **Exécution → Modifier le type d'exécution → GPU T4 gratuit**. Ne pas souscrire à Colab Pro ; si aucun GPU gratuit compatible n'est disponible, attendre. Les quotas gratuits ne sont pas garantis.

Déposer le ZIP privé directement dans le panneau **Fichiers** de Colab (`/content`). Le notebook reconnaît aussi une copie renommée du même ZIP. Ne publier ni bundle ni adaptateurs sur GitHub. Google Drive sert uniquement à conserver les résultats et les checkpoints après une déconnexion.''')
    py(f'''from pathlib import Path
import hashlib, json, zipfile, sys, subprocess, os, uuid
EXPECTED_ZIP_SHA256 = {bundle_sha!r}
def trouver_zip_depose(dossier, empreinte_attendue):
    candidats = sorted(Path(dossier).glob('*.zip'))
    for fichier in candidats:
        if not fichier.is_file() or fichier.stat().st_size > 128 * 1024**2:
            continue
        with fichier.open('rb') as flux:
            if hashlib.file_digest(flux, 'sha256').hexdigest() == empreinte_attendue:
                return fichier
    raise FileNotFoundError('ZIP attendu absent de /content : utiliser le ZIP du bundle déjà fourni, sans le décompresser. Les autres ZIP ne sont pas utilisés.')
BUNDLE_ZIP = trouver_zip_depose(Path('/content'), EXPECTED_ZIP_SHA256)
print('ZIP trouvé dans les fichiers Colab :', BUNDLE_ZIP.name)
# Google Drive est utilisé uniquement pour les sauvegardes persistantes.
from google.colab import drive
drive.mount('/content/drive')
DRIVE = Path('/content/drive/MyDrive/PharmaSupply_AI/colab_v2')
DRIVE.mkdir(parents=True, exist_ok=True)
BUNDLE = Path('/content/pharmasupply_v2') / {bundle_id!r}
RUN_ID = 'v2_pollen_seed42_01'
assert RUN_ID.replace('_', '').replace('-', '').isalnum(), 'Identifiant de run simple requis'
OUTPUT = DRIVE / 'runs' / {bundle_id!r} / RUN_ID
FENETRES = [12, 24]  # 12 principale ; 24 secondaire, reprise indépendante par fenêtre.
AUTORISER_GPU = False
CONFIRMER_ENTRAINEMENT = ''  # Remplacer explicitement par ENTRAINER_V2_COLAB_200.
REPRENDRE = False
ANCIEN_RUNTIME_ARRETE = False  # Seulement pour récupérer un verrou après arrêt confirmé.
LANCER_BACKTEST = False
EXPORTER_RESULTATS = False
print('Source privée :', BUNDLE_ZIP.name)''')
    md('''## 1. Intégrité avant installation ou exécution

L'empreinte attendue du ZIP est intégrée à ce notebook. L'extraction refuse les chemins sortants, liens symboliques, doublons, archives excessives ou écrasements. Le manifeste vérifie ensuite chaque fichier, dont les deux adaptateurs V1 copiés en lecture seule.''')
    py('''assert BUNDLE_ZIP.is_file(), 'Le ZIP doit être présent dans le panneau Fichiers de Colab (/content)'
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
assert digest(BUNDLE_ZIP) == EXPECTED_ZIP_SHA256, 'Empreinte ZIP incorrecte'
with zipfile.ZipFile(BUNDLE_ZIP) as archive:
    names = archive.namelist()
    assert len(names) == len(set(names))
    assert sum(i.file_size for i in archive.infolist()) <= 128 * 1024**2
    for item in archive.infolist():
        p = Path(item.filename)
        assert not p.is_absolute() and '..' not in p.parts and chr(92) not in item.filename
        assert (item.external_attr >> 16) & 0o170000 != 0o120000
        if item.is_dir():
            continue
        target = BUNDLE / p
        target.parent.mkdir(parents=True, exist_ok=True)
        body = archive.read(item)
        assert not target.exists() or target.read_bytes() == body, 'Fichier local différent : arrêter'
        if not target.exists():
            target.write_bytes(body)
manifest = json.loads((BUNDLE / 'manifest.json').read_text())
for name, expected in manifest['files'].items():
    p = BUNDLE / name
    assert p.resolve().is_relative_to(BUNDLE.resolve()) and digest(p) == expected, name
print('Intégrité validée :', len(manifest['files']), 'fichiers')''')
    md('''## 2. Environnement figé

PyTorch CUDA 13.0 et les bibliothèques d'apprentissage reprennent les versions enregistrées pour la V1. Chronos est installé depuis son commit exact. Aucun repli silencieux vers une autre version, le CPU, le full fine-tuning ou un batch réduit.

Le float32 de la V1 T4 est conservé : BF16, FP16 et TF32 désactivés même sur un GPU différent. Le batch natif 128 inclut cible et covariables ; le nombre de groupes effectifs par batch dépend donc du profil, sans ajustement caché.

Les paquets optionnels torchvision/torchaudio préinstallés ne sont pas utilisés et sont retirés de cette session Colab pour éviter une incompatibilité binaire avec le PyTorch figé. Si Colab demande un redémarrage, redémarrer puis reprendre depuis le montage Drive ; les contrôles détectent un ancien module chargé.''')
    py('''env = json.loads((BUNDLE / 'environment.json').read_text())
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchvision', 'torchaudio'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '-r', str(BUNDLE / 'requirements-colab.txt')], check=True)
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['WANDB_DISABLED'] = 'true'
sys.path.insert(0, str(BUNDLE))
import runner_v2 as runner
runner.verify_tree(BUNDLE)
print('Versions requises :', env['versions'])''')
    md('''## 3. Vérification complète des données et du protocole

Mêmes seize classes, mêmes cibles, cohortes d'entraînement V1 (fin des cibles décembre 2021), validation mai 2022–avril 2023. Le test est gelé : onze origines août 2023–juin 2024, horizons 1/3/6, dernière cible décembre 2024, après gel de sélection au 31 août 2023.

Le constructeur V1 est réutilisé sans modification sur un bundle isolé. Les échantillons ne sont pas exclus pour manque pollen. Les six étiquettes d'entraînement n'ajoutent aucune observation future pollen : seules les cinq calendaires sont connues.''')
    py('''CHECKS = runner.data_check(BUNDLE)
print(json.dumps(CHECKS, indent=2))
import pandas as pd
display(pd.read_parquet(BUNDLE / 'data/plan_backtest_apparie.parquet')
        .groupby(['split', 'context_length']).agg(origines=('origin_month', 'nunique'), classes=('atc3', 'nunique'), exemples=('atc3', 'size')))''')
    md('''## 4. Contrôle GPU explicite avant lancement

Mettre `AUTORISER_GPU = True` dans la première cellule et la réexécuter, puis réexécuter les contrôles nécessaires. Ce contrôle vérifie GPU unique, mémoire, pilote via un minuscule calcul CUDA et versions chargées. Il ne charge pas le modèle et ne l'entraîne pas. Toute incompatibilité arrête l'expérience.''')
    py('''if AUTORISER_GPU:
    GPU_CHECK = runner.gpu_check(BUNDLE)
    print(json.dumps(GPU_CHECK, indent=2))
else:
    print('GPU non autorisé : contrôle CUDA non exécuté.')''')
    md('''## 5. Nouvel adaptateur V2 : 200 étapes, sans entraînement de V1

Pour démarrer, confirmer `AUTORISER_GPU = True` et saisir exactement `ENTRAINER_V2_COLAB_200` dans `CONFIRMER_ENTRAINEMENT`. La V2 repart du modèle de fond et ne continue pas l'adaptateur V1. Graine 42, learning rate 1e-5, batch natif 128, LoRA rang 8/alpha 16 et mêmes modules que V1.

Comme la V1, le modèle final est celui à 200 étapes : aucun early stopping ni choix sur le test. La validation comparée est exécutée après le fit. Le suivi des pertes, des seuls paramètres LoRA entraînables et de la base inchangée est sauvegardé.

Checkpoints complets toutes les 25 étapes : adaptateur, optimiseur, scheduler, RNG et état Trainer, avec empreintes. En cas de coupure, mettre `REPRENDRE = True`. Seul le dernier checkpoint complet et compatible est repris jusqu'à **200 étapes au total**, pas 200 supplémentaires. Une fenêtre terminée est vérifiée puis ignorée. L'environnement doit correspondre ; sinon utiliser un nouvel identifiant de run.

Si un verrou subsiste, arrêter réellement l'ancien runtime avant de confirmer `ANCIEN_RUNTIME_ARRETE = True`. Chaque segment utilise un dossier unique ; aucune sauvegarde V1 n'est écrasée. La reprise conserve les états, sans promettre une identité bit à bit entre pilotes GPU.''')
    py('''if AUTORISER_GPU and CONFIRMER_ENTRAINEMENT == runner.TOKEN:
    RESULTATS_TRAIN = runner.train(BUNDLE, OUTPUT, FENETRES,
        confirm=CONFIRMER_ENTRAINEMENT, resume=REPRENDRE, recover_lock=ANCIEN_RUNTIME_ARRETE)
    print(json.dumps(RESULTATS_TRAIN, indent=2))
else:
    print('Entraînement désactivé : aucune étape exécutée.')''')
    md('''## 6. Backtesting V1 / V2 apparié — après entraînement seulement

Mettre `LANCER_BACKTEST = True` et autoriser le GPU après vérification des fins d'entraînement. Les modèles sont évalués à poids figés, sur les mêmes origines/classes/horizons et sur leurs covariables respectives. Les labels du test ne servent à aucun choix d'hyperparamètre.

Exports : prédictions, erreurs appariées, MAE/WAPE globales et par ATC3, R06A séparé, strates de couverture pollen et graphiques. Un dénominateur WAPE nul donne une valeur indéfinie. Les différences sont descriptives : onze origines et des fenêtres qui se chevauchent ne forment pas 528 observations indépendantes.''')
    py('''if AUTORISER_GPU and LANCER_BACKTEST:
    BACKTEST_DIR = Path(runner.evaluate(BUNDLE, OUTPUT, FENETRES))
    display(pd.read_csv(BACKTEST_DIR / 'metriques.csv'))
    display(pd.read_csv(BACKTEST_DIR / 'R06A.csv'))
    from IPython.display import Image, display
    display(Image(filename=str(BACKTEST_DIR / 'global.png')))
    display(Image(filename=str(BACKTEST_DIR / 'R06A.png')))
else:
    print('Aucune prévision ni métrique calculée.')''')
    md('''## 7. Export privé vers PharmaSupply AI

Mettre `EXPORTER_RESULTATS = True` après revue. L'export contient les adaptateurs V2, configurations, preuves, journaux et résultats, avec manifeste d'intégrité ; il n'emporte pas les adaptateurs V1 ni les états d'optimiseur.

Télécharger le ZIP et son empreinte. En local, vérifier l'archive avec `runner.safe_extract(...)` puis `runner.verify_tree(...)`, dans un nouveau sous-dossier de `data/processed/chronos_v2_pollen27/imports/`. Il n'y a aucun import automatique dans le pipeline actif ni modification de sa configuration. Une promotion en production nécessite une décision séparée.''')
    py('''if EXPORTER_RESULTATS:
    EXPORT_ZIP = Path(runner.export_results(BUNDLE, OUTPUT, FENETRES))
    print('Export Drive :', EXPORT_ZIP)
    print('SHA256 :', runner.sha(EXPORT_ZIP))
    from google.colab import files
    files.download(str(EXPORT_ZIP))
    files.download(str(EXPORT_ZIP.with_suffix('.sha256.json')))
else:
    print('Export désactivé. La V1 reste inchangée.')''')
    md('''## Limites conservées

- CSV historiques RNSA jusque décembre 2024, unités physiques non confirmées : aucune conversion en grains/m³ n'est inventée. Le ZIP XLS récemment collecté, arrêté en mai 2024, n'est pas substitué aux CSV d'entraînement.
- Atmo est modélisé par commune et non équivalent aux mesures historiques ; ses indices sont distincts des concentrations. Aucun remplacement RNSA→Atmo.
- Disponibilités historiques à fin de mois selon la convention V1 ; publications et vintages non reconstitués. Une analyse de sensibilité avec un mois de retard pollen est à concevoir séparément et à apparier entre V1/V2 ; elle n'est pas appliquée silencieusement ici.
- Chronos est postérieur aux périodes historiques et ces données ont déjà été explorées : expérience rétrospective, pas validation prospective ni holdout entièrement inédit.
- Une V2 entraînée ici ne résout pas l'absence de RNSA récent compatible pour 2026.

Sources techniques : [Chronos au commit figé](https://github.com/amazon-science/chronos-forecasting/tree/1224fafa91e1ecd6674f5204066b159e40b5e4a1), [PyTorch CUDA 13.0](https://download.pytorch.org/whl/cu130/torch/).''')
    return {'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':'27_colab_chronos2_lora_v2_pollens.ipynb','provenance':[]},
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},
        'pharmasupply':{'training_executed_locally':False,'gpu_execution_verified_locally':False,'bundle_sha256':bundle_sha}},'cells':cells}


def build(root,replace_notebook_sha=None):
    root=Path(root).resolve();config=json.loads((CODE/'config/pharmademand/experiments/chronos2_small_lora_v2_pollen.json').read_text())
    preparations=sorted((root/config['output_root']).glob('preparation_*'))
    prep=next(p for p in reversed(preparations) if (p/'preparation.json').exists())
    proof=json.loads((prep/'preparation.json').read_text())
    if not proof['v1_inchangee'] or proof['entrainement_execute']:raise ValueError('Préparation 27 non admissible')
    for name,expected in proof['actifs_v1_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Actif V1 différent de la préparation 27')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');bundle_id='pollen27_'+stamp
    output=root/config['output_root']/'colab'/bundle_id;bundle=output/'bundle';bundle.mkdir(parents=True)
    data=bundle/'data';data.mkdir()
    # Sous-ensemble minimal, brut et non normalisé ; aucune observation après décembre 2024.
    src=prep/'bundle_isole'
    active=json.loads((root/config['v1_config']).read_text());columns=['atc3','periode','nombre_boites',*active['covariates'],*config['profiles']['pollen_covariates']]
    # L'ancien paquet s'arrêtait à la validation ; le test autorisé provient du même socle figé.
    frame=pd.read_parquet(root/active['data_path'],columns=columns)
    old=pd.read_parquet(src/'historique_autorise.parquet',columns=columns).set_index(['atc3','periode']).sort_index()
    overlap=frame.set_index(['atc3','periode']).sort_index().loc[old.index]
    pd.testing.assert_frame_equal(old,overlap,check_dtype=False,check_exact=True)
    selected=frame.loc[frame.periode<=pd.Timestamp('2024-12-01'),columns]
    selected.to_parquet(data/'historique_autorise.parquet',index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(data/'historique_autorise.parquet'),selected.reset_index(drop=True))
    for name in ['metadonnees_train_validation.parquet','parametres.json']:
        shutil.copy2(src/name,data/name)
    availability=pd.read_parquet(src/'disponibilite_medicam.parquet')
    extended=extend_availability(availability,pd.DatetimeIndex(sorted(selected.periode.unique())))
    extended.to_parquet(data/'disponibilite_medicam.parquet',index=False)
    write_json(bundle/'availability_policy.json',{'source_sha256':sha(src/'disponibilite_medicam.parquet'),
        'policy':'V1_month_end_plus_lag_months_Paris','old_nonmissing_dates_verified_on_overlap':True,
        'extension_for_test_in_experimental_copy_only':True,'official_publication_dates':False})
    shutil.copy2(prep/'plan_backtest_apparie.parquet',data/'plan_backtest_apparie.parquet')
    shutil.copy2(CODE/'experiments/chronos_v2_colab/runner_v2.py',bundle/'runner_v2.py')
    (bundle/'native_chronos16.py').write_text(extract_functions(CODE/'src/pharmasupply/pharmademand/chronos16.py',
        ['construire_entrees'],'from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd'),encoding='utf-8')
    (bundle/'audit_lora_v1.py').write_text(extract_functions(CODE/'scripts/finetuner_chronos16_gpu.py',
        ['empreinte_parametres','creer_audit'],'from pathlib import Path\nimport json, hashlib\nimport numpy as np'),encoding='utf-8')
    source=root/config['source_bundle'];versions=json.loads((source/'execution_gpu/versions.json').read_text())
    required={n:versions[n] for n in ['torch','chronos-forecasting','transformers','peft','accelerate','numpy','pandas','pyarrow']}
    required.update({'einops':'0.8.2','huggingface-hub':'0.36.2','safetensors':'0.8.0','tokenizers':'0.22.2'})
    env={'versions':required,'chronos_commit':config['chronos_commit'],'reference_GPU':versions['GPU'],'reference_CUDA':versions['CUDA'],
         'precision':'float32','no_silent_environment_fallback':True}
    write_json(bundle/'environment.json',env);write_json(bundle/'experiment.json',config)
    requirements=['--extra-index-url https://download.pytorch.org/whl/cu130',
        'chronos-forecasting @ https://github.com/amazon-science/chronos-forecasting/archive/'+config['chronos_commit']+'.zip']
    requirements.extend(n+'=='+v for n,v in required.items() if n!='chronos-forecasting')
    requirements.append('matplotlib==3.10.8')
    (bundle/'requirements-colab.txt').write_text('\n'.join(requirements)+'\n',encoding='utf-8')
    for w in [12,24]:
        folder=source/'execution_gpu'/f'fenetre_{w}'/'adaptation/adapter';dest=bundle/'v1'/f'fenetre_{w}';dest.mkdir(parents=True)
        for name in ['adapter_model.safetensors','adapter_config.json']:
            shutil.copy2(folder/name,dest/name)
            if sha(dest/name)!=sha(folder/name):raise ValueError('Copie V1 différente')
    write_json(bundle/'source_provenance.json',{'preparation_27_sha256':sha(prep/'preparation.json'),
        'canonical_history_sha256':sha(root/active['data_path']),'train_validation_overlap_exact':True,
        'test_history_explicitly_added_through':'2024-12-01',
        'reference_v1_protected_hashes':proof['actifs_v1_sha256'],'RNSA_540_checks':proof['validation_mensuelle'],
        'source_functions':{'native_chronos16.py':sha(CODE/'src/pharmasupply/pharmademand/chronos16.py'),
                            'audit_lora_v1.py':sha(CODE/'scripts/finetuner_chronos16_gpu.py')}})
    (bundle/'README.txt').write_text('Bundle privé pour le notebook 27 Colab V2. Aucun entraînement local.\n'
        'Monter Drive ; vérifier ZIP et manifeste ; installer versions figées ; vérifier GPU explicitement ; confirmer ENTRAINER_V2_COLAB_200.\n'
        'Reprise : --resume ; verrou résiduel seulement après arrêt confirmé du précédent runtime.\n'
        'Les adaptateurs V1 ne sont que des copies de référence. Ne jamais publier ce ZIP ni activer automatiquement la V2.\n',encoding='utf-8')
    files={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    write_json(bundle/'manifest.json',{'bundle_id':bundle_id,'files':files,'no_training_executed':True,'no_production_activation':True})
    checks=data_check(bundle);write_json(output/'verification_locale.json',checks)
    archive=output/(bundle_id+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in bundle.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(bundle).as_posix())
    archive_sha=sha(archive);write_json(output/'bundle.sha256.json',{'archive':archive.name,'sha256':archive_sha})
    book=notebook(archive.name,archive_sha,bundle_id)
    target=root/'notebooks/27_colab_chronos2_lora_v2_pollens.ipynb'
    if target.exists():
        if replace_notebook_sha is None or sha(target)!=replace_notebook_sha:
            raise FileExistsError('Notebook Colab déjà présent ou modifié : fournir son empreinte exacte pour une mise à jour explicite')
        shutil.copy2(target,output/'notebook_colab_version_precedente.ipynb')
    target.write_text(json.dumps(book,ensure_ascii=False,indent=1),encoding='utf-8')
    export=CODE/'notebook_code/27_colab_chronos2_lora_v2_pollens/code.py';export.parent.mkdir(parents=True,exist_ok=True)
    export.write_text('\n\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code')+'\n',encoding='utf-8')
    for name,expected in proof['actifs_v1_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Actif V1 altéré après préparation')
    write_json(output/'livraison.json',{'notebook':str(target),'bundle':str(archive),'sha256':archive_sha,'training_executed':False,'V1_unchanged':True})
    print(json.dumps({'notebook':str(target),'bundle':str(archive),'size_MiB':archive.stat().st_size/1024**2,'sha256':archive_sha,'checks':checks},indent=2))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--replace-notebook-sha')
    args=parser.parse_args();build(args.root,args.replace_notebook_sha)
