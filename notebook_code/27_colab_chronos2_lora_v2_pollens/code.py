from pathlib import Path
import hashlib, json, zipfile, sys, subprocess, os, uuid
EXPECTED_ZIP_SHA256 = '032e352033ce522ece8dc5a16200418c7e180c79fa203d4f792f3e2f1959f228'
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
BUNDLE = Path('/content/pharmasupply_v2') / 'pollen27_20261208T021444125393Z'
RUN_ID = 'v2_pollen_seed42_01'
assert RUN_ID.replace('_', '').replace('-', '').isalnum(), 'Identifiant de run simple requis'
OUTPUT = DRIVE / 'runs' / 'pollen27_20261208T021444125393Z' / RUN_ID
FENETRES = [12, 24]  # 12 principale ; 24 secondaire, reprise indépendante par fenêtre.
AUTORISER_GPU = False
CONFIRMER_ENTRAINEMENT = ''  # Remplacer explicitement par ENTRAINER_V2_COLAB_200.
REPRENDRE = False
ANCIEN_RUNTIME_ARRETE = False  # Seulement pour récupérer un verrou après arrêt confirmé.
LANCER_BACKTEST = False
EXPORTER_RESULTATS = False
print('Source privée :', BUNDLE_ZIP.name)

assert BUNDLE_ZIP.is_file(), 'Le ZIP doit être présent dans le panneau Fichiers de Colab (/content)'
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
print('Intégrité validée :', len(manifest['files']), 'fichiers')

env = json.loads((BUNDLE / 'environment.json').read_text())
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchvision', 'torchaudio'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '-r', str(BUNDLE / 'requirements-colab.txt')], check=True)
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['WANDB_DISABLED'] = 'true'
sys.path.insert(0, str(BUNDLE))
import runner_v2 as runner
runner.verify_tree(BUNDLE)
print('Versions requises :', env['versions'])

CHECKS = runner.data_check(BUNDLE)
print(json.dumps(CHECKS, indent=2))
import pandas as pd
display(pd.read_parquet(BUNDLE / 'data/plan_backtest_apparie.parquet')
        .groupby(['split', 'context_length']).agg(origines=('origin_month', 'nunique'), classes=('atc3', 'nunique'), exemples=('atc3', 'size')))

if AUTORISER_GPU:
    GPU_CHECK = runner.gpu_check(BUNDLE)
    print(json.dumps(GPU_CHECK, indent=2))
else:
    print('GPU non autorisé : contrôle CUDA non exécuté.')

if AUTORISER_GPU and CONFIRMER_ENTRAINEMENT == runner.TOKEN:
    RESULTATS_TRAIN = runner.train(BUNDLE, OUTPUT, FENETRES,
        confirm=CONFIRMER_ENTRAINEMENT, resume=REPRENDRE, recover_lock=ANCIEN_RUNTIME_ARRETE)
    print(json.dumps(RESULTATS_TRAIN, indent=2))
else:
    print('Entraînement désactivé : aucune étape exécutée.')

if AUTORISER_GPU and LANCER_BACKTEST:
    BACKTEST_DIR = Path(runner.evaluate(BUNDLE, OUTPUT, FENETRES))
    display(pd.read_csv(BACKTEST_DIR / 'metriques.csv'))
    display(pd.read_csv(BACKTEST_DIR / 'R06A.csv'))
    from IPython.display import Image, display
    display(Image(filename=str(BACKTEST_DIR / 'global.png')))
    display(Image(filename=str(BACKTEST_DIR / 'R06A.png')))
else:
    print('Aucune prévision ni métrique calculée.')

if EXPORTER_RESULTATS:
    EXPORT_ZIP = Path(runner.export_results(BUNDLE, OUTPUT, FENETRES))
    print('Export Drive :', EXPORT_ZIP)
    print('SHA256 :', runner.sha(EXPORT_ZIP))
    from google.colab import files
    files.download(str(EXPORT_ZIP))
    files.download(str(EXPORT_ZIP.with_suffix('.sha256.json')))
else:
    print('Export désactivé. La V1 reste inchangée.')
