"""Archive Colab autonome, sans données brutes, poids du modèle ou identifiants."""

import zipfile
from pathlib import Path

from pharmasupply.pharmasentinel.dataset22 import config22
from pharmasupply.pharmasentinel.gemma_rag import ecrire, lire, sha256


def creer_archive(root):
    root=Path(root).resolve()
    config=config22(root)
    out=root/config['output_path']
    files=[root/'config/pharmasentinel/qlora22_v1.json',root/'config/pharmasentinel/rag21_v2.json',
           root/'scripts/requirements-qlora22-colab.txt',root/'src/pharmasupply/__init__.py',
           root/config['index_path']/'manifest.json',root/'notebooks/22_finetuning_qlora_gemma4.ipynb']
    modules=['__init__.py','dataset22.py','qlora22.py','colab22.py','documents_v2.py',
             'gemma_rag.py','preuves_v2.py','recherche.py','recherche_v2.py','recherche_hybride.py']
    files+=[root/'src/pharmasupply/pharmasentinel'/name for name in modules]
    files+=[out/name for name in ['train.jsonl','validation.jsonl','test.jsonl','manifest.json',
                                 'partitions.csv','documents_partitions.csv']]
    history=root/config['history_path']/'comparaison_v1_v2.csv'
    files.append(history)
    manifest={'fichiers':{p.relative_to(root).as_posix():sha256(p) for p in files},
              'aucune_donnee_brute':True,'aucun_poids_modele':True,'aucun_identifiant':True}
    ecrire(out/'contenu_archive.json',manifest)
    archive=out/'pharmasentinel22_colab.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in files+[out/'contenu_archive.json']:
            bundle.write(p,'PharmaSentinel22/'+p.relative_to(root).as_posix())
    return archive


def verifier_archive_extraite(root):
    root=Path(root)
    cfg=config22(root)
    manifest=lire(root/cfg['output_path']/'contenu_archive.json')
    for name,expected in manifest['fichiers'].items():
        if name.endswith('.ipynb'):
            continue  # Les sorties du notebook évoluent ; le code source et les jeux restent contrôlés.
        if sha256(root/name)!=expected:
            raise ValueError('Archive différente de la version préparée : '+name)
    return True


def archiver_resultats(dossier, racine=None):
    """Préparer le retour vers le projet, sans inclure les checkpoints intermédiaires."""
    dossier=Path(dossier)
    if not (dossier/'gpu/entrainement.json').exists():
        return None
    files={p.relative_to(dossier).as_posix():p for p in (dossier/'gpu').rglob('*')
           if p.is_file() and 'checkpoints' not in p.relative_to(dossier).parts}
    for name in ['manifest.json','contenu_archive.json']:
        if (dossier/name).is_file():
            files['preparation/'+name]=dossier/name
    if racine is not None:
        racine=Path(racine)
        for name in ['qlora22_v1.json','rag21_v2.json']:
            files['configuration/'+name]=racine/'config/pharmasentinel'/name
    retour={'schema_version':1,
            'dossier_destination':'data/processed/pharmasentinel/qlora22_preparation_v1',
            'entrainement_execute':True,
            'evaluation_presente':(dossier/'gpu/comparaison_nf4_qlora.csv').is_file(),
            'fichiers':{name:sha256(path) for name,path in sorted(files.items())}}
    ecrire(dossier/'retour_projet.json',retour)
    target=dossier/'qlora22_resultats_gpu.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for name,path in sorted(files.items()):
            bundle.write(path,name)
        bundle.write(dossier/'retour_projet.json','retour_projet.json')
    return target
