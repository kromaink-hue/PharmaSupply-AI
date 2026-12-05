# Cellule 1
from pathlib import Path
import sys, json, shlex, zipfile
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'compose.yaml').exists())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import pandas as pd
import yaml
from IPython.display import display, Markdown, Code, SVG
from app.deploiement26 import (extrait, git_etat, verifier_archives, preparer_frontend,
    verifier_transfert, controles_locaux, controles_publics,
    INSTALLATION_UBUNTU, SERVEUR_LINUX, SAUVEGARDE_LINUX)
RAPPORTS = ROOT / 'reports/deploiement26'
RAPPORTS.mkdir(parents=True, exist_ok=True)
date_execution = datetime.now(ZoneInfo('Europe/Paris')).isoformat()
print('Exécution locale :', date_execution)

# Cellule 3
# Un schéma de l'architecture cible, pas une preuve de mise en ligne.
labels = [('Navigateur', 'Pharmacien'), ('Community Cloud', 'Interface Streamlit'),
          ('Serveur Linux', 'Caddy · HTTPS'), ('Réseau Docker privé', 'FastAPI + services')]
blocs = []
for i, (haut, bas) in enumerate(labels):
    x = 5 + i * 215
    blocs.append(f'<rect x="{x}" y="12" width="195" height="65" rx="12" fill="#edf5ef" stroke="#126c58"/>'
                 f'<text x="{x+97}" y="37" text-anchor="middle" font-size="13">{haut}</text>'
                 f'<text x="{x+97}" y="58" text-anchor="middle" font-size="12">{bas}</text>')
    if i < 3:
        blocs.append(f'<text x="{x+205}" y="50" text-anchor="middle">→</text>')
display(SVG('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 865 90">' + ''.join(blocs) + '</svg>'))
backend = yaml.safe_load((ROOT / 'deploy/backend/compose.yaml').read_text(encoding='utf-8'))
display(pd.DataFrame([{'Service distant': name, 'Image': value['image'],
    'Ports publics': ', '.join(value.get('ports', [])) or 'Aucun port publié'}
    for name, value in backend['services'].items()]))

# Cellule 6
# Contrôles sur les archives réellement préparées.
archives, fichiers = verifier_archives()
display(pd.DataFrame(archives).drop(columns='SHA-256'))
assert all(r['Poids/données/secrets exclus'] and r['Code applicatif identique'] for r in archives)
display(pd.DataFrame(fichiers).query("Archive == 'frontend'")[['Fichier']])

# Vérifier les principales exclusions du dépôt de travail.
ignore = (ROOT / '.gitignore').read_text(encoding='utf-8')
display(Code(ignore, language='text'))
exclusions = {'Poids': 'models/' in ignore,
    'Données': all(p in ignore for p in ['data/raw/', 'data/processed/', 'data/metadata/']),
    'Caches Python et environnements': '__pycache__/' in ignore and '.venv/' in ignore,
    'Secrets Streamlit / .env / clés': all(p in ignore for p in ['.streamlit/secrets.toml', '.env', '**/*.key'])}
display(pd.DataFrame([{'Exclusion': k, 'Présente': v} for k, v in exclusions.items()]))

# Cellule 7
# Lire l'état Git, sans init, commit, remote ou push automatique.
etat_git = git_etat()
display(etat_git)
preparation_frontend = preparer_frontend()
display(preparation_frontend)
repo_public = Path(preparation_frontend['dossier'])
with zipfile.ZipFile(ROOT / 'reports/deploiement25/pharmasupply_frontend_github.zip') as archive:
    fichiers_publics = archive.namelist()
print('Dossiers du frontend :', ', '.join(sorted({p.split('/')[0] for p in fichiers_publics})))

# Cellule 9
# Générer les commandes avec la véritable liste de fichiers de l'archive.
commandes_git = [
    '# Dans le dossier frontend préparé ci-dessus',
    '# Si aucun dépôt Git ne contient déjà ce dossier : git init -b main',
    'git status --short',
    'git add -- ' + ' '.join(shlex.quote(p) for p in fichiers_publics),
    'git diff --cached --stat',
    'git diff --cached --check',
    'git commit -m "Prepare PharmaSupply AI for Community Cloud"',
    'git remote',
    '# Après création du dépôt vide sur GitHub, si origin est absent :',
    '# git remote add origin git@github.com:VOTRE_COMPTE/pharmasupply-ui.git',
    '# Après autorisation explicite seulement : git push -u origin main']
display(Code('\n'.join(commandes_git), language='bash'))
display({'Commandes Git de modification exécutées': False, 'Publication GitHub exécutée': False})

# Cellule 11
display(Code(extrait('cloud/streamlit_app.py'), language='python'))
display(Code(extrait('app/ui.py', fonction='runtime'), language='python'))
requirements = (ROOT / 'cloud/requirements.txt').read_text(encoding='utf-8')
print('Dépendances de l’interface :\n' + requirements)
assert not any(x in requirements.lower() for x in ['torch', 'transformers', 'peft', 'fastapi'])
navigation = next(line.strip() for line in extrait('app/streamlit_app.py').splitlines() if 'section = st.radio' in line)
display(Code(navigation, language='python'))
display(pd.DataFrame([{'Module': name, 'Présent dans la navigation': name in navigation}
                     for name in ['PharmaDemand', 'PharmaSentinel', 'Smart Reorder']]))

# Cellule 13
display(Code(extrait('src/pharmasupply/application/client.py', fonction='request'), language='python'))
# Aucun fichier contenant une vraie clé n'est affiché.
exemple = (ROOT / '.streamlit/secrets.example.toml').read_text(encoding='utf-8')
assert 'REMPLACER_PAR_LA_CLE_DU_SERVEUR_DISTANT' in exemple
display(Code(exemple, language='toml'))
display({'Entrée présente': (ROOT / 'cloud/streamlit_app.py').is_file(),
         'Requirements à côté de l’entrée': (ROOT / 'cloud/requirements.txt').is_file(),
         'Vraie clé affichée': False, 'Application Cloud créée': False})

# Cellule 16
display(Code(INSTALLATION_UBUNTU, language='bash'))
display({'Installation Linux exécutée': False, 'Serveur commandé': False})

# Cellule 18
# Lire le manifeste, puis actualiser uniquement la liste d'artefacts si nécessaire.
from contextlib import redirect_stdout
from io import StringIO
transfert_avant = verifier_transfert()
manifeste_actualise = False
if not transfert_avant['Corpus et index courants présents dans le manifeste'] or transfert_avant['Fichiers absents']:
    from app.preparer_actifs import preparer
    with redirect_stdout(StringIO()):
        preparer(ROOT)
    manifeste_actualise = True
transfert = verifier_transfert()
display(transfert)
display({'Liste de transfert actualisée': manifeste_actualise, 'Modèles ou index reconstruits': False})
actifs = json.loads((ROOT / 'reports/deploiement25/actifs.json').read_text(encoding='utf-8'))
tailles = pd.DataFrame(actifs['groupes'])
tailles['Gio'] = (tailles.octets / 1024**3).round(3)
display(tailles[['categorie', 'fichiers', 'Gio']])

# Cellule 20
transfert_ssh = '''# Depuis Linux/WSL, à la racine du projet ; cible à configurer.
rsync -av --dry-run --files-from=reports/deploiement25/actifs_a_transferer.txt ./ UTILISATEUR@SERVEUR:/srv/pharmasupply/
# Après revue : reprendre la commande sans --dry-run pour transférer.
scp reports/deploiement25/pharmasupply_backend_github.zip UTILISATEUR@SERVEUR:/srv/pharmasupply/code/'''
cache_local = Path.home() / '.cache/huggingface/hub/models--autogluon--chronos-2-small'
cache_source = ('/mnt/' + cache_local.drive[0].lower() + '/' + '/'.join(cache_local.parts[1:])) if cache_local.drive else cache_local.as_posix()
transfert_ssh += '\n# Cache Windows accessible depuis WSL ; retirer --dry-run après revue.\n'
transfert_ssh += 'rsync -av --dry-run ' + shlex.quote(cache_source + '/') + ' UTILISATEUR@SERVEUR:/srv/pharmasupply/huggingface/hub/models--autogluon--chronos-2-small/'
display(Code(transfert_ssh, language='bash'))
display(Code((ROOT / 'deploy/backend/.env.example').read_text(encoding='utf-8'), language='text'))
display(Code(SERVEUR_LINUX, language='bash'))

# Cellule 22
# Afficher seulement les parties de Compose utiles à l'exploitation.
display(Code(yaml.safe_dump({'services': {name: {k: v for k, v in service.items()
    if k in ['volumes', 'environment', 'secrets', 'expose', 'ports', 'healthcheck']}
    for name, service in backend['services'].items()}, 'secrets': backend['secrets'],
    'volumes': backend['volumes']}, sort_keys=False, allow_unicode=True), language='yaml'))
display(Code((ROOT / 'deploy/backend/Caddyfile').read_text(encoding='utf-8'), language='caddyfile'))

# Cellule 24
display(Code(SAUVEGARDE_LINUX, language='bash'))
display({'Sauvegarde distante exécutée': False, 'Restauration distante testée': False})

# Cellule 26
app_config = json.loads((ROOT / 'app/config.json').read_text(encoding='utf-8'))
display({'Heure de veille': app_config['heure_veille'], 'Fuseau': app_config['timezone'],
         'Stockage du marqueur': app_config['runtime_path'] + '/veille_quotidienne.json'})
display(Code(extrait('src/pharmasupply/application/jobs.py', fonction='ensure_daily'), language='python'))
# Boucle légère ; la synchronisation elle-même reste assurée par les services existants.
display(Code(extrait('src/pharmasupply/application/scheduler.py', fonction='main'), language='python'))

# Cellule 28
source_index = extrait('src/pharmasupply/pharmasentinel/veille_index.py', fonction='actualiser_index')
lines = source_index.splitlines()
start = next(i for i, line in enumerate(lines) if 'vectors = encoder.encoder' in line)
stop = next(i for i, line in enumerate(lines) if 'tokens_old = ' in line)
display(Code('\n'.join(lines[start:stop]), language='python'))
pointer = json.loads((ROOT / 'data/metadata/pharmasentinel_veille23_courant.json').read_text(encoding='utf-8'))
veille = json.loads((ROOT / pointer['dossier'] / 'bilan.json').read_text(encoding='utf-8'))
display({'Date du passage observé': veille['date_fin_utc'], 'Documents ajoutés': veille['documents_ajoutes'],
         'Documents mis à jour': veille['documents_mis_a_jour'], 'Doublons évités': veille['doublons_evites'],
         'Index': veille['index'], 'Nouvelle collecte déclenchée par cette cellule': False})
persistance = json.loads((ROOT / 'reports/decision28/persistance.json').read_text(encoding='utf-8'))
display({'Contrôle de redémarrage déjà exécuté': persistance['reussi'],
         'Tableau conservé': persistance['tableau_identique'], 'Redémarrage relancé ici': False})

# Cellule 31
locaux = controles_locaux()
display(pd.DataFrame(locaux))
# Métadonnées du moteur Docker seulement : aucune mesure de performance.
from pharmasupply.application.deploiement import DockerValidation
docker = DockerValidation(ROOT)
try:
    ressources = json.loads(docker.capture(['info', '--format',
        '{"CPU":{{.NCPU}},"RAM_octets":{{.MemTotal}},"Architecture":"{{.Architecture}}"}']))
    ressources['RAM_Gio'] = round(ressources.pop('RAM_octets') / 1024**3, 2)
except Exception:
    ressources = {'État': 'Métadonnées Docker indisponibles'}
display(ressources)

# Cellule 33
# Ces GET ne créent ni application, ni serveur, ni résultat de modèle.
publics = controles_publics()
display(pd.DataFrame(publics))
display({'Publication GitHub exécutée': False, 'Serveur payant créé': False,
         'Tests des modèles relancés': False, 'Connexion SSH ouverte': False})

# Cellule 35
hebergement = json.loads((RAPPORTS / 'hebergement.json').read_text(encoding='utf-8'))
offres = pd.DataFrame(hebergement['options'])
display(offres[['Fournisseur', 'Offre', 'Prix mensuel', 'CPU', 'RAM', 'Stockage']])
display(offres[['Offre', 'Limites', 'Compatibilité', 'Vérification']])
print(hebergement['supplements'])
for item in hebergement['sources']:
    display(Markdown(f"[{item['titre']}]({item['url']})"))

# Cellule 38
bilan = pd.DataFrame([
    {'Catégorie': 'Préparé et validé localement', 'Résultat': 'Archives contrôlées, trois modules inclus, configuration et connectivité locales vérifiées'},
    {'Catégorie': 'Publié et validé sur Internet', 'Résultat': 'Aucune nouvelle publication réalisée ; consulter les contrôles publics ci-dessus'},
    {'Catégorie': 'Non exécuté / à configurer', 'Résultat': 'GitHub, serveur autorisé, DNS, certificat réel, secrets distants, transferts et sauvegardes'}])
display(bilan)
rapport = {'date_execution': date_execution, 'archives': archives, 'git': etat_git,
    'transfert': transfert, 'controles_locaux': locaux, 'controles_publics': publics,
    'deploiement_execute': False, 'git_push_execute': False, 'depense_engagee': False,
    'entrainement_ou_benchmark_execute': False, 'collecte_ou_reencodage_execute': False}
(RAPPORTS / 'verification.json').write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding='utf-8')
print('Compte rendu enregistré dans reports/deploiement26/verification.json')
