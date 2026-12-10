

# Application Docker

# Cellule 1
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'compose.yaml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import pandas as pd
import yaml
from IPython.display import display, Markdown, Code
from pharmasupply.application.jobs import lire
from pharmasupply.application.deploiement import DockerValidation
docker = DockerValidation(ROOT)
rapport = lire(ROOT / 'reports/deploiement25/docker_resultats.json')

## Environnement Docker

# Cellule 2
diagnostic = rapport['diagnostic']
display(pd.DataFrame([{'Vérification': nom, 'Commande': ' '.join(diagnostic[nom]['commande']),
    'Code retour': diagnostic[nom].get('code'), 'Délai dépassé': diagnostic[nom].get('delai_depasse', False)}
    for nom in ['client', 'moteur']]))
display(diagnostic.get('ressources', {'Blocage': diagnostic.get('blocage')}))

## Une image, trois services et des volumes

# Cellule 3
configuration = yaml.safe_load((ROOT / 'compose.yaml').read_text(encoding='utf-8'))
display(pd.DataFrame([{'Service': nom, 'Ports hôte': service.get('ports', []),
    'Volumes persistants': len(service.get('volumes', [])), 'Attend l’API': 'depends_on' in service}
    for nom, service in configuration['services'].items()]))
controle_configuration = docker.compose(['config', '--quiet'], 'configuration_notebook', timeout=30)
display(controle_configuration)

## Construction et démarrage

# Cellule 4
etapes = []
for nom in ['construction', 'demarrage', 'parcours_commande', 'redemarrage', 'recreation']:
    r = rapport.get(nom)
    etapes.append({'Étape': nom, 'État': 'Exécutée' if r and r.get('execute') else 'Non exécutée',
                  'Code retour': r.get('code') if r else None, 'Durée (s)': r.get('secondes') if r else None})
display(pd.DataFrame(etapes))
commandes = [' '.join(rapport[nom]['commande']) for nom in
             ['construction', 'demarrage', 'redemarrage', 'recreation'] if nom in rapport]
display(Code('\n'.join(commandes), language='shell'))
display({'Image construite': rapport.get('image_construite', False)})
if rapport.get('erreur'):
    display(Markdown('**Point à résoudre :** ' + rapport['erreur']))

## Moteurs et communication HTTP

# Cellule 5
parcours = rapport.get('parcours')
if parcours:
    display(pd.DataFrame(parcours['previsions'])[
        ['atc3', 'horizon', 'mois_cible', 'prevision_boites', 'statut_inference']])
    display({'API appelée': parcours['api_url'], 'Adaptation': parcours['adaptation'],
             'Erreurs Streamlit': parcours['erreurs_streamlit']})
    display(Markdown(parcours['reponse']['reponse']))
    for preuve in parcours['reponse']['preuves_acceptees']:
        display(Markdown(f"**Source [{preuve['source']}]** : [{preuve['titre']}]({preuve['url']})"))
    reponse = parcours['reponse']
    display(pd.DataFrame([{'Traitement': nom, 'Durée observée (s)': round(reponse[cle], 2)}
        for nom, cle in [('Recherche hybride BM25 + E5', 'recherche_secondes'),
                         ('Génération Gemma', 'generation_secondes'), ('Total PharmaSentinel', 'secondes')]]))
else:
    display(Markdown('**Inférences Docker non exécutées.** Aucun résultat local du notebook 24 n’est présenté comme une validation Docker.'))

# Cellule 6
routes_path = ROOT / 'reports/deploiement25/routes_reelles.json'
if routes_path.exists():
    routes = lire(routes_path)
    display(pd.DataFrame(routes['controles']))
else:
    display(Markdown('Contrôles HTTP complémentaires non exécutés.'))

# Cellule 7
# Un appel réel depuis le conteneur Streamlit vers le service API.
if rapport.get('tests_modeles_executes'):
    sante = docker.exec_json('interface',
        "from pathlib import Path; import json; from pharmasupply.application.client import ApiClient; "
        "print(json.dumps(ApiClient(Path('/workspace')).request('GET', '/health')))")
    display(sante)
else:
    display(Markdown('Appel interservices non exécuté.'))

# Cellule 8
display(pd.DataFrame([
    {'Contrôle': 'Parcours avec les vrais modèles', 'Exécuté et réussi': rapport.get('tests_modeles_executes', False)},
    {'Contrôle': 'Empreintes et résultats persistés', 'Exécuté et réussi': rapport.get('persistance_testee', False)},
    {'Contrôle': 'Redémarrage puis recréation', 'Exécuté et réussi': rapport.get('redemarrages_testes', False)}]))
if rapport.get('services'):
    display(pd.DataFrame(rapport['services'])[['Service', 'State', 'Health']])

## Persistance des résultats

# Cellule 9
reprise_path = ROOT / 'reports/deploiement25/reprise_resultats.json'
if reprise_path.exists():
    reprise = lire(reprise_path)
    display({'Reprise réussie': reprise['reussi'], 'Reconstruction nécessaire': reprise['construction_reexecutee'],
             'Date de vérification (Paris)': str(pd.Timestamp(reprise['date_fin_utc']).tz_convert('Europe/Paris'))})
    if reprise.get('parcours'):
        nouveaux = reprise['parcours']
        display(pd.DataFrame([
            {'Moteur après recréation': 'Chronos-2 LoRA', 'Résultat': f"{len(nouveaux['previsions'])} prévisions, sans repli",
             'Durée du service (s)': round(nouveaux['chronos_secondes'], 2)},
            {'Moteur après recréation': 'Gemma 4 + RAG hybride',
             'Résultat': f"{len(nouveaux['reponse']['preuves_acceptees'])} citation vérifiée",
             'Durée du service (s)': round(nouveaux['gemma_secondes'], 2)}]))
else:
    display(Markdown('Nouvelles inférences après recréation non exécutées.'))

# Cellule 10
veille = lire(ROOT / 'reports/deploiement25/veille_docker.json')
display(pd.DataFrame.from_dict(veille['par_source'], orient='index'))
display({'Publications trouvées': veille['publications_trouvees'],
         'Documents ajoutés': veille['documents_ajoutes'], 'Documents mis à jour': veille['documents_mis_a_jour'],
         'Doublons évités': veille['doublons_evites'], 'Extractions à vérifier': veille['extractions_a_verifier']})
rag_repris = lire(ROOT / 'reports/deploiement25/rag_apres_recreation.json')
display({'RAG hybride sur le corpus actualisé après recréation': rag_repris['reussi'],
         'Passages retournés': rag_repris['passages_retournes']})

# Cellule 11
github = lire(ROOT / 'reports/deploiement25/github_preparation.json')
display(pd.DataFrame([{'Archive': nom, 'Fichiers': len(r['fichiers']), 'Taille (Ko)': round(r['octets']/1024, 1),
    'Poids inclus': r['poids_et_donnees_inclus'], 'Publication exécutée': github['publication_executee']}
    for nom, r in github['archives'].items()]))
print((ROOT / 'cloud/requirements.txt').read_text())
display(Code((ROOT / '.streamlit/secrets.example.toml').read_text(), language='toml'))

# Cellule 12
frontend = lire(ROOT / 'reports/deploiement25/frontend_isole.json')
proxy = lire(ROOT / 'reports/deploiement25/proxy_https.json')
display(pd.DataFrame([
    {'Contrôle': 'Archive frontend : démarrage sans bibliothèques de modèles',
     'Résultat': frontend['demarrage_archive_frontend'] and not frontend['dependances_modeles_importees']},
    {'Contrôle': 'Erreurs Python au démarrage Streamlit', 'Résultat': frontend['erreurs_python_streamlit']},
    {'Contrôle': 'Configuration Caddy acceptée dans Docker', 'Résultat': proxy['code'] == 0},
    {'Contrôle': 'Inférence sur une API HTTPS distante', 'Résultat': 'Non exécutée'}]))

# Cellule 13
actifs = lire(ROOT / 'reports/deploiement25/actifs.json')
table = pd.DataFrame(actifs['groupes'])
table['Taille (Gio)'] = (table['octets'] / 1024**3).round(3)
display(table[['categorie', 'fichiers', 'Taille (Gio)']])
display(actifs['dimensionnement_propose'])

# Cellule 14
hebergement = lire(ROOT / 'reports/deploiement25/hebergement.json')
display(pd.DataFrame(hebergement['options']))
for source in hebergement['sources']:
    display(Markdown(f"[{source['titre']}]({source['url']})"))

# Cellule 15
import xml.etree.ElementTree as ET
suite = ET.parse(ROOT / 'reports/deploiement25/tests_configuration.xml').getroot().find('testsuite')
display({'Contrôles de configuration exécutés (sans inférence)': int(suite.attrib['tests']),
         'Échecs': int(suite.attrib['failures']), 'Erreurs': int(suite.attrib['errors'])})
conservation = lire(ROOT / 'reports/deploiement25/conservation.json')
display({'Fichiers protégés vérifiés par empreinte': conservation['fichiers_verifies'],
         'Notebooks précédents, modèles et calculs inchangés': conservation['inchanges']})

# Cellule 16
reprise_validee = not reprise_path.exists() or reprise['reussi']
statut = 'réussie' if rapport.get('reussi') and reprise_validee else 'incomplète'
display(Markdown(f"**Validation Docker : {statut}.** Image construite : {rapport.get('image_construite', False)} ; "
    f"tests des modèles exécutés : {rapport['tests_modeles_executes']} ; persistance vérifiée : {rapport['persistance_testee']}."))
display(Markdown('**Mise en ligne publique : préparée, non déployée.** Aucun hébergement payant engagé.'))
## Séparation du front et du backend
### Ressources et périmètre des mesures
## Services et résultats persistants

