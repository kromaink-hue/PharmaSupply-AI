"""Contrôles HTTP réels dans Compose, sans soumettre de calcul supplémentaire."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.deploiement import DockerValidation
from pharmasupply.application.jobs import ecrire


SCRIPT = r'''
import json
from pathlib import Path
import requests
from pharmasupply.application.client import ApiClient
from pharmasupply.application.security import api_key
root = Path('/workspace')
client = ApiClient(root)
url = client.url
headers = {'X-API-Key': api_key(root)}
catalogue = client.catalogue(['R06A', 'J01C'], [1, 3, 6])
checks = [
 {'controle': 'Sante FastAPI depuis interface', 'statut_attendu': 200,
  'statut_obtenu': requests.get(url+'/health', timeout=10).status_code},
 {'controle': 'Catalogue sans cle refuse', 'statut_attendu': 401,
  'statut_obtenu': requests.get(url+'/v1/catalogue', timeout=10).status_code},
 {'controle': 'Catalogue authentifie', 'statut_attendu': 200,
  'statut_obtenu': requests.get(url+'/v1/catalogue', headers=headers, timeout=10).status_code},
 {'controle': 'Horizon invalide refuse par Pydantic', 'statut_attendu': 422,
  'statut_obtenu': requests.post(url+'/v1/previsions', headers=headers, timeout=10,
        json={'classes':['R06A'],'horizons':[2],'origine':catalogue['origine_max']}).status_code}
]
veille = client.veille()
checks.append({'controle':'Planification Europe/Paris 07:30',
              'statut_attendu':'07:30 Europe/Paris',
              'statut_obtenu':veille['heure']+' '+veille['timezone']})
print(json.dumps({'controles':checks,'api_url':url,'catalogue':catalogue,
                  'declenchement_07h30_observe':False}))
'''

RAG = r'''
import json
from pathlib import Path
from pharmasupply.application.jobs import lire
from pharmasupply.application.services import corpus_courant
from pharmasupply.pharmasentinel.recherche import IndexRecherche
from pharmasupply.pharmasentinel.recherche_v2 import rechercher_v2
root = Path('/workspace')
pointer = corpus_courant(root)
config = lire(root/'config/pharmasentinel/rag21_v2.json')
config.update(root=str(root), index_path=pointer['index'])
index = IndexRecherche(root, root/pointer['index'])
question = 'Que dit le bulletin du 2 decembre 2026 sur la grippe ?'
passages, diagnostic = rechercher_v2(index, question, config)
print(json.dumps({'index':pointer['index'], 'question':question,
    'passages_retournes':len(passages), 'methodes':sorted(passages.methode.unique().tolist()),
    'diagnostic':diagnostic, 'apres_recreation':True,
    'resultats':json.loads(passages[['titre','url_officielle','rang','score']].head(3).to_json(orient='records'))}))
'''


def verifier():
    docker = DockerValidation(ROOT)
    report = docker.exec_json("interface", SCRIPT)
    report["reussi"] = all(row["statut_obtenu"] == row["statut_attendu"] for row in report["controles"])
    ecrire(docker.folder / "routes_reelles.json", report)
    rag = docker.exec_json("api", RAG, timeout=180)
    rag["reussi"] = rag["passages_retournes"] > 0 and rag["methodes"] == ["hybride"]
    ecrire(docker.folder / "rag_apres_recreation.json", rag)
    report["reussi"] = report["reussi"] and rag["reussi"]
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == "__main__":
    raise SystemExit(0 if verifier()["reussi"] else 1)
