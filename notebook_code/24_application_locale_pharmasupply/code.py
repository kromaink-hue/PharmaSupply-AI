# Cellule 2
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'app/config.json').is_file())
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
import pandas as pd
from IPython.display import display, Markdown
from pharmasupply.application.client import ApiClient
from pharmasupply.application.jobs import lire, ecrire
from app.charts import forecast_figure_static
api = ApiClient(ROOT)
api.request('GET', '/health')

# Cellule 5
from typing import Annotated
from pydantic import Field, StrictInt, field_validator
from pharmasupply.application.schemas import Entree

class Prevision(Entree):
    origine: Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
    classes: Annotated[list[Annotated[str, Field(pattern=r"^[A-Z]\d{2}[A-Z]$")]], Field(min_length=1, max_length=16)]
    horizons: Annotated[list[StrictInt], Field(min_length=1, max_length=3)] = [1, 3, 6]

    @field_validator("classes", "horizons")
    @classmethod
    def uniques(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Les sélections doivent être uniques.")
        return value

    @field_validator("horizons")
    @classmethod
    def horizons_admis(cls, value):
        if any(h not in {1, 3, 6} for h in value):
            raise ValueError("Horizons disponibles : 1, 3 et 6 mois.")
        return value

# Cellule 7
from inspect import getsource
from IPython.display import Code
from pharmasupply.application.api import create_app
backend = create_app(ROOT)
for chemin in ['/v1/catalogue', '/v1/previsions', '/v1/questions']:
    route = next(r for r in backend.routes if r.path == chemin)
    display(Code(getsource(route.endpoint), language='python'))

# Cellule 8
from pharmasupply.application.client import ApiError
try:
    api.request('POST', '/v1/previsions', json={
        'origine': '2026-06', 'classes': ['R06A'], 'horizons': [2]})
except ApiError as erreur:
    print(erreur)

# Cellule 10
demande = Prevision(origine='2026-06', classes=['R06A', 'J01C'], horizons=[1, 3, 6])
display(demande.model_dump())
couverture = api.catalogue(demande.classes, demande.horizons)
display(pd.DataFrame([{
    'Modèle principal': couverture['modele'], 'Dernier Medic’AM': couverture['dernier_mois_medicam_fichiers'],
    'Fin des calendriers': couverture['fin_calendrier'], 'Dernière origine H1/H3/H6': couverture['origine_max']
}]))

# Cellule 13
import time

def prevoir(root, params, destination):
    from pharmasupply.pharmademand.moteur import PharmaDemandEngine

    engine = PharmaDemandEngine(root)
    start = time.perf_counter()
    result = engine.forecast(params["origine"], params["classes"], params["horizons"])
    output = Path(destination) / "prevision"
    result.export(output)
    cutoff = pd.Timestamp(result.forecasts.derniere_consommation_connue.iloc[0])
    history = engine.data.frame.loc[
        engine.data.frame.atc3.isin(params["classes"]) & engine.data.frame.periode.le(cutoff)
        & engine.data.frame.periode.ge(cutoff - pd.DateOffset(months=35)),
        ["periode", "atc3", "nombre_boites"]]
    history.to_parquet(output / "historique_affichage.parquet", index=False)
    return {"dossier": output.relative_to(root).as_posix(), "lignes": len(result.forecasts),
            "modele": result.provenance["effectifs_statuts"], "secondes": time.perf_counter() - start,
            "repli": bool(result.forecasts.statut_inference.ne("chronos_ok").any())}

# Cellule 14
id_prevision = api.submit('demand', demande.model_dump())
etat_prevision = api.wait(id_prevision)
resultat = api.result(id_prevision)
previsions = pd.DataFrame(resultat['previsions'])
historique = pd.DataFrame(resultat['historique'])
historique['periode'] = pd.to_datetime(historique['periode'])
display(previsions[['atc3', 'mois_cible', 'horizon', 'prevision_boites', 'p10', 'p90', 'statut_inference']]
        .round({'prevision_boites': 0, 'p10': 0, 'p90': 0}))
display({'État': etat_prevision['statut'], 'Repli saisonnier': etat_prevision['resultat']['repli'],
         'Adaptation': resultat['provenance']['adapter_version']})

# Cellule 15
figure = forecast_figure_static(previsions, historique, 'R06A')
figure.savefig(ROOT / 'reports/application24/previsions_reelles.png', dpi=150, bbox_inches='tight')
display(figure)
import matplotlib.pyplot as plt
plt.close(figure)

# Cellule 18
controle_veille = lire(ROOT / 'reports/application24/veille_idempotence.json')
bilans = [p['bilan'] for p in controle_veille['passages']]
display(pd.DataFrame([{
    'Passage': n, 'URL candidates': b['publications_trouvees'], 'Ajouts': b['documents_ajoutes'],
    'Mises à jour': b['documents_mis_a_jour'], 'Doublons évités': b['doublons_evites'],
    'Extractions à vérifier': b['extractions_a_verifier'], 'Documents actifs': b['documents_actifs_apres']
} for n, b in enumerate(bilans, 1)]))
display({'Corpus et index inchangés au second passage': controle_veille['empreintes_inchangees'],
         'Identifiants uniques': controle_veille['aucun_doublon_identifiant']})

# Cellule 19
documents = pd.DataFrame(api.publications()['documents'])
display(documents.loc[documents.date_publication.notna(),
    ['titre', 'organisme_source', 'date_publication', 'format', 'url_officielle']].head(6))
display({'Documents consultables': len(documents),
         'Date de publication non vérifiée': int(documents.date_publication.isna().sum())})

# Cellule 23
import gc
from pharmasupply.pharmasentinel.recherche import IndexRecherche
from pharmasupply.pharmasentinel.recherche_v2 import rechercher_v2
configuration_rag = lire(ROOT / 'config/pharmasentinel/rag21_v2.json')
configuration_rag['root'] = str(ROOT)
index_courant = api.publications()['index']
index = IndexRecherche(ROOT, ROOT / index_courant)
passages, diagnostic = rechercher_v2(index,
    'Que dit le bulletin du 2 décembre 2026 sur la grippe ?', configuration_rag)
display(passages[['titre', 'organisme_source', 'url_officielle']].head(3))
del index
gc.collect()

# Cellule 25
from pharmasupply.application.services import repondre
source_gemma = getsource(repondre)
debut = source_gemma.index('        with serveur_local(config)')
fin = source_gemma.index('    if generated:', debut)
display(Code(source_gemma[debut:fin], language='python'))

# Cellule 26
id_question = api.submit('sentinel', {
    'question': 'Que dit le bulletin du 2 décembre 2026 sur la grippe ?'})
etat_question = api.wait(id_question)
reponse = api.result(id_question)
display(Markdown(reponse['reponse']))
display(pd.DataFrame(reponse['preuves_acceptees'])[
    ['source', 'titre', 'date_publication', 'phrase_source', 'url']])
display({'Gemma exécuté': reponse['generation_executee'], 'Abstention': reponse['abstention_finale'],
         'Index utilisé': reponse['index'], 'Durée totale (s)': round(reponse['secondes'], 1)})

# Cellule 28
from pharmasupply.pharmasentinel.preuves_v2 import verifier_reponse
controle = verifier_reponse(reponse['question'], reponse['reponse_brute'],
    reponse['passages_effectifs'], reponse['diagnostic'])
display({'Abstention après contrôle': controle['abstention_finale'],
         'Citations acceptées': len(controle['preuves_acceptees']), 'Alertes': controle['alertes']})
for preuve in controle['preuves_acceptees']:
    display(Markdown(f"**Source [{preuve['source']}]** : [{preuve['titre']}]({preuve['url']})"))

# Cellule 29
absence = api.result(lire(ROOT / 'reports/application24/absence_http.json')['job'])
display(Markdown('**Question hors du corpus :** ' + absence['question']))
display(Markdown(absence['reponse']))
display({'Abstention': absence['abstention_finale'], 'Gemma exécuté': absence['generation_executee']})

# Cellule 32
tests = lire(ROOT / 'reports/application24/tests_resultats.json')
parcours = lire(ROOT / 'reports/application24/parcours_reel.json')
deploiement = lire(ROOT / 'reports/application24/deploiement.json')
display(pd.DataFrame([
    {'Vérification': 'Tests unitaires, API et régressions', 'Résultat': str(tests['tests_reussis']) + ' réussis ; 2 désactivés'},
    {'Vérification': 'Parcours Streamlit → HTTP → vrais moteurs', 'Résultat': str(parcours['erreurs_streamlit']) + ' erreur Streamlit'},
    {'Vérification': 'Schéma officiel Docker Compose', 'Résultat': deploiement['compose_schema_valide']},
    {'Vérification': 'Construction et lancement Docker', 'Résultat': 'Non exécutés : Docker absent du poste'}
]))

# Cellule 34
ecrire(ROOT / 'reports/application24/notebook_execution.json', {
    'demand_job': id_prevision, 'sentinel_job': id_question,
    'index': reponse['index'], 'index_sha256': reponse['index_sha256'],
    'statut_demand': etat_prevision['statut'], 'repli': etat_prevision['resultat']['repli'],
    'generation_executee': reponse['generation_executee'], 'abstention': reponse['abstention_finale'],
    'citations': len(reponse['preuves_acceptees']), 'documents': len(documents)
})
print('Résultats de cette exécution conservés dans reports/application24/notebook_execution.json')
