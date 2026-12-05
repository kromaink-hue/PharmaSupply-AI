"""Parcours réel Smart Reorder : API, Streamlit et résultats des moteurs existants."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('PHARMASUPPLY_ROOT', Path.cwd()))
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from streamlit.testing.v1 import AppTest
from pharmasupply.application.client import ApiClient

PREVIOUS_VEILLE = None


def verifier():
    api = ApiClient(ROOT)
    initial = api.decision()
    prepared = api.preparer_decision()
    second = api.preparer_decision()
    for job_id in set(prepared['ids']+second['ids']):
        task=api.wait(job_id)
        assert task['statut']=='termine',task
    dashboard=api.decision()
    assert len(dashboard['lignes'])==16 and dashboard['indicateurs']['previsions_disponibles']==16
    targets={x['horizon']:x['mois_cible'] for x in dashboard['echeances']}
    for row in dashboard['lignes']:
        assert len(row['previsions'])==3
        assert all(p['statut_inference']=='chronos_ok' and p['mois_cible']==targets[p['horizon']] for p in row['previsions'])
        assert row['vigilance'] in {'élevée','modérée','faible','indéterminée'}
    assert not api.preparer_decision()['classes_demandees']
    reusable=[r['atc3'] for r in dashboard['lignes'] if r['documentaire_disponible']]
    cached=None
    if reusable:
        code='J01C' if 'J01C' in reusable else reusable[0]
        a=api.detail_decision(code)['documentaire_job']
        assert api.documentaire_classe(code)==a and api.documentaire_classe(code)==a
        cached=a
    app=AppTest.from_file(str(ROOT/'app/streamlit_app.py'),default_timeout=90)
    if PREVIOUS_VEILLE:
        app.session_state['ouverture_veille']=PREVIOUS_VEILLE
    app.run()
    app.radio(key='navigation').set_value('Smart Reorder').run()
    assert not app.exception
    assert len(app.dataframe[0].value)==16
    app.checkbox(key='decision_alertes').check().run()
    expected=sum(r['alertes_verifiees']>0 for r in dashboard['lignes'])
    assert len(app.dataframe[0].value)==expected
    app.checkbox(key='decision_alertes').uncheck().run()
    app.checkbox(key='decision_hausse').check().run()
    app.selectbox(key='decision_horizon').set_value(6).run()
    expected=sum(any(e['horizon']==6 and e['variation_pct'] is not None and e['variation_pct']>0 for e in r['evolutions']) for r in dashboard['lignes'])
    assert (len(app.dataframe[0].value) if app.dataframe else 0)==expected
    app.checkbox(key='decision_hausse').uncheck().run()
    app.multiselect(key='decision_niveaux').set_value([]).run()
    assert not app.exception and any('Aucune classe' in x.value for x in app.info)
    app.multiselect(key='decision_niveaux').set_value(['élevée','modérée','faible','indéterminée']).run()
    app.selectbox(key='classe_decision').set_value('J01C').run()
    assert not app.exception and any(x.value=='Conclusion' for x in app.subheader)
    detail=api.detail_decision('J01C')
    assert detail['recommandations'] and detail['previsions']
    app.button(key='decision_demand').click().run()
    assert not app.exception and app.session_state['navigation']=='PharmaDemand'
    assert app.selectbox(key='classe_graphique').value=='J01C'
    app.radio(key='navigation').set_value('Smart Reorder').run()
    app.selectbox(key='classe_decision').set_value('J01C').run()
    app.button(key='decision_sentinel').click().run()
    assert not app.exception and app.session_state['navigation']=='PharmaSentinel'
    assert app.selectbox(key='classe_sentinel').value=='J01C'
    assert not app.code
    return {'reussi':True,'date_reference':dashboard['date_reference'],'echeances':dashboard['echeances'],
        'tableau':dashboard, 'detail':detail,'preparation':prepared,'double_soumission':second,
        'synthese_gemma_reutilisee':cached,'erreurs_streamlit':0,'filtres_verifies':True,'navigation_verifiee':True,
        'mode':'AppTest dans le conteneur interface, appels HTTP et prévisions réelles ; aucune génération Gemma systématique.'}


if __name__=='__main__':
    print(json.dumps(verifier(),ensure_ascii=False))
