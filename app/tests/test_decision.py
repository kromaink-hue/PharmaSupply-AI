"""Contrats du tableau de bord Smart Reorder."""

from types import SimpleNamespace

import pandas as pd
import pytest

from app.decision import filtrer, table_affichage
from pharmasupply.application import decision as service
from pharmasupply.application.jobs import ecrire
from pharmasupply.pharmademand.actualisation import echeances
from pharmasupply.referentiels.atc3 import NOMS


def test_tableau_erreur_api_est_masquee(monkeypatch):
    from unittest.mock import Mock
    from streamlit.testing.v1 import AppTest
    from front import ui
    from front.client import ApiError

    client = Mock()
    client.decision.side_effect = ApiError("API HTTP 500 : detail technique prive")
    monkeypatch.setattr(ui, "runtime", lambda: client)
    interface = AppTest.from_string("from app.decision import tableau\ntableau()").run()

    assert not interface.exception
    assert len(interface.error) == 1
    assert "indisponible" in interface.error[0].value
    assert "detail technique prive" not in str(interface)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    state = {**echeances('2026-12-05'), 'empreinte_sources':'docs-test', 'empreinte_previsions':'forecast-test'}
    manager = SimpleNamespace(folder=tmp_path/'jobs', runtime=tmp_path/'runtime', calls=[])
    manager.folder.mkdir();manager.runtime.mkdir()
    manager.submit = lambda kind, params: manager.calls.append((kind,params)) or 'new-job'
    monkeypatch.setattr(service,'actualite',lambda root:state)
    monkeypatch.setattr(service,'contexte',lambda root,code:{'alertes':[], 'couverture_complete':False,
        'date_fichier':'2026-12-03','consulte_le':'2026-12-05T00:00:00Z','associations_non_resolues':49})
    monkeypatch.setattr(service,'bilan_veille',lambda root:{'erreurs_documents':1})
    return tmp_path,manager,state


def completed(setup, code='R06A', service_kind='demand'):
    root,manager,state=setup
    name='fixture-'+service_kind
    params={'date_reference':state['date_reference'],'empreinte_sources':state['empreinte_previsions'] if service_kind=='demand' else state['empreinte_sources'],
            'mode':'actuel','classes':[code],'atc3':code}
    job={'id':name,'service':service_kind,'statut':'termine','parametres':params,'creation':'2026-12-05T00:00:00Z'}
    ecrire(manager.folder/name/'job.json',job)
    if service_kind=='demand':
        path=manager.folder/name/'prevision';path.mkdir()
        pd.DataFrame([{'atc3':code, 'horizon':r['horizon'],'mois_cible':r['mois_cible'],'date_reference':state['date_reference'],
                      'prevision_boites':100.,'derniere_consommation_connue':'2026-07'} for r in state['echeances']]).to_parquet(path/'previsions.parquet')
        pd.DataFrame([{'atc3':code,'periode':pd.Timestamp('2026-01-01'),'nombre_boites':100.}]).to_parquet(path/'historique_affichage.parquet')
    return job


def test_tableau_seize_classes_sans_generation(setup):
    root,manager,state=setup
    result=service.tableau_bord(root,manager)
    assert len(result['lignes'])==16 and not manager.calls
    assert result['indicateurs']['indeterminee']==16
    assert result['qualite']['associations_non_resolues']==49
    assert not any(r['alertes_verifiees'] for r in result['lignes'])


def test_ne_demande_que_previsions_manquantes(setup):
    completed(setup)
    root,manager,state=setup
    result=service.completer_previsions(root,manager)
    assert len(result['classes_demandees'])==15 and 'R06A' not in result['classes_demandees']
    assert len(manager.calls)==1 and manager.calls[0][0]=='demand'


def test_cache_persistant_et_invalidation_des_sources(setup):
    root,manager,state=setup
    completed(setup)
    a=service.detail(root,manager,'R06A')
    b=service.detail(root,manager,'R06A')
    assert a==b and len(a['previsions'])==3 and not manager.calls
    state['empreinte_sources']='nouveaux-documents'
    c=service.detail(root,manager,'R06A')
    assert c['empreinte']!=a['empreinte'] and c['previsions']==a['previsions']
    state['date_reference']='2026-12-06'
    assert not service.detail(root,manager,'R06A')['previsions']


def test_gemma_indisponible_garde_previsions_et_regles(setup):
    completed(setup)
    root,manager,state=setup
    job=completed(setup,service_kind='sentinel');job['statut']='echec'
    ecrire(manager.folder/job['id']/'job.json',job)
    result=service.detail(root,manager,'R06A')
    assert result['etat_documentaire']=='indisponible' and result['synthese_documentaire'] is None
    assert len(result['previsions'])==3 and result['vigilance']=='indéterminée' and not manager.calls


def test_filtres_ne_confondent_pas_absence_et_hausse(setup):
    root,manager,state=setup
    rows=service.tableau_bord(root,manager)['lignes']
    assert len(filtrer(rows,['indéterminée'],False,False,3))==16
    assert not filtrer(rows,['indéterminée'],True,False,3)
    assert not filtrer(rows,['indéterminée'],False,True,3)
    assert 'mars 2027' in ' '.join(table_affichage(rows,state['echeances']).columns)
