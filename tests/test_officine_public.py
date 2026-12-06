"""Protections de la démonstration publique, sans modèles ni collecte."""
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest



SCRIPT = '''
import streamlit as st
from io import BytesIO
from unittest.mock import patch, Mock
from app.officine import officine
api = Mock(); api.decision.return_value = {'lignes': []}
upload = BytesIO(('cip13;stock;ventes_30j;delai_fournisseur_j\\n3400949497294;' + str(st.session_state.get('test_stock',10)) + ';60;7\\n').encode())
upload.name = 'fictif.csv'
uploaded = upload if st.session_state.get('test_generation',0) == st.session_state.get('officine_generation',0) else None
with patch('app.officine._references_publiques', return_value={'medicaments': [], 'alertes': []}), patch('app.ui.runtime', return_value=api), patch('streamlit.file_uploader', return_value=uploaded):
    officine()
st.session_state['test_api_calls'] = [str(x) for x in api.mock_calls]
'''


def test_consentement_effacement_reimport_et_deux_sessions(monkeypatch):
    monkeypatch.setenv('PHARMASUPPLY_DEPLOYMENT', 'public')
    first, second = AppTest.from_string(SCRIPT), AppTest.from_string(SCRIPT)
    second.session_state['test_stock'] = 200
    for page in [first, second]:
        page.run()
        assert not page.exception and not page.dataframe
        assert page.session_state['test_api_calls'] == []
        page.checkbox(key='officine_confirmation').check().run()
        assert not page.exception and page.dataframe
    assert first.session_state['officine_lignes'][0]['stock'] == 10
    assert second.session_state['officine_lignes'][0]['stock'] == 200
    assert first.session_state['test_api_calls'] == ['call.decision()']
    first.button[0].click().run()
    assert not first.exception and not first.dataframe
    assert 'officine_lignes' not in first.session_state
    assert not first.checkbox(key='officine_confirmation').value
    first.run()
    assert not first.dataframe and 'officine_lignes' not in first.session_state
    assert second.session_state['officine_lignes'][0]['stock'] == 200
    first.session_state['test_generation'] = first.session_state['officine_generation']
    first.session_state['test_stock'] = 42
    first.checkbox(key='officine_confirmation').check().run()
    assert first.session_state['officine_lignes'][0]['stock'] == 42
    first.checkbox(key='officine_confirmation').uncheck().run()
    assert not first.exception and not first.dataframe
    assert 'officine_lignes' not in first.session_state


def test_effacement_supprime_fichiers_de_la_seule_session(monkeypatch):
    from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
    from streamlit.runtime.uploaded_file_manager import UploadedFileRec
    from types import SimpleNamespace
    from app.officine import effacer_donnees
    manager = MemoryUploadedFileManager('/upload')
    manager.add_file('a', UploadedFileRec('id-a', 'a.csv', 'text/csv', b'fictif-a'))
    manager.add_file('b', UploadedFileRec('id-b', 'b.csv', 'text/csv', b'fictif-b'))
    state = {'officine_lignes': [{'stock': 10}], 'officine_fichier_0': b'fictif',
             'officine_confirmation': True, 'navigation': 'Smart Reorder'}
    with patch('streamlit.runtime.scriptrunner.get_script_run_ctx', return_value=SimpleNamespace(
        session_id='a', uploaded_file_mgr=manager)), patch.object(st, 'session_state', state):
        effacer_donnees()
    assert not manager.get_files('a', ['id-a'])
    assert manager.get_files('b', ['id-b'])[0].data == b'fictif-b'
    assert state == {'navigation': 'Smart Reorder', 'officine_generation': 1}


def test_sans_confirmation_aucune_lecture_du_fichier(monkeypatch):
    monkeypatch.setenv('PHARMASUPPLY_DEPLOYMENT', 'public')
    with patch('app.officine.importer', side_effect=AssertionError('Import interdit')):
        page = AppTest.from_string(SCRIPT).run()
    assert not page.exception and not page.dataframe


def test_frontend_sans_imports_lourds():
    from pathlib import Path
    requirements = (Path(__file__).resolve().parents[1] / 'cloud/requirements.txt').read_text()
    assert 'openpyxl==3.1.5' in requirements
    assert not any(x in requirements for x in ['torch', 'transformers', 'peft', 'fastapi'])
