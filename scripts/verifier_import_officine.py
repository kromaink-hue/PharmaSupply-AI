"""Parcours AppTest dans Docker, fichiers fictifs et vrais GET FastAPI seulement.

Le sélecteur de fichier est injecté : aucun navigateur ni transfert HTTP
d'upload n'est simulé comme ayant été testé.
"""
import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import requests
from openpyxl import Workbook
from streamlit.testing.v1 import AppTest

from app.officine import _references_publiques
from app.ui import runtime


def main():
    public = os.environ.get('TEST_OFFICINE_PUBLIC') == '1'
    local_transport = os.environ.get('TEST_OFFICINE_LOCAL_TRANSPORT') == '1'
    api = runtime()
    reference = api.referentiel_cip13()
    national_classes = len(api.decision()['lignes'])
    assert national_classes == 16
    medicine = next(m for m in reference['medicaments'] if m.get('atc3') == 'N02B')
    cip = medicine['cip13']
    csv = f'cip13;nom;stock;ventes_30j;delai_fournisseur_j\n{cip};DEMONSTRATION FICTIVE;10;60;7\n'.encode()
    book = Workbook()
    book.active.append(['cip13', 'nom', 'stock', 'ventes_30j', 'delai_fournisseur_j'])
    book.active.append([cip, 'DEMONSTRATION FICTIVE', 10, 60, 7])
    stream = io.BytesIO(); book.save(stream)
    # EAN13 valide mais non présent dans la BDPM : distinct du CIP mal formé.
    unknown = next(str(i) + str((-sum(int(c)*(1 if j%2==0 else 3) for j,c in enumerate(str(i))))%10)
                   for i in range(100000000000, 100000000010))
    assert unknown not in {m['cip13'] for m in reference['medicaments']}
    cases = [('xlsx', stream.getvalue(), 'fictif.xlsx', True), ('csv', csv, 'fictif.csv', True),
             ('colonnes', b'nom;stock\nfictif;10\n', 'fictif.csv', False),
             ('cip_inconnu', csv.replace(cip.encode(), unknown.encode()), 'fictif.csv', True),
             ('stock_invalide', csv.replace(b';10;', b';-10;'), 'fictif.csv', False),
             ('vide', b'', 'fictif.xlsx', False), ('corrompu', b'not an xlsx', 'fictif.xlsx', False)]
    script = '''
import streamlit as st
from io import BytesIO
from unittest.mock import patch
from app.officine import officine
from app.decision import decision
upload = BytesIO(st.session_state['test_bytes']); upload.name = st.session_state['test_name']
with patch('streamlit.file_uploader', return_value=None if st.session_state.get('officine_generation',0) else upload):
    with patch('app.decision.tableau'):
        decision()
'''
    if local_transport:
        # Préproduction fonctionnelle : vrais GET locaux, pas de TLS prétendu.
        import builtins
        builtins._test_officine_api = api
        script = script.replace('        decision()', "        import builtins\n        with patch('app.ui.runtime', return_value=builtins._test_officine_api):\n            decision()")
    results = []
    calls = []
    original = requests.request
    def request(method, url, **kwargs):
        assert method == 'GET', 'Un envoi au backend est interdit dans ce parcours'
        assert not kwargs.get('json') and not kwargs.get('data') and not kwargs.get('files')
        calls.append((method, url.split('/v1/')[-1]))
        return original(method, url, **kwargs)
    with patch('requests.request', side_effect=request):
        if public:
            os.environ['PHARMASUPPLY_DEPLOYMENT'] = 'public'
            runtime.clear()
        for label, data, name, valid in cases:
            _references_publiques.clear()
            page = AppTest.from_string(script, default_timeout=60)
            page.session_state['test_bytes'] = data
            page.session_state['test_name'] = name
            if public:
                page.secrets['PHARMASUPPLY_API_URL'] = os.environ['TEST_OFFICINE_API_URL']
                page.secrets['PHARMASUPPLY_API_KEY'] = Path(os.environ['PHARMASUPPLY_API_KEY_FILE']).read_text().strip()
                page.session_state['officine_confirmation'] = True
            page.run()
            page.radio(key='mode_smart_reorder').set_value('Mon officine').run()
            assert not page.exception, str(page.exception)
            if valid:
                table = page.dataframe[0].value
                assert table.iloc[0]['Stock (boîtes)'] == 10
                assert table.iloc[0]['Couverture (jours)'] == 5
                visible = '\n'.join(str(x.value) for x in page.markdown)
                assert 'envisager un réapprovisionnement' in visible
                if label == 'cip_inconnu':
                    assert 'non établie' in visible
                else:
                    assert page.session_state['officine_lignes'][0]['cip13'] == cip
                    assert any(m.label == 'Associations ATC établies' and m.value == '1' for m in page.metric), str([
                        (m.label, m.value) for m in page.metric]) + str([w.value for w in page.warning])
                    assert len(page.dataframe) >= 2, 'Contexte national absent'
            else:
                assert page.error and not page.dataframe
            results.append({'cas': label, 'validation': 'ok'})
    print(json.dumps({'environnement': 'Docker AppTest public' if public else 'Docker AppTest local',
        'transport_api': 'HTTP local réel' if local_transport or not public else 'HTTPS distant',
        'classes_nationales': national_classes,
        'cas': results, 'cip13': cip, 'atc3': 'N02B', 'stock_fictif': 10,
        'ventes_30j_fictives': 60, 'couverture_jours': 5, 'delai_jours': 7,
        'recommandation': 'réapprovisionnement à vérifier', 'api_get_uniquement': sorted(set(calls)),
        'imports_ia': [n for n in ['torch', 'transformers', 'peft'] if n in sys.modules]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
