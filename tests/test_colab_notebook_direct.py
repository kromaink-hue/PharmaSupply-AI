import ast
import importlib.util
from pathlib import Path


def builder():
    path=Path(__file__).resolve().parents[1]/'scripts/preparer_colab27_v2.py'
    spec=importlib.util.spec_from_file_location('builder_direct',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_cellules_gpu_et_entrainement_demarrent_sans_interrupteur():
    book=builder().notebook('fixture.zip','0'*64,'test')
    cells=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
    for text in cells:ast.parse(text)
    for old in ['AUTORISER_GPU','CONFIRMER_ENTRAINEMENT','LANCER_BACKTEST','EXPORTER_RESULTATS']:
        assert old not in '\n'.join(cells)
    calls=[]
    class FakeRunner:
        TOKEN='test'
        def gpu_check(self,bundle):calls.append('gpu');return {'synthetic_test':1}
        def train(self,bundle,output,windows,confirm,resume):
            assert windows==[12,24] and confirm=='test' and resume
            calls.append('train');return {'synthetic_test':1}
    import json
    namespace={'runner':FakeRunner(),'BUNDLE':Path('fixture'),'OUTPUT':Path('out'),'FENETRES':[12,24],'json':json}
    exec(compile(cells[4],'gpu','exec'),namespace)
    exec(compile(cells[5],'train','exec'),namespace)
    assert calls==['gpu','train']  # Appels simulés ; aucun modèle ou optimiseur créé.


def test_backtest_et_export_sont_des_cellules_directes():
    cells=[''.join(c['source']) for c in builder().notebook('fixture.zip','0'*64,'test')['cells'] if c['cell_type']=='code']
    for index,method in [(6,'evaluate'),(7,'export_results')]:
        tree=ast.parse(cells[index])
        assert not any(isinstance(n,ast.If) for n in tree.body)
        assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr==method for n in ast.walk(tree))
    assert 'metriques.csv' in cells[6] and 'R06A.csv' in cells[6]
