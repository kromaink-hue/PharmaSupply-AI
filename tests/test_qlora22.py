import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from pharmasupply.pharmasentinel.colab22 import (
    archiver_resultats,
    verifier_archive_extraite,
)
from pharmasupply.pharmasentinel.dataset22 import (
    ecrire_jsonl,
    groupes_documents,
    lire_jsonl,
    preparer_dataset,
)
from pharmasupply.pharmasentinel.documents_v2 import normaliser
from pharmasupply.pharmasentinel.gemma_rag import ecrire, lire
from pharmasupply.pharmasentinel.preuves_v2 import verifier_reponse
from pharmasupply.pharmasentinel.qlora22 import evaluer_predictions, resume_revue

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/pharmasentinel/qlora22_preparation_v1'


def test_versions_html_pdf_et_semaines_sont_groupees_correctement():
    frame=pd.DataFrame([
        {'document_id':'a','titre':'Bulletin','organisme_source':'sentinelles','periode_reference':'semaine 1 de 2026','url_officielle':'https://example.org/1'},
        {'document_id':'b','titre':'Bulletin','organisme_source':'sentinelles','periode_reference':'semaine 1 de 2026','url_officielle':'https://example.org/1.pdf'},
        {'document_id':'c','titre':'Bulletin','organisme_source':'sentinelles','periode_reference':'semaine 2 de 2026','url_officielle':'https://example.org/2'},
    ])
    groups=groupes_documents(frame)
    assert groups['a']==groups['b']
    assert groups['a']!=groups['c']


def test_aucun_document_ni_question_de_test_dans_apprentissage():
    sets={s:lire_jsonl(DATA/(s+'.jsonl')) for s in ['train','validation','test']}
    docs={s:{d for r in rows for d in r['document_ids']} for s,rows in sets.items()}
    questions={s:{normaliser(r['question']) for r in rows} for s,rows in sets.items()}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert docs[a].isdisjoint(docs[b])
        assert questions[a].isdisjoint(questions[b])


def test_groupes_de_documents_et_anciens_contextes_restent_hors_train():
    table=pd.read_csv(DATA/'documents_partitions.csv').set_index('document_id')
    train_docs={d for r in lire_jsonl(DATA/'train.jsonl') for d in r['document_ids']}
    old=lire(ROOT/'data/processed/pharmasentinel/gemma21_rag_v2_finale/reponses.json')
    old_groups={table.loc[p['document_id'],'groupe'] for r in old for p in r['passages_effectifs']}
    assert not old_groups.intersection(table.loc[list(train_docs),'groupe'])
    by_split={s:set(table.loc[[d for r in lire_jsonl(DATA/(s+'.jsonl')) for d in r['document_ids']],'groupe'])
              for s in ['train','validation','test']}
    assert by_split['train'].isdisjoint(by_split['test'])
    assert by_split['validation'].isdisjoint(by_split['test'])


@pytest.mark.parametrize('split',['train','validation','test'])
def test_cibles_sft_sont_json_et_compatibles_avec_controleur_v2(split):
    examples=lire_jsonl(DATA/(split+'.jsonl'))
    assert len({r['case_id'] for r in examples})==len(examples)
    for r in examples:
        target=r['completion'][0]['content']
        assert json.loads(target)==r['target']
        checked=verifier_reponse(r['question'],target,r['passages'],r['diagnostic'])
        assert checked['abstention_finale']==(not r['repondable']),r['case_id']
        if r['repondable']:
            assert checked['preuves_acceptees']


def test_plusieurs_types_de_preuves_sans_reprendre_les_anciennes_questions():
    train=lire_jsonl(DATA/'train.jsonl')
    assert {'taux','dosage','date','citation','comparaison','abstention_contexte_absent'}.issubset({r['type'] for r in train})
    old={normaliser(q['question']) for q in lire(ROOT/'config/pharmasentinel/questions_rag_v2.json')['questions']}
    assert not old.intersection(normaliser(r['question']) for r in train)


def test_protocole_compare_meme_base_et_pas_gguf_contre_nf4():
    cfg=lire(ROOT/'config/pharmasentinel/qlora22_v1.json')
    assert cfg['model_id']=='google/gemma-4-E2B-it'
    assert len(cfg['model_revision'])==40
    assert cfg['max_new_tokens']==lire(ROOT/'config/pharmasentinel/rag21_v2.json')['max_tokens']
    source=(ROOT/'src/pharmasupply/pharmasentinel/qlora22.py').read_text(encoding='utf-8')
    assert 'model.disable_adapter()' in source
    assert 'modules_to_save' not in cfg


def test_archive_portable_sans_bruts_poids_ni_recalcul_embeddings(tmp_path):
    archive=DATA/'pharmasentinel22_colab.zip'
    with zipfile.ZipFile(archive) as bundle:
        names=bundle.namelist()
        assert all(n.startswith('PharmaSentinel22/') for n in names)
        assert not any('/raw/' in n or '/models/' in n or n.endswith('.env') for n in names)
        assert not any(n.endswith('embeddings.npy') for n in names)
        bundle.extractall(tmp_path)
    root=tmp_path/'PharmaSentinel22'
    assert verifier_archive_extraite(root)
    assert preparer_dataset(root)==root/'data/processed/pharmasentinel/qlora22_preparation_v1'


def test_notation_stricte_et_relecture_restent_distinctes(tmp_path):
    cases=[{'case_id':'fixture','question':'Question de test','repondable':True,
        'preuves_reference':[{'document_id':'doc_test','quote':'42 unités'}]}]
    predictions=[]
    for name,abstain in [('original_nf4',True),('qlora_nf4',False)]:
        predictions.append({'case_id':'fixture','condition':name,'abstention_finale':abstain,
            'preuves_acceptees':[] if abstain else [{'source':'S1','phrase_source':'La mesure indique 42 unités.'}],
            'passages':[{'citation':'S1','document_id':'doc_test'}],
            'reponse':'Abstention.' if abstain else 'La mesure indique 42 unités. [S1]',
            'generation_secondes':1.,'alertes':[]})
    (tmp_path/'gpu').mkdir()
    ecrire_jsonl(tmp_path/'test.jsonl',cases)
    ecrire(tmp_path/'gpu/predictions_test.json',predictions)
    scores=evaluer_predictions(cases,predictions,tmp_path).set_index('condition')
    assert scores.loc['original_nf4','correctes_reference_stricte']==0
    assert scores.loc['qlora_nf4','correctes_reference_stricte']==1
    assert resume_revue(tmp_path) is None
    path=tmp_path/'gpu/revue_a_completer.csv'
    review=pd.read_csv(path)
    review['exactitude_revue_sur_2']=[0,2]
    review['citations_entierement_etayees']=[None,True]
    review['erreur_temporelle_confirmee']=[False,False]
    review.to_csv(path,index=False)
    manual=resume_revue(tmp_path).set_index('condition')
    assert manual.loc['qlora_nf4','citations_entierement_etayees']==1


def test_aucun_retour_gpu_sans_entrainement(tmp_path):
    assert archiver_resultats(tmp_path) is None
    assert not (tmp_path/'qlora22_resultats_gpu.zip').exists()


def test_retour_colab_conserve_adaptateur_provenance_et_empreintes(tmp_path):
    # Fichiers artificiels limités à ce test d'archivage, sans modèle ni score réel.
    out=tmp_path/'data/processed/pharmasentinel/qlora22_preparation_v1'
    ecrire(out/'gpu/entrainement.json',{'fixture':True})
    ecrire(out/'gpu/adaptateur_lora/adapter_config.json',{'fixture':True})
    ecrire(out/'gpu/checkpoints/checkpoint-1/trainer_state.json',{'fixture':True})
    ecrire(out/'manifest.json',{'contrat':{'fixture':True}})
    ecrire(out/'contenu_archive.json',{'fichiers':{}})
    for name in ['qlora22_v1.json','rag21_v2.json']:
        ecrire(tmp_path/'config/pharmasentinel'/name,{'fixture':True})
    target=archiver_resultats(out,racine=tmp_path)
    with zipfile.ZipFile(target) as bundle:
        names=set(bundle.namelist())
        assert 'gpu/adaptateur_lora/adapter_config.json' in names
        assert 'preparation/manifest.json' in names
        assert 'configuration/rag21_v2.json' in names
        assert not any('checkpoints' in name for name in names)
        manifest=json.loads(bundle.read('retour_projet.json'))
        assert manifest['evaluation_presente'] is False
        assert manifest['dossier_destination']=='data/processed/pharmasentinel/qlora22_preparation_v1'
        for name,expected in manifest['fichiers'].items():
            assert hashlib.sha256(bundle.read(name)).hexdigest()==expected


def test_cellule_initialisation_retrouve_projet_apres_redemarrage(tmp_path):
    with zipfile.ZipFile(DATA/'pharmasentinel22_colab.zip') as bundle:
        bundle.extractall(tmp_path)
    root=tmp_path/'PharmaSentinel22'
    notebook=lire(ROOT/'notebooks/22_finetuning_qlora_gemma4.ipynb')
    source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'
                and 'from pharmasupply.pharmasentinel.dataset22 import' in ''.join(c['source']))
    source=source.replace('"/content/PharmaSentinel22"',repr(str(root)))
    # Un nouveau processus ne conserve ni racine ni sys.path du notebook précédent.
    # Le GPU est désactivé uniquement dans ce test : seul ce refus explicite est attendu.
    code='''import sys
import torch
import IPython.display
from pathlib import Path
torch.cuda.is_available=lambda:False
IPython.display.display=lambda *args:None
source=sys.argv[1]
ns={}
try:
    exec(source,ns)
except RuntimeError as error:
    assert "GPU" in str(error),str(error)
else:
    raise AssertionError("Le GPU désactivé doit être signalé.")
assert ns["dossier"].is_dir()
assert ns["machine"]["cuda"] is False
import pharmasupply
assert Path(pharmasupply.__file__).is_relative_to(Path(sys.argv[2]))
'''
    result=subprocess.run([sys.executable,'-I','-c',code,source,str(root)],
                          cwd=tmp_path,capture_output=True,text=True,timeout=60,check=False)
    assert result.returncode==0,result.stderr
