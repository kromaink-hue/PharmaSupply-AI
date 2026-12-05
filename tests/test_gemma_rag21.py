import json
from pathlib import Path

import pytest

from pharmasupply.pharmasentinel.gemma_rag import (
    analyser_citations,
    charger_configuration,
    construire_messages,
    executer_experience,
    generer,
    questions,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def passage():
    return {'citation':'S1','titre':'Bulletin','organisme_source':'SPF','date_publication':None,
            'periode_reference':'semaine 4','page':2,'url_officielle':'https://example.org/doc',
            'passage_id':'pass_abc','texte':'Extrait documentaire.'}


def test_prompt_trace_et_date_inconnue(passage):
    messages = construire_messages('Quelle semaine ?', [passage])
    assert 'publication vérifiée : non vérifiée' in messages[1]['content']
    assert 'page PDF : 2' in messages[1]['content']
    assert 'pass_abc' in messages[1]['content']
    assert 'https://example.org/doc' in messages[1]['content']
    assert 'exclusivement' in messages[0]['content']
    assert 'semaine' in messages[0]['content']


def test_baseline_sans_document(passage):
    messages = construire_messages('Quelle semaine ?')
    assert messages[1]['content'] == 'Quelle semaine ?'
    assert passage['texte'] not in str(messages)
    assert 'Ne fabrique ni citation' in messages[0]['content']


def test_citation_existante_ne_prouve_pas_le_fait(passage):
    parsed = analyser_citations('Fait [S1], autre [S9], format incorrect [1].', [passage])
    assert parsed['citations_valides'] == ['S1']
    assert parsed['citations_invalides'] == ['S9','1']
    assert parsed['nombre_valides'] == 1


def test_questions20_inchangees_et_references_absentes_du_prompt():
    config = charger_configuration(ROOT)
    original = json.loads((ROOT/'config/pharmasentinel/questions_rag20_v1.json').read_text(encoding='utf-8'))
    current = questions(config)
    assert len(current) == 16
    assert [q['question'] for q in current[:12]] == [q['question'] for q in original['questions']]
    assert sum(not q['repondable'] for q in current) == 2
    for q in current:
        assert q['reponse_reference'] not in str(construire_messages(q['question']))


class Response:
    def __init__(self, body):
        self.body=body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class Session:
    def __init__(self, tokens):
        self.tokens=tokens
        self.calls=[]

    def post(self, url, json, timeout):
        self.calls.append((url,json))
        if url.endswith('/apply-template'):
            return Response({'prompt':'prompt rendu'})
        if url.endswith('/tokenize'):
            return Response({'tokens':list(range(self.tokens))})
        return Response({'choices':[{'message':{'content':'Réponse.'},'finish_reason':'stop'}]})


def test_refuse_contexte_tronque_et_ne_genere_pas():
    session=Session(4000)
    config=charger_configuration(ROOT)
    with pytest.raises(ValueError,match='troncature'):
        generer(session,'http://127.0.0.1:1',construire_messages('Question'),config)
    assert len(session.calls)==2


def test_generation_sans_cache_ni_pensee():
    session=Session(100)
    config=charger_configuration(ROOT)
    result=generer(session,'http://127.0.0.1:1',construire_messages('Question'),config)
    assert result['reponse']=='Réponse.'
    payload=session.calls[-1][1]
    assert payload['cache_prompt'] is False
    assert payload['chat_template_kwargs']=={'enable_thinking':False}
    assert payload['temperature']==0
    assert payload['seed']==42


def test_reprise_refuse_contrat_modifie(tmp_path):
    config=charger_configuration(ROOT)
    config['output_path']=str(tmp_path)
    (tmp_path/'manifest.json').write_text('{"contrat":{}}',encoding='utf-8')
    with pytest.raises(ValueError,match='Reprise incompatible'):
        executer_experience(config)
