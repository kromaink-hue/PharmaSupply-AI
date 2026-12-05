import hashlib

import pytest

from pharmasupply.pharmasentinel.evaluation_gemma import evaluer_reponses, verifier_citations
from pharmasupply.pharmasentinel.gemma_rag import ecrire


def fixture_revue(tmp_path):
    response='Affirmation volontairement fausse [S1].'
    sha=hashlib.sha256(response.encode()).hexdigest()
    row={'question_id':'cas_test','condition':'rag','question':'Question de test',
         'reponse':response,'reponse_sha256':sha,'generation_secondes':2.,'recherche_secondes':.1,
         'tokens_prompt':30,'finish_reason':'stop','nombre_citations':1,'nombre_valides':1}
    row['passages']=[{'citation':'S1'}]
    label={'question_id':'cas_test','condition':'rag','reponse_sha256':sha,'exactitude':0,'fidelite':0,
           'hallucination':True,'abstention':False,'citations_soutiennent':False,
           'justification':'La référence contredit cette affirmation, malgré une citation existante.'}
    ecrire(tmp_path/'reponses.json',[row])
    ecrire(tmp_path/'questions_references.json',{'questions':[{'question_id':'cas_test',
           'repondable':True,'reponse_reference':'Fait de test correct.'}]})
    path=tmp_path/'revue.json'
    ecrire(path,{'notations':[label]})
    return path,label


def test_citation_existante_n_efface_pas_hallucination(tmp_path):
    path,_=fixture_revue(tmp_path)
    details,scores=evaluer_reponses(tmp_path,path)
    assert scores.iloc[0].citations_existantes_sur_citations_emises==1
    assert scores.iloc[0].reponses_avec_hallucination_sur_16==1
    assert scores.iloc[0].exactitude_moyenne_sur_2==0
    assert scores.iloc[0].reponses_citees_entierement_etayees==0
    assert details.iloc[0].latence_totale_secondes==pytest.approx(2.1)


def test_revue_non_applicable_a_une_autre_reponse(tmp_path):
    path,label=fixture_revue(tmp_path)
    label['reponse_sha256']='autre-empreinte'
    ecrire(path,{'notations':[label]})
    with pytest.raises(ValueError,match='a changé'):
        evaluer_reponses(tmp_path,path)


def test_citations_groupees_et_intervalle_de_confiance():
    counts=verifier_citations('Cas [S1, S3] ; IC [359 ; 383], invalide [S9].',
                             [{'citation':'S1'},{'citation':'S3'}])
    assert counts['nombre_citations']==3
    assert counts['nombre_valides']==2
    assert counts['citations_invalides']==['S9']
