import hashlib

import pytest

from pharmasupply.pharmasentinel.evaluation_v2 import evaluer
from pharmasupply.pharmasentinel.gemma_rag import ecrire


def exemple(tmp_path):
    responses=[]
    labels=[]
    for qid,answer in [('O','Fait exact [S1].'),('N','Abstention : stock local inconnu.')]:
        sha=hashlib.sha256(answer.encode()).hexdigest()
        responses.append({'question_id':qid,'jeu':'inedit','version':'V2','question':'Test',
            'reponse':answer,'reponse_brute':answer,'reponse_sha256':sha,'passages_effectifs':[{'citation':'S1'}],
            'generation_secondes':1.,'recherche_secondes':.1,'controle_secondes':.01,
            'reponse_serveur':{'usage':{'completion_tokens':10}},'finish_reason':'stop'})
        labels.append({'question_id':qid,'version':'V2','reponse_sha256':sha,'exactitude':2,
            'abstention':qid=='N','citations_soutiennent':True if qid=='O' else None,
            'erreur_temporelle':False,'hallucination':False,'justification':'Fixture de calcul des dénominateurs.'})
    ecrire(tmp_path/'reponses.json',responses)
    ecrire(tmp_path/'questions_references.json',{'questions':[
        {'question_id':'O','repondable':True,'reponse_reference':'Fait exact.'},
        {'question_id':'N','repondable':False,'reponse_reference':'Stock inconnu.'}]})
    ecrire(tmp_path/'revue.json',{'notations':labels})
    return responses


def test_abstention_sans_citation_ne_gonfle_pas_le_score(tmp_path):
    exemple(tmp_path)
    _,scores=evaluer(tmp_path,tmp_path/'revue.json')
    score=scores.iloc[0]
    assert score.correctes==score.repondables==1
    assert score.citations_entierement_etayees==score.reponses_citees==1
    assert score.abstentions_appropriees==score.sans_reponse==1
    assert score.latence_totale_mediane_secondes==pytest.approx(1.11)


def test_texte_modifie_apres_annotation_refuse(tmp_path):
    responses=exemple(tmp_path)
    responses[0]['reponse']='Autre texte.'
    ecrire(tmp_path/'reponses.json',responses)
    with pytest.raises(ValueError,match='incompatible'):
        evaluer(tmp_path,tmp_path/'revue.json')
