import json

import pandas as pd
import pytest

from pharmasupply.pharmasentinel.documents_v2 import (
    correspondance,
    extraire_faits,
    intention_temporelle,
    parent_complet,
    semaines,
)
from pharmasupply.pharmasentinel.preuves_v2 import verifier_reponse
from pharmasupply.pharmasentinel.recherche_v2 import (
    ancrages_medicaments,
    demande_stock_local,
    doses,
)


def source(text,week='2027-W09'):
    return {'citation':'S1','passage_id':'test','texte':text,'titre':'Zetamed 5 mg',
            'periode_reference':f"semaine {int(week[-2:])} de l’année {week[:4]}",
            'dates_document_json':'[]','date_publication':None,'qualite_date_publication':'inconnue',
            'date_collecte':'2027-03-01','url_officielle':'https://example.org','page':1}


def diagnostic(question,anchors=None):
    return {'intention':intention_temporelle(question),'ancrages':anchors or [],'sujets':[],
            'motifs_abstention':[]}


@pytest.mark.parametrize('text,expected',[
    ('semaines 9 et 12 de 2027',['2027-W09','2027-W12']),
    ('semaine 2 de l’année 2028',['2028-W02']),
    ('semaine 8 en 2029',['2029-W08']),
])
def test_semaines_au_dela_des_questions_connues(text,expected):
    assert semaines(text)==expected


def test_collecte_ne_devient_pas_publication():
    row=source('Texte')
    intent=intention_temporelle('Bulletin du 1 mars 2027')
    assert not correspondance(row,intent)
    row['dates_document_json']='["2027-03-01"]'
    assert correspondance(row,intent)
    publication=intention_temporelle('Quelle est la date de publication du 1 mars 2027 ?')
    assert not correspondance(row,publication)


def test_units_equivalentes_et_facteur_mille():
    assert doses('0,025 mg')==doses('25 µg')
    assert doses('25 mg')!=doses('25 µg')


def test_termes_generiques_ne_sont_pas_des_medicaments():
    passages=pd.DataFrame({'organisme_source':['ansm','ansm'],
        'titre':['Évolution des tensions : Zetamed 5 mg','Impact sur les traitements avec Alphamed']})
    assert ancrages_medicaments('Quelle évolution et quel impact ?',passages)==[]
    assert ancrages_medicaments('Quel statut pour Alphamed ?',passages)==['alphamed']


@pytest.mark.parametrize('q',['Combien de boîtes dans notre officine ?',
                            'Quel stock de Zetamed dans la pharmacie Martin ?'])
def test_stock_local_generique(q):
    assert demande_stock_local(q)


def test_negation_retablie_avec_phrase_entiere():
    text="Point documentaire. Aucune date de retour à la normale n'est annoncée. Autre phrase."
    start=text.index('date de retour')
    parent,_,_=parent_complet(text,start,start+40)
    assert 'Aucune' in parent
    s=source(parent)
    raw=json.dumps({'abstention':False,'preuves':[{'source':'S1','extrait':"date de retour à la normale n'est annoncée"}]})
    result=verifier_reponse('Quelle date de retour ?',raw,[s],diagnostic('Quelle date de retour ?'))
    assert not result['abstention_finale']
    assert 'Aucune' in result['reponse']


def test_blanc_pdf_au_milieu_du_mot_sans_changer_de_caracteres():
    s=source('S\nanofi confirme : Zetamed 5 mg reste disponible.')
    raw=json.dumps({'abstention':False,'preuves':[{'source':'S1','extrait':'Sanofi confirme : Zetamed 5 mg reste disponible.'}]})
    result=verifier_reponse('Statut de Zetamed 5 mg ?',raw,[s],diagnostic('Statut de Zetamed 5 mg ?',['zetamed']))
    assert not result['abstention_finale']
    assert 'reste disponible' in result['reponse']


def test_texte_ou_numero_invente_rejete():
    s=source('Le taux est de 23 cas pour 100 000 habitants.')
    raw=json.dumps({'abstention':False,'preuves':[{'source':'S1','extrait':'Le taux est de 900 cas pour 100 000 habitants.'}]})
    result=verifier_reponse('Quel taux ?',raw,[s],diagnostic('Quel taux ?'))
    assert result['abstention_finale']
    assert 'extrait_non_verbatim' in result['alertes']


def test_dosage_et_statut_ne_sont_pas_interchangeables():
    s=source('Zetamed 10 mg est en rupture. Zetamed 5 mg reste disponible.')
    raw=json.dumps({'abstention':False,'preuves':[{'source':'S1','extrait':'Zetamed 10 mg est en rupture.'}]})
    result=verifier_reponse('Quel statut pour Zetamed 5 mg ?',raw,[s],diagnostic('Quel statut pour Zetamed 5 mg ?',['zetamed']))
    assert result['abstention_finale']
    assert 'dosage_incompatible' in result['alertes']


def test_reponse_partielle_deux_semaines_refusee():
    q='Comparer les taux des semaines 9 et 12 de 2027'
    s=source('Le taux est de 23 cas pour 100 000 habitants.')
    raw=json.dumps({'abstention':False,'preuves':[{'source':'S1','extrait':s['texte']}]})
    result=verifier_reponse(q,raw,[s],diagnostic(q))
    assert result['abstention_finale']
    assert 'semaines_demandees_non_couvertes' in result['alertes']


def test_source_inexistante_et_sortie_incomplete():
    raw=json.dumps({'abstention':False,'preuves':[{'source':'S8','extrait':'Texte inexistant.'}]})
    result=verifier_reponse('Question',raw,[source('Texte existant.')],diagnostic('Question'),'length')
    assert result['abstention_finale']
    assert 'generation_incomplete' in result['alertes']
    assert 'passage_cite_inexistant' in result['alertes']


def test_extraction_ignore_taux_reconstruit_hors_periode():
    # Fixture uniquement : le taux d'une autre semaine ne devient pas le taux courant.
    row={'document_id':'test','organisme_source':'sentinelles','titre':'Bulletin','url_officielle':'https://example.org',
         'chemin_original':'test.pdf','sha256_original':'test','format':'pdf','date_publication':None,
         'preuve_publication':None,'date_modification':None,'date_collecte':None,
         'periode_reference':"semaine 9 de l’année 2027",'version_observee_le':None,'qualite_date_publication':'inconnue',
         'pages_json':json.dumps([{'page':1,'texte':'En France hexagonale (2027s08), le taux de varicelle est de 23 cas pour 100 000 habitants (IC 95% [20 ; 26])'}])}
    facts,audit=extraire_faits(pd.DataFrame([row]))
    assert facts.empty
    assert audit.iloc[0].paragraphes_chiffres==0
