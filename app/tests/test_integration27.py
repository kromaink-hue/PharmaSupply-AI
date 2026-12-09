"""Contrôles fonctionnels : dates, codes, statuts et absence de fausse rupture."""

from pharmasupply.application.liaison import synthese
from pharmasupply.pharmademand.actualisation import echeances
from pharmasupply.referentiels.atc3 import NOMS


def test_echeances_decembre_et_minuit_paris():
    assert [x['mois_cible'] for x in echeances('2026-12-04')['echeances']] == ['2027-01','2027-03','2027-06']
    assert [x['mois_cible'] for x in echeances('2026-12-31T23:30:00Z')['echeances']] == ['2027-02','2027-04','2027-07']


def test_seize_noms_codes_stables():
    assert len(NOMS) == 16 and all(len(c)==4 and n for c,n in NOMS.items())
    assert NOMS['R06A'].startswith('Antihistaminiques')


def test_ancienne_prevision_ne_peut_pas_etre_reetiquetee_actuelle():
    historical = {'previsions':[{'atc3':'R06A','horizon':1,'mois_cible':'2026-07','date_reference':'2026-06-04'}]}
    result = synthese('R06A',historical,None,{'alertes':[], 'couverture_complete':False, 'date_fichier':'2026-12-03'},'2026-12-04')
    assert not result['previsions'] and result['vigilance'] == 'indéterminée'


def test_absence_d_alerte_et_couverture_partielle_ne_prouve_pas_disponibilite():
    result = synthese('R06A', {}, None, {'alertes':[], 'couverture_complete':False,'date_fichier':'2026-12-03'}, '2026-12-04')
    assert result['vigilance'] == 'indéterminée'
    assert 'ne prouve pas' in result['signal_officiel']


def test_rupture_de_medicament_pas_de_classe_et_remise_inactive():
    # Statuts synthétiques de contrat, jamais présentés comme des alertes réelles.
    alert = {'cis':'fixture','statut':'rupture_confirmee','organisme':'ANSM','url':'https://ansm.sante.fr/fixture','preuve_atc':'fixture'}
    official = {'alertes':[alert], 'couverture_complete':True, 'date_fichier':'2026-12-03'}
    result = synthese('J01C', {}, None, official, '2026-12-04')
    assert result['vigilance'] == 'élevée' and 'toute la classe' in result['conclusion']
    alert['statut'] = 'remise_a_disposition'
    result = synthese('J01C', {}, None, official, '2026-12-04')
    assert result['vigilance'] == 'indéterminée' and 'Aucune alerte active' in result['signal_officiel']


def test_extraction_fiche_ansm_reconnait_conteneur_et_exclut_navigation(tmp_path):
    from pharmasupply.pharmasentinel.corpus import extraire_html
    path = tmp_path/'fiche.html'
    path.write_text('<html><body><nav>Menu exclu</nav><div id="wrapper"><div class="thematic-header">'
        '<h1 class="page-header-title">Spécialité de test</h1></div><div class="panel">'
        '<h2>Situation</h2><p>Tension documentée dans cette fixture de structure HTML.</p></div></div>'
        '<footer>Pied de page exclu</footer></body></html>',encoding='utf-8')
    result = extraire_html(path)
    assert not result['flags'] and 'Situation' in result['texte']
    assert 'Menu exclu' not in result['texte'] and 'Pied de page exclu' not in result['texte']
