"""RRF large, filtrage des périodes et sélection de preuves sans réponses de référence."""

import re

from pharmasupply.pharmasentinel.documents_v2 import (
    MOIS,
    correspondance,
    intention_temporelle,
    metadonnees_temporelles,
    normaliser,
    sujets,
)
from pharmasupply.pharmasentinel.gemma_rag import digest
from pharmasupply.pharmasentinel.recherche_hybride import rechercher_hybride

STOP = {'quel', 'quelle', 'quelles', 'quels', 'est', 'sont', 'dans', 'pour', 'avec', 'sans', 'comme', 'fait', 'cette', 'date', 'article', 'document', 'annonce', 'annoncant', 'annoncee', 'tension', 'tensions', 'arret', 'commercialisation', 'approvisionnement', 'traitement', 'traitements', 'medicaments', 'medicament', 'france', 'national', 'nationale', 'nationales', 'bulletin', 'courrier', 'information', 'informations', 'disponible', 'disponibilite', 'prolonge', 'prolongation', 'indique', 'indiquee', 'enfants', 'adulte', 'adultes', 'compare', 'compares', 'dosage', 'dosages', 'importe', 'importation', 'presente', 'nouvelles', 'actualite', 'sanitaire', 'sanitaires', 'publique', 'donnees', 'jusque', 'jusqu', 'annee', 'annees', 'besoins', 'environ', 'sante', 'suite', 'deja', 'prises', 'sachets', 'retour', 'normale', 'departement', 'pharmaciens', 'pharmacie', 'risques', 'risque', 'patients', 'rapport', 'recommande', 'recommandations', 'partir', 'rappelle', 'capsules', 'comprimes', 'boites', 'comprimé', 'poudre', 'solution', 'injections', 'injectable'} | set(MOIS)


STOP |= {'rupture','stock','evolution','impact'}


def ancrages_medicaments(question, passages):
    vocabulary=set()
    for title in passages.loc[passages.organisme_source.eq('ansm'),'titre'].unique():
        for position,match in enumerate(re.finditer(r'\b[^\W\d_][\w-]*\b',title)):
            word=match.group()
            following=title[match.end():match.end()+25]
            name_like=(word[0].isupper() and position>0) or bool(re.match(r'\s+(?:LP\s+)?\d+(?:[.,]\d+)?\s*(?:mg|µg)',following))
            if name_like and len(word)>=5 and normaliser(word) not in STOP:
                vocabulary.add(normaliser(word))
    return sorted(set(re.findall(r'[a-z]{5,}',normaliser(question))) & vocabulary)


def doses(text):
    # Valeur commune en microgrammes, sans perte du libellé original dans les preuves.
    return {round(float(value.replace(',','.'))*(1000 if unit=='mg' else 1),6)
            for value,unit in re.findall(r'(\d+(?:[.,]\d+)?)\s*(mg|[µμu]g)\b',normaliser(text).replace('μ','µ'))}


def demande_stock_local(question):
    text=normaliser(question)
    return bool(re.search(r'stock|combien de boites|boites disponibles',text) and
                re.search(r'pharmacie|officine',text) and
                not re.search(r'\bnational|en france|toutes les pharmacies',text))


def rechercher_v2(index, question, config):
    intent=intention_temporelle(question)
    anchors=ancrages_medicaments(question,index.passages)
    topics=sujets(question)
    ranking=rechercher_hybride(index,question,k=None,constante=config['rrf_constant'])
    initial=ranking.head(config['candidate_k']).copy()
    candidates=initial
    if intent['contrainte']:
        # Enrichissement documentaire exact : retrouver aussi les autres passages
        # des bulletins identifiés, plutôt que cinq descriptions identiques de graphiques.
        matched=index.passages.apply(lambda row:correspondance(row.to_dict(),intent),axis=1)
        ids=set(index.passages.loc[matched,'document_id'])
        candidates=ranking[ranking.document_id.isin(ids)].copy()
    if anchors:
        candidates=candidates[candidates.apply(lambda r:all(a in normaliser(r.titre+' '+r.texte) for a in anchors),axis=1)].copy()
    reasons=[]
    if demande_stock_local(question):
        reasons.append('Les documents publics ne contiennent aucun inventaire vérifié de cette pharmacie.')
    if intent['contrainte'] and candidates.empty:
        reasons.append('Aucun document ne correspond de façon vérifiée à la date ou à la semaine demandée.')
    if intent['publication_demandee'] and not intent['semaines']:
        candidates=candidates[candidates.qualite_date_publication.eq('verifiee_dans_document')].copy()
        if candidates.empty:
            reasons.append('La date de publication du document demandé reste inconnue ; la date du courrier ou de collecte ne la remplace pas.')
    if intent['semaines']:
        covered=set().union(*(set(metadonnees_temporelles(r)['semaines']) for r in candidates.to_dict('records')))
        if not set(intent['semaines']).issubset(covered):
            reasons.append('Une des semaines demandées ne dispose pas de document correspondant.')
    numeric=bool(re.search(r'taux|incidence|nombre de cas',normaliser(question)))
    candidates['priorite_chiffree']=candidates.apply(lambda r:int(numeric and r.get('type_passage')=='paragraphe_chiffre_verifie' and r.get('indicateur') in topics),axis=1)
    facts_docs=set(candidates.loc[candidates.priorite_chiffree.eq(1),'document_id'])
    candidates=candidates[~candidates.document_id.isin(facts_docs)|candidates.priorite_chiffree.eq(1)]
    candidates=candidates.sort_values(['priorite_chiffree','rang'],ascending=[False,True],kind='stable')
    selected=[]
    counts={}
    # Couvrir chaque semaine explicitement demandée avant de compléter le contexte.
    for week in intent['semaines']:
        for row in candidates.to_dict('records'):
            if week in metadonnees_temporelles(row)['semaines'] and row['passage_id'] not in selected:
                selected.append(row['passage_id'])
                counts[row['document_id']]=counts.get(row['document_id'],0)+1
                break
    for row in candidates.to_dict('records'):
        if len(selected)>=config['top_k']:
            break
        if row['passage_id'] not in selected and counts.get(row['document_id'],0)<config['max_per_document']:
            selected.append(row['passage_id'])
            counts[row['document_id']]=counts.get(row['document_id'],0)+1
    result=candidates.set_index('passage_id',drop=False).loc[selected] if selected else candidates.head(0)
    result=result.copy()
    if not result.empty:
        result['passage_id_index']=result.passage_id
        result['passage_id']=['parent_'+digest([r['document_id'],r['page'],r['parent_start'],r['parent_end']])[:24] for r in result.to_dict('records')]
        result['texte']=result.texte_parent
        result['char_start']=result.parent_start
        result['char_end']=result.parent_end
        result=result.drop_duplicates('passage_id')
    return result.reset_index(drop=True),{'intention':intent,'ancrages':anchors,'sujets':sorted(topics),
        'candidats_rrf':len(initial),'candidats_apres_filtrage':len(candidates),'motifs_abstention':reasons,
        'strategie':'RRF top-20 puis expansion des documents correspondant aux métadonnées temporelles vérifiées'}
