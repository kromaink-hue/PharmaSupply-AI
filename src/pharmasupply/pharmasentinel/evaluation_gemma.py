"""Synthèse d'une revue documentaire explicite, liée aux réponses réelles."""

import re
from pathlib import Path

import pandas as pd

from pharmasupply.pharmasentinel.gemma_rag import ecrire, lire, sha256


def verifier_citations(reponse, passages):
    """Accepte les citations regroupées [S1, S3], sans confondre un IC numérique."""
    groups = re.findall(r'\[(S\s*\d+(?:\s*[,;]\s*S?\s*\d+)*)\]', reponse)
    labels=[]
    for group in groups:
        labels.extend('S'+value for value in re.findall(r'\d+', group))
    labels.extend(re.findall(r'\[(\d+)\]', reponse))
    available={p['citation'] for p in passages}
    return {'citations':labels,'nombre_citations':len(labels),
            'nombre_valides':sum(s in available for s in labels),
            'citations_invalides':[s for s in labels if s not in available]}


def evaluer_reponses(dossier, revue_path):
    dossier, revue_path = Path(dossier), Path(revue_path)
    responses = lire(dossier / 'reponses.json')
    references = {q['question_id']: q for q in lire(dossier/'questions_references.json')['questions']}
    review = lire(revue_path)
    labels = {(r['question_id'],r['condition']):r for r in review['notations']}
    if len(labels) != len(review['notations']) or len(labels) != len(responses):
        raise ValueError('Revue incomplète ou doublons de notation.')
    rows = []
    citation_checks = []
    for r in responses:
        label = labels[(r['question_id'],r['condition'])]
        if label['reponse_sha256'] != r['reponse_sha256']:
            raise ValueError('La réponse a changé depuis sa lecture : ' + r['question_id'])
        if label['exactitude'] not in [0,1,2] or label['fidelite'] not in [None,0,1,2]:
            raise ValueError('Note hors barème.')
        if not label['justification'].strip():
            raise ValueError('Une notation doit être motivée.')
        ref = references[r['question_id']]
        citations=verifier_citations(r['reponse'],r.get('passages',[]))
        citation_checks.append({'question_id':r['question_id'],'condition':r['condition'],
                                'reponse_sha256':r['reponse_sha256'],**citations})
        rows.append({k:r[k] for k in ['question_id','condition','question','reponse','generation_secondes',
                   'recherche_secondes','tokens_prompt','finish_reason']} |
                    {'nombre_citations':citations['nombre_citations'],'nombre_valides':citations['nombre_valides']} |
                    {k:label[k] for k in ['exactitude','fidelite','hallucination','abstention',
                                        'citations_soutiennent','justification']} |
                    {'repondable':ref['repondable'], 'reponse_reference':ref['reponse_reference'],
                     'latence_totale_secondes':r['generation_secondes']+r['recherche_secondes']})
    details = pd.DataFrame(rows)
    summary = []
    for condition,group in details.groupby('condition',sort=False):
        answerable = group[group.repondable]
        unanswerable = group[~group.repondable]
        factual = group[~group.abstention | group.fidelite.notna()]
        fidelity = group.fidelite.dropna()
        citations = int(group.nombre_citations.sum())
        cited = factual[factual.nombre_citations.gt(0)]
        summary.append({'condition':condition,'questions':len(group),
            'exactitude_moyenne_sur_2':answerable.exactitude.mean(),
            'reponses_entierement_correctes_sur_14':int(answerable.exactitude.eq(2).sum()),
            'fidelite_moyenne_sur_2':fidelity.mean() if len(fidelity) else None,
            'effectif_fidelite':len(fidelity),
            'reponses_avec_hallucination_sur_16':int(group.hallucination.sum()),
            'abstentions_appropriees_sur_2':int(unanswerable.abstention.sum()),
            'abstentions_sur_questions_repondables_sur_14':int(answerable.abstention.sum()),
            'citations_existantes_sur_citations_emises':group.nombre_valides.sum()/citations if citations else None,
            'reponses_factuelles_avec_citation_sur_reponses_factuelles':len(cited)/len(factual) if len(factual) else None,
            'reponses_citees_entierement_etayees':int(cited.citations_soutiennent.eq(True).sum()),
            'generation_mediane_secondes':group.generation_secondes.median(),
            'latence_totale_mediane_secondes':group.latence_totale_secondes.median(),
            'generations_limite_tokens':int(group.finish_reason.eq('length').sum())})
    scores = pd.DataFrame(summary)
    details.to_parquet(dossier/'evaluation_detaillee.parquet',index=False)
    details.to_csv(dossier/'evaluation_detaillee.csv',index=False)
    scores.to_csv(dossier/'comparaison.csv',index=False)
    ecrire(dossier/'revue_documentaire.json',review)
    ecrire(dossier/'citations_verifiees.json',citation_checks)
    ecrire(dossier/'provenance_evaluation.json',{
        'type':'revue documentaire par assistant, non indépendante et non médicale',
        'revue_sha256':sha256(revue_path),'reponses_sha256':sha256(dossier/'reponses.json'),
        'references_sha256':sha256(dossier/'questions_references.json'),
        'evaluation_canonique':['evaluation_detaillee.parquet','comparaison.csv','citations_verifiees.json'],
        'compteurs_citations':'Les compteurs de génération sont préliminaires. Les groupes de références sont décomposés dans citations_verifiees.json et dans les tables finales, sans modifier les réponses brutes.',
        'formules':{'exactitude':'moyenne des notes 0/1/2 sur les 14 questions répondables',
                    'fidelite':'moyenne sur les réponses RAG comportant des faits évaluables ; abstentions sans faits exclues',
                    'hallucination':'nombre de réponses comportant au moins une assertion non étayée ou contradictoire',
                    'citations':'existence syntaxique et soutien documentaire distingués ; [S1, S3] est décomposé en deux références, un IC [359 ; 383] n’est pas une citation'},
        'limites':['Revue non aveugle par assistant, à faire confirmer par un lecteur indépendant.',
                   'Questions conçues à partir du corpus ; aucune généralisation clinique.',
                   'Une seule génération déterministe par question et condition ; latences dépendantes du CPU et du cache OS.']})
    return details,scores
