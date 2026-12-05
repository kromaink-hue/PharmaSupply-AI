"""Comparaison par jeu, avec dénominateurs explicites et revue liée aux textes."""

import hashlib
from pathlib import Path

import pandas as pd

from pharmasupply.pharmasentinel.evaluation_gemma import verifier_citations
from pharmasupply.pharmasentinel.gemma_rag import ecrire, lire, sha256


def evaluer(dossier,revue_path):
    dossier,revue_path=Path(dossier),Path(revue_path)
    responses=lire(dossier/'reponses.json')
    refs={q['question_id']:q for q in lire(dossier/'questions_references.json')['questions']}
    review=lire(revue_path)
    labels={(r['question_id'],r['version']):r for r in review['notations']}
    if len(labels)!=len(responses) or len(labels)!=len(review['notations']):
        raise ValueError('La revue doit couvrir chaque réponse une seule fois.')
    rows=[]
    for r in responses:
        note=labels[(r['question_id'],r['version'])]
        actual=hashlib.sha256(r['reponse'].encode()).hexdigest()
        if actual!=r['reponse_sha256'] or note['reponse_sha256']!=actual or note['exactitude'] not in [0,1,2]:
            raise ValueError('Note incompatible avec la réponse : '+r['question_id'])
        if not note['justification'].strip():
            raise ValueError('Une justification est nécessaire.')
        citations=verifier_citations(r['reponse'],r['passages_effectifs'])
        rows.append({'question_id':r['question_id'],'jeu':r['jeu'],'version':r['version'],
            'question':r['question'],'reponse':r['reponse'],'reponse_brute':r['reponse_brute'],
            'repondable':refs[r['question_id']]['repondable'],'reponse_reference':refs[r['question_id']]['reponse_reference'],
            'exactitude':note['exactitude'],'abstention':note['abstention'],
            'citations_soutiennent':note['citations_soutiennent'],'erreur_temporelle':note['erreur_temporelle'],
            'hallucination':note['hallucination'],'justification':note['justification'],
            'citations_emises':citations['nombre_citations'],'citations_existantes':citations['nombre_valides'],
            'generation_secondes':r['generation_secondes'],'recherche_secondes':r['recherche_secondes'],
            'latence_totale_secondes':r['generation_secondes']+r['recherche_secondes']+r.get('controle_secondes',0.),
            'completion_tokens':r['reponse_serveur'].get('usage',{}).get('completion_tokens'),
            'finish_reason':r['finish_reason'],'alertes':r.get('alertes',[])})
    details=pd.DataFrame(rows)
    summaries=[]
    for (jeu,version),group in details.groupby(['jeu','version']):
        possible=group[group.repondable]
        impossible=group[~group.repondable]
        cited=group[group.citations_emises.gt(0)]
        summaries.append({'jeu':jeu,'version':version,'questions':len(group),
            'repondables':len(possible),'correctes':int(possible.exactitude.eq(2).sum()),
            'exactitude_moyenne_sur_2':possible.exactitude.mean(),
            'reponses_citees':len(cited),'citations_entierement_etayees':int(cited.citations_soutiennent.eq(True).sum()),
            'sans_reponse':len(impossible),'abstentions_appropriees':int(impossible.abstention.sum()),
            'abstentions_sur_repondables':int(possible.abstention.sum()),
            'erreurs_temporelles':int(group.erreur_temporelle.sum()),
            'hallucinations':int(group.hallucination.sum()),
            'generation_mediane_secondes':group.generation_secondes.median(),
            'latence_totale_mediane_secondes':group.latence_totale_secondes.median(),
            'tokens_generes_medians':group.completion_tokens.median(),
            'generations_tronquees':int(group.finish_reason.eq('length').sum())})
    scores=pd.DataFrame(summaries)
    details.to_parquet(dossier/'evaluation_detaillee.parquet',index=False)
    details.to_csv(dossier/'evaluation_detaillee.csv',index=False)
    scores.to_csv(dossier/'comparaison_v1_v2.csv',index=False)
    ecrire(dossier/'revue_documentaire.json',review)
    ecrire(dossier/'provenance_evaluation.json',{
        'revue_sha256':sha256(revue_path),'reponses_sha256':sha256(dossier/'reponses.json'),
        'references_sha256':sha256(dossier/'questions_references.json'),
        'unite':'réponse finale du pipeline, pas seulement texte brut de Gemma',
        'denominateurs':'exactitude sur questions répondables ; citations sur réponses citées ; abstention sur questions sans réponse',
        'limites':['Revue documentaire assistée, non aveugle et non indépendante.',
                   'Jeu inédit non utilisé pour ajuster les règles, mais issu du même corpus.',
                   'V2 extractive contrôlée et V1 libre : les gains ne sont pas attribuables au seul modèle.',
                   'Génération inclut le traitement du prompt ; chargement affiché séparément. Les durées de recherche V2 sont réutilisées depuis le calcul initial inchangé.',
                   'Documents collectés en novembre 2026 : aucun vintage historique reconstitué.']})
    return details,scores
