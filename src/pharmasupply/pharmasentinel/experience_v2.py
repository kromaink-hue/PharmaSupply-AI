"""Expérience V1/V2 séparée : reprise, sources effectives et réponses brutes conservées."""

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from pharmasupply.pharmasentinel.documents_v2 import construire_index_v2
from pharmasupply.pharmasentinel.gemma_rag import (
    charger_configuration,
    construire_messages,
    digest,
    ecrire,
    generer,
    lire,
    serveur_local,
    sha256,
)
from pharmasupply.pharmasentinel.preuves_v2 import generer_v2, messages_v2, verifier_reponse
from pharmasupply.pharmasentinel.recherche import IndexRecherche
from pharmasupply.pharmasentinel.recherche_hybride import rechercher_hybride
from pharmasupply.pharmasentinel.recherche_v2 import rechercher_v2

SOURCES=['documents_v2.py','recherche_v2.py','preuves_v2.py','experience_v2.py']


def configuration(root):
    return charger_configuration(root,'config/pharmasentinel/rag21_v2.json')


def contrat(config):
    root=Path(config['root'])
    return {'configuration':{k:v for k,v in config.items() if k!='root'},
            'questions_sha256':sha256(root/config['questions_path']),
            'index_sha256':sha256(root/config['index_path']/'manifest.json'),
            'sources_sha256':{name:sha256(Path(__file__).parent/name) for name in SOURCES}}


def contextes(config):
    root=Path(config['root'])
    out=root/config['output_path']
    path=out/'contextes.json'
    contract=contrat(config)
    if path.exists():
        if lire(path)['contrat']!=contract:
            raise ValueError('Contextes incompatibles ; nouveau dossier requis.')
        return path
    index=construire_index_v2(config)
    original=IndexRecherche(root,root/config['base_index_path'],encoder=index.encodeur)
    start=time.perf_counter()
    index.encodeur.encoder(['préchauffage documentaire'],'query')
    load=time.perf_counter()-start
    rows=[]
    for q in lire(root/config['questions_path'])['questions']:
        for version in (['V2'] if q['jeu']=='developpement' else ['V1','V2']):
            start=time.perf_counter()
            if version=='V2':
                passages,diagnostic=rechercher_v2(index,q['question'],config)
            else:
                passages=rechercher_hybride(original,q['question'],config['top_k'],config['rrf_constant'])
                diagnostic={}
            elapsed=time.perf_counter()-start
            records=__import__('json').loads(passages.drop(columns=['texte_parent'],errors='ignore').to_json(orient='records',force_ascii=False))
            for number,p in enumerate(records,1):
                p['citation']=f'S{number}'
            rows.append({'question_id':q['question_id'],'version':version,'jeu':q['jeu'],
                'question':q['question'],'passages':records,'diagnostic':diagnostic,'recherche_secondes':elapsed})
    ecrire(path,{'contrat':contract,'chargement_encodeur_secondes':load,'questions':rows})
    return path


def executer(config,progress=False):
    root=Path(config['root'])
    out=root/config['output_path']
    out.mkdir(parents=True,exist_ok=True)
    contract=contrat(config)
    manifest=out/'manifest.json'
    if manifest.exists() and lire(manifest)['contrat']!=contract:
        raise ValueError('Expérience V2 incompatible ; ne pas remplacer les résultats existants.')
    ecrire(manifest,{'contrat':contract,'fine_tuning':False})
    context_path=out/'contextes.json'
    if not context_path.exists():
        subprocess.run([sys.executable,'-m','pharmasupply.pharmasentinel.experience_v2','contextes',str(root)],
            check=True,env=dict(os.environ,USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1'))
    saved=lire(context_path)
    if saved['contrat']!=contract:
        raise ValueError('Sources ou configuration des contextes modifiées.')
    results=[]
    tasks=[]
    for row in saved['questions']:
        key=digest({'contrat':contract,'contexte':row})
        path=out/'reponses'/f"{row['question_id']}_{row['version']}.json"
        if path.exists():
            old=lire(path)
            if old['cle']!=key:
                raise ValueError('Reprise incompatible : '+path.name)
            results.append(old)
        else:
            tasks.append((row,key,path))
    if tasks:
        with serveur_local(config) as (session,url,runtime):
            ecrire(out/'execution.json',runtime)
            for row,key,path in tasks:
                v2=row['version']=='V2'
                diagnostic=row['diagnostic']
                passages=[] if v2 and diagnostic['motifs_abstention'] else list(row['passages'])
                reductions=0
                while True:
                    messages=messages_v2(row['question'],passages,diagnostic) if v2 else construire_messages(row['question'],passages)
                    try:
                        generated=(generer_v2 if v2 else generer)(session,url,messages,config)
                        break
                    except ValueError as error:
                        if not v2 or not str(error).startswith('Contexte trop long') or not passages:
                            raise
                        passages.pop()
                        reductions+=1
                        if not passages:
                            diagnostic=dict(diagnostic,motifs_abstention=['Le contexte complet dépasse la capacité du modèle ; preuve insuffisante.'])
                raw=generated.pop('reponse')
                start=time.perf_counter()
                checked=verifier_reponse(row['question'],raw,passages,diagnostic,generated['finish_reason']) if v2 else {'reponse':raw}
                result={**row,'cle':key,**generated,**checked,'reponse_brute':raw,'messages':messages,
                    'passages_effectifs':passages,'reductions_contexte':reductions,
                    'controle_secondes':time.perf_counter()-start,
                    'reponse_sha256':hashlib.sha256(checked['reponse'].encode()).hexdigest(),
                    'reponse_brute_sha256':hashlib.sha256(raw.encode()).hexdigest()}
                ecrire(path,result)
                results.append(result)
                if progress:
                    print(row['question_id'],row['version'],f"{generated['generation_secondes']:.1f}s",'abstention' if result.get('abstention_finale') else 'réponse',flush=True)
    # Les réponses V1 historiques sont lues puis copiées dans ce nouveau lot, jamais réécrites.
    original=lire(root/'data/processed/pharmasentinel/gemma21_baseline_v1/reponses.json')
    for r in original:
        if r['condition']=='rag':
            results.append(dict(r,version='V1',jeu='developpement',passages_effectifs=r['passages'],
                                reponse_brute=r['reponse'],controle_secondes=0.,reutilise_depuis_v1=True))
    results.sort(key=lambda r:(r['jeu'],r['question_id'],r['version']))
    ecrire(out/'reponses.json',results)
    ecrire(out/'questions_references.json',lire(root/config['questions_path']))
    m=lire(manifest)
    m.update(nombre_reponses=len(results),nouvelles_generations=len(saved['questions']),
        baseline_originale_preservee=True,interpretation='V2 extractive contrôlée ; réponses brutes et finales distinctes')
    ecrire(manifest,m)
    return out


if __name__=='__main__':
    config=configuration(sys.argv[2])
    print(contextes(config) if sys.argv[1]=='contextes' else executer(config,progress=True),flush=True)
