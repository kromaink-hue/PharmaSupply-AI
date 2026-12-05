"""SFT documentaire : preuves existantes, groupes documentaires et test figé."""

import json
import re
from pathlib import Path

import pandas as pd

from pharmasupply.pharmasentinel.documents_v2 import MOIS, intention_temporelle, normaliser, sujets
from pharmasupply.pharmasentinel.gemma_rag import digest, ecrire, lire, sha256
from pharmasupply.pharmasentinel.preuves_v2 import messages_v2, verifier_reponse
from pharmasupply.pharmasentinel.recherche import IndexRecherche
from pharmasupply.pharmasentinel.recherche_v2 import ancrages_medicaments, rechercher_v2


def config22(root):
    return lire(Path(root)/'config/pharmasentinel/qlora22_v1.json')


def groupes_documents(passages):
    """Regroupe notamment HTML/PDF d'un même bulletin, sans réunir les semaines."""
    docs=passages.drop_duplicates('document_id').to_dict('records')
    parent={r['document_id']:r['document_id'] for r in docs}

    def find(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]]
            key=parent[key]
        return key

    seen={}
    for row in docs:
        keys=[('titre',row['organisme_source'],normaliser(row['titre']),normaliser(row.get('periode_reference') or ''))]
        if row.get('url_officielle'):
            keys.append(('url',str(row['url_officielle']).split('#')[0].rstrip('/')))
        for key in keys:
            if key in seen:
                a,b=find(row['document_id']),find(seen[key])
                parent[max(a,b)]=min(a,b)
            else:
                seen[key]=row['document_id']
    return {key:find(key) for key in parent}


def source_parent(row):
    p=dict(row)
    if p.get('texte_parent'):
        p['texte']=p['texte_parent']
        p['char_start'],p['char_end']=p['parent_start'],p['parent_end']
    p['citation']='S1'
    p['passage_id']='sft_'+digest([p['document_id'],p['page'],p['char_start'],p['char_end']])[:24]
    return p


def diagnostic(question,index):
    return {'intention':intention_temporelle(question),'ancrages':ancrages_medicaments(question,index.passages),
            'sujets':sorted(sujets(question)),'motifs_abstention':[]}


def cas(question,passages,quotes,kind,index,related=None):
    ps=[dict(p,citation=f'S{i}') for i,p in enumerate(passages,1)]
    target={'abstention':not bool(quotes),'preuves':[{'source':f'S{i}','extrait':q} for i,q in enumerate(quotes,1)]}
    diag=diagnostic(question,index)
    completion=json.dumps(target,ensure_ascii=False,separators=(',',':'))
    checked=verifier_reponse(question,completion,ps,diag)
    if quotes and checked['abstention_finale']:
        return None
    docs=sorted({p['document_id'] for p in ps}|set(related or []))
    return {'case_id':'ex_'+digest([question,ps,target])[:20],'question':question,'type':kind,
        'passages':ps,'diagnostic':diag,'prompt':messages_v2(question,ps,diag),
        'completion':[{'role':'assistant','content':completion}],
        'target':target,'repondable':bool(quotes),'reference_finale':checked['reponse'],
        'document_ids':docs,'preuves_reference':[{'document_id':p['document_id'],'quote':q}
            for p,q in zip(ps,quotes,strict=False)],
        'verification':'citation exacte et contrôleur V2 ; annotation par gabarit, sans expertise clinique indépendante'}


def exemples_documentaires(index):
    records=json.loads(index.passages.to_json(orient='records',force_ascii=False))
    examples=[]
    by_doc={}
    for row in records:
        by_doc.setdefault(row['document_id'],[]).append(row)
    months='|'.join(MOIS)
    for rows in by_doc.values():
        facts=[r for r in rows if r.get('type_passage')=='paragraphe_chiffre_verifie']
        if facts:
            names={'ira':'infections respiratoires aiguës','diarrhee':'diarrhées aiguës','varicelle':'varicelle'}
            for f in facts:
                week=f['semaine_mesure']
                match=re.search(r'\d[\d ]* cas pour 100 000 habitants\s*\(IC 95%\s*\[[^\]]+\]\)',f['texte'])
                if not match:
                    continue
                q=f"Quel taux de {names[f['indicateur']]} et quel intervalle de confiance figurent dans Sentinelles en semaine {int(week[-2:])} de {week[:4]} ?"
                item=cas(q,[source_parent(f)],[match.group()], 'taux',index)
                if item:
                    item.update(indicateur=f['indicateur'],semaine=week)
                    examples.append(item)
            continue
        collected={}
        for row in rows:
            p=source_parent(row)
            text=p['texte']
            # Associations nom/dosage présentes dans le texte, jamais reconstruites.
            for m in re.finditer(r'\b([A-ZÀ-Ÿ][a-zà-ÿ-]{4,}(?:\s+(?:LP|L\.P\.))?)\s+(\d+(?:[.,]\d+)?)\s*(mg|[µμ]g)\b',text):
                name=m[1]
                if not ancrages_medicaments(name,index.passages):
                    continue
                start,end=max(0,m.start()-12),min(len(text),m.end()+20)
                quote=text[start:end]
                if len(quote)>220:
                    continue
                q=f"Quel dosage est mentionné pour {name} dans « {p['titre']} » ?"
                item=cas(q,[p],[quote],'dosage',index)
                if item:
                    collected.setdefault('dosage',item)
            date_matches=list(re.finditer(r'\b\d{1,2}\s+(?:'+months+r')\s+20\d{2}\b',normaliser(text)))
            # Une seule date dans le passage évite un objectif ambigu.
            if len(date_matches)==1:
                literal=re.search(r'\b\d{1,2}\s+[A-Za-zéûôàè]+\s+20\d{2}\b',text)
                if literal:
                    quote=text[max(0,literal.start()-35):min(len(text),literal.end()+35)]
                    q=f"Quelle date explicite figure dans le passage fourni de « {p['titre']} » ?"
                    item=cas(q,[p],[quote],'date',index)
                    if item:
                        collected.setdefault('date',item)
            # Apprentissage du choix de citation sur un extrait déjà indexé.
            if 'citation' not in collected:
                raw=row['texte'].strip()
                quote=raw[:min(150,len(raw))]
                if len(quote)>=30:
                    anchor=' '.join(quote.split()[:5])
                    q=f"Dans « {p['titre']} », citer un extrait commençant par « {anchor} » et sa source."
                    item=cas(q,[p],[quote],'citation',index)
                    if item:
                        collected['citation']=item
        examples.extend(collected.values())
    return examples


def lire_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def ecrire_jsonl(path,rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf-8')


def preparer_dataset(root):
    root=Path(root).resolve()
    cfg=config22(root)
    out=root/cfg['output_path']
    signature={'configuration_sha256':sha256(root/'config/pharmasentinel/qlora22_v1.json'),
        'index_manifest_sha256':sha256(root/cfg['index_path']/'manifest.json'),
        'rag_sources_sha256':{name:sha256(root/'src/pharmasupply/pharmasentinel'/name)
            for name in ['documents_v2.py','recherche_v2.py','preuves_v2.py']},
        'preparation_sha256':sha256(__file__)}
    if (out/'manifest.json').exists():
        if lire(out/'manifest.json')['contrat']!=signature:
            raise ValueError('Préparation différente : utiliser un nouveau dossier, sans écraser les jeux figés.')
        for name,expected in lire(out/'manifest.json')['fichiers'].items():
            if sha256(out/name)!=expected:
                raise ValueError('Jeu préparé altéré : '+name)
        return out
    index=IndexRecherche(root,root/cfg['index_path'])
    groups=groupes_documents(index.passages)
    family=index.passages.drop_duplicates('document_id').set_index('document_id').organisme_source.to_dict()
    history=lire(root/cfg['history_path']/'reponses.json')
    protected={groups[p['document_id']] for r in history for p in r['passages_effectifs']}
    old_questions={normaliser(q['question']) for q in lire(root/cfg['history_path']/'questions_references.json')['questions']}
    candidates=[c for c in exemples_documentaires(index) if normaliser(c['question']) not in old_questions]
    group_examples={}
    for item in candidates:
        group=groups[item['document_ids'][0]]
        if group not in protected:
            group_examples.setdefault(group,[]).append(item)
    test_seed=set()
    for org in sorted(set(family.values())):
        eligible=[g for g,items in group_examples.items() if family[items[0]['document_ids'][0]]==org]
        eligible.sort(key=lambda g:digest([cfg['seed'],g]))
        test_seed.update(eligible[:cfg['test_groups_per_source']])
    # Réserver d'abord les documents sources ; les passages effectivement retrouvés
    # seront aussi exclus de l'entraînement et de la validation.
    test_candidates=[]
    for group in sorted(test_seed):
        chosen=group_examples[group]
        # Deux questions par groupe au maximum, sans sélection sur un score de modèle.
        test_candidates.extend(chosen[:2])
    rag_cfg=lire(root/cfg['rag_config'])
    test=[]
    test_groups=set(test_seed)
    for item in test_candidates:
        found,diag=rechercher_v2(index,item['question'],rag_cfg)
        passages=json.loads(found.drop(columns=['texte_parent'],errors='ignore').to_json(orient='records',force_ascii=False))
        for i,p in enumerate(passages,1):
            p['citation']=f'S{i}'
        refs=item['preuves_reference']
        selected=[]
        for proof in refs:
            match=next((p for p in passages if p['document_id']==proof['document_id'] and
                re.sub(r'\s+','',proof['quote']) in re.sub(r'\s+','',p['texte'])),None)
            if match:
                selected.append({'source':match['citation'],'extrait':proof['quote']})
        answerable=len(selected)==len(refs) and not diag['motifs_abstention']
        target={'abstention':not answerable,'preuves':selected if answerable else []}
        row=dict(item,passages=passages,diagnostic=diag,prompt=messages_v2(item['question'],passages,diag),
            target=target,completion=[{'role':'assistant','content':json.dumps(target,ensure_ascii=False,separators=(',',':'))}],
            repondable=answerable,repondable_dans_corpus=True,
            document_ids=sorted(set(item['document_ids'])|{p['document_id'] for p in passages}),split='test')
        test_groups.update(groups[d] for d in row['document_ids'])
        test.append(row)
    assignments={g:'reserve_historique' for g in protected}
    assignments.update({g:'test' for g in test_groups})
    remaining=sorted(set(group_examples)-protected-test_groups)
    for org in sorted(set(family.values())):
        eligible=[g for g in remaining if family[group_examples[g][0]['document_ids'][0]]==org]
        eligible.sort(key=lambda g:digest([cfg['seed'],'validation',g]))
        n=max(1,round(len(eligible)*cfg['validation_fraction'])) if len(eligible)>2 else 0
        assignments.update({g:('validation' if i<n else 'train') for i,g in enumerate(eligible)})
    rows={'train':[],'validation':[],'test':test}
    for item in candidates:
        split=assignments.get(groups[item['document_ids'][0]])
        if split in ['train','validation']:
            rows[split].append(dict(item,split=split))
    # Apprendre aussi l'absence d'une preuve dans le contexte, sans inventer de taux.
    for split in ['train','validation','test']:
        originals=list(rows[split])
        for item in originals[::4]:
            negative=cas(item['question'],[],[],'abstention_contexte_absent',index,related=item['document_ids'])
            if negative:
                rows[split].append(dict(negative,split=split,repondable_dans_corpus=True))
        rates=[x for x in originals if x['type']=='taux' and x['repondable']]
        # Comparaisons entre semaines de la même partition uniquement.
        for indicator in ['ira','diarrhee','varicelle']:
            pair=[r for r in rates if r.get('indicateur')==indicator]
            if len(pair)<2:
                continue
            a,b=pair[0],next((p for p in pair[1:] if p['semaine']!=pair[0]['semaine']),pair[0])
            if a['semaine']==b['semaine'] or a['semaine'][:4]!=b['semaine'][:4]:
                continue
            q=f"Comparer les taux de { {'ira': 'infections respiratoires aiguës','diarrhee': 'diarrhées aiguës','varicelle': 'varicelle'}[indicator]} des semaines {int(a['semaine'][-2:])} et {int(b['semaine'][-2:])} de {a['semaine'][:4]}. Donner chaque taux avec sa semaine."
            item=cas(q,[a['passages'][0],b['passages'][0]],
                [a['target']['preuves'][0]['extrait'],b['target']['preuves'][0]['extrait']],'comparaison',index)
            if item:
                rows[split].append(dict(item,split=split))
    out.mkdir(parents=True,exist_ok=False)
    summary=[]
    for split,data in rows.items():
        if not data:
            raise ValueError('Partition vide : '+split)
        ecrire_jsonl(out/(split+'.jsonl'),data)
        summary.append({'split':split,'exemples':len(data),'documents':len({d for r in data for d in r['document_ids']}),
            'groupes':len({groups[d] for r in data for d in r['document_ids']}),
            'abstentions':sum(not r['repondable'] for r in data)})
    doc_table=pd.DataFrame([{'document_id':d,'groupe':g,'split':assignments.get(g,'non_utilise'),
                            'source':family[d]} for d,g in groups.items()])
    doc_table.to_csv(out/'documents_partitions.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'partitions.csv',index=False)
    ecrire(out/'manifest.json',{'contrat':signature,'partitions':summary,'groupes_historiques_exclus':len(protected),
        'test_fige_avant_entrainement':True,'entrainement_execute':False,
        'embeddings_documents_recalcules':False,'questions_test_encodees_une_seule_fois':len(test_candidates),
        'validation':'preuves textuelles contrôlées ; gabarits documentaires, pas une expertise clinique indépendante',
        'limites':['Petit dataset de format et de sélection de preuves ; pas une acquisition générale de connaissances médicales.',
            'Le test est indépendant des documents d’apprentissage, mais provient du même corpus.',
            'Les questions de test sans preuve récupérée attendent une abstention ; distinguer disponibilité du corpus et du contexte.'],
        'fichiers':{p.name:sha256(p) for p in out.iterdir() if p.is_file()}})
    return out
