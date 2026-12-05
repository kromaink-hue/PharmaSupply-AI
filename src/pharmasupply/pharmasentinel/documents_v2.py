"""Dates distinctes et paragraphes chiffrés, sans modification du corpus initial."""

import json
import re
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmasentinel.gemma_rag import digest, ecrire, lire, sha256
from pharmasupply.pharmasentinel.recherche import (
    EncodeurCPU,
    IndexRecherche,
    texte_indexe,
    tokenizer_bm25,
)

MOIS = dict(zip(['janvier', 'fevrier', 'mars', 'avril', 'mai', 'juin', 'juillet', 'aout', 'septembre', 'octobre', 'novembre', 'decembre'],range(1,13),strict=True))


def normaliser(text):
    value = unicodedata.normalize('NFKD',str(text).replace('’',"'"))
    return re.sub(r'\s+',' ',''.join(c for c in value if not unicodedata.combining(c))).lower().strip()


def sujets(text):
    compact=re.sub(r'[^a-z]','',normaliser(text))
    vocabulary={'diarrhee':['diarrhee','gastroenterite'],'varicelle':['varicelle'],
                'ira':['infectionsrespiratoiresaigues','infectionrespiratoireaigue'],
                'grippe':['grippe','grippal'],'bronchiolite':['bronchiolite','vrs'],'covid':['covid','coronavirus','sarscov']}
    return {key for key,aliases in vocabulary.items() if any(alias in compact for alias in aliases)}


def dates_explicites(text):
    text=normaliser(text)
    result=[]
    patterns=[(r'\b(20\d{2})-(\d{2})-(\d{2})\b','iso'),
              (r'\b(\d{1,2})/(\d{1,2})/(20\d{2})\b','fr'),
              (r'\b(\d{1,2})(?:er)?\s*('+'|'.join(MOIS)+r')\s*(20\d{2})\b','mois')]
    for pattern,kind in patterns:
        for match in re.finditer(pattern,text):
            a,b,c=match.groups()
            try:
                parsed=date(int(a),int(b),int(c)) if kind=='iso' else date(int(c),MOIS[b] if kind=='mois' else int(b),int(a))
                result.append(parsed.isoformat())
            except ValueError:
                continue
    return list(dict.fromkeys(result))


def semaines(text):
    text=normaliser(text)
    result=[]
    for match in re.finditer(r'\bsemaines?\s+(\d{1,2}(?:\s*(?:et|,)\s*\d{1,2})*)',text):
        years=re.findall(r'\b20\d{2}\b',text[match.end():match.end()+50])
        if not years:
            continue
        year=int(years[0])
        for value in re.findall(r'\d+',match.group(1)):
            try:
                date.fromisocalendar(year,int(value),1)
                result.append(f'{year}-W{int(value):02}')
            except ValueError:
                continue
    return list(dict.fromkeys(result))


def intention_temporelle(question):
    text=normaliser(question)
    weeks=semaines(text)
    days=dates_explicites(text)
    months=[f'{year}-{MOIS[month]:02}' for month,year in re.findall(r'\b('+'|'.join(MOIS)+r')\s+(20\d{2})\b',text)]
    return {'semaines':weeks,'dates':days,'mois':months if not days else [],
            'publication_demandee':bool(re.search(r'date.*publi|quand.*publi',text)),
            'contrainte':bool(weeks or days or months)}


def metadonnees_temporelles(row):
    return {'semaines':semaines(row.get('periode_reference') or ''),
            'dates_document':json.loads(row.get('dates_document_json') or '[]'),
            'date_publication':row.get('date_publication'),
            'qualite_publication':row.get('qualite_date_publication'),
            'date_collecte':row.get('date_collecte')}


def correspondance(row,intention):
    meta=metadonnees_temporelles(row)
    if intention['semaines']:
        return bool(set(meta['semaines']) & set(intention['semaines']))
    verified=meta['date_publication'] if meta['qualite_publication']=='verifiee_dans_document' else None
    dates=([verified] if verified else []) + ([] if intention['publication_demandee'] else meta['dates_document'])
    if intention['dates']:
        return bool(set(dates)&set(intention['dates']))
    if intention['mois']:
        return any(value[:7] in intention['mois'] for value in dates)
    return True


def extraire_faits(corpus):
    records=[]
    audit=[]
    pattern=re.compile(r'(\d[\d ]*) cas pour 100 000 habitants\s*\(IC 95%\s*\[\s*\d+\s*;\s*\d+\s*\]\)')
    for row in corpus[corpus.organisme_source.eq('sentinelles')].to_dict('records'):
        count=0
        for page in json.loads(row['pages_json']):
            text=page['texte']
            for match in pattern.finditer(text):
                start=text.rfind('En France',max(0,match.start()-600),match.start())
                if start<0:
                    continue
                fragment=text[start:match.end()]
                topics=sujets(fragment)&{'ira','diarrhee','varicelle'}
                period=re.search(r'(20\d{2})s(\d{2})',fragment)
                if len(topics)!=1 or not period:
                    continue
                week=f'{period[1]}-W{period[2]}'
                if week not in semaines(row['periode_reference']):
                    continue
                metadata={k:row[k] for k in ['document_id','organisme_source','titre','url_officielle',
                    'chemin_original','sha256_original','format','date_publication','preuve_publication',
                    'date_modification','date_collecte','periode_reference','version_observee_le','qualite_date_publication']}
                metadata={k:None if pd.isna(v) else v for k,v in metadata.items()}
                records.append(metadata|{'passage_id':'fact_'+digest([row['document_id'],page['page'],start,match.end()])[:24],
                    'page':page['page'],'char_start':start,'char_end':match.end(),'texte':fragment,
                    'indicateur':next(iter(topics)),'semaine_mesure':week,
                    'valeur':int(match[1].replace(' ','')),'unite':'cas pour 100 000 habitants',
                    'type_passage':'paragraphe_chiffre_verifie'})
                count+=1
        audit.append({'document_id':row['document_id'],'paragraphes_chiffres':count,
                      'limite':None if count else 'Aucun paragraphe complet reconnu ; aucune valeur reconstruite.'})
    return pd.DataFrame(records),pd.DataFrame(audit)


def parent_complet(text,start,end):
    boundaries=[m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-ZÀ-Ÿ])',text)]
    left=max([0]+[b for b in boundaries if b<=start])
    right=min([len(text)]+[b for b in boundaries if b>=end])
    return text[left:right],left,right


def construire_index_v2(config):
    root=Path(config['root'])
    path=root/config['index_path']
    contract={'base_manifest_sha256':sha256(root/config['base_index_path']/'manifest.json'),
              'implementation_sha256':sha256(__file__)}
    if path.exists():
        if lire(path/'manifest.json')['contrat']!=contract:
            raise ValueError('Index V2 incompatible : choisir un autre dossier.')
        return IndexRecherche(root,path)
    base=IndexRecherche(root,root/config['base_index_path'])
    corpus=pd.read_parquet(root/base.config['corpus_path'])
    facts,audit=extraire_faits(corpus)
    encoder=EncodeurCPU(root,base.config)
    records=facts.to_dict('records')
    vectors=encoder.encoder([texte_indexe(row) for row in records],'passage')
    facts['nombre_tokens']=[len(encoder.charger_tokenizer().encode(texte_indexe(row),add_special_tokens=False)) for row in records]
    if facts.nombre_tokens.max()>base.config['max_length']-2:
        raise ValueError('Un paragraphe dépasse la capacité E5 ; ne pas tronquer la preuve.')
    passages=pd.concat([base.passages.assign(type_passage='original20'),facts],ignore_index=True)
    doc_dates={}
    for row in corpus.to_dict('records'):
        pages=json.loads(row['pages_json'])
        first=pages[0]['texte'] if pages else row['texte'][:5000]
        # La date du titre n'est retenue que si elle est aussi dans le texte réel.
        doc_dates[row['document_id']]=json.dumps(sorted(set(dates_explicites(row['titre'])) & set(dates_explicites(first))))
    passages['dates_document_json']=passages.document_id.map(doc_dates)
    passages['preuve_date_document']='intersection titre et première page/texte principal ; pas URL ni collecte'
    originals={}
    for row in corpus.to_dict('records'):
        pages=json.loads(row['pages_json'])
        if pages:
            for page in pages:
                originals[(row['document_id'],page['page'])]=page['texte']
        else:
            originals[(row['document_id'],None)]=row['texte']
    parents=[]
    for row in passages.to_dict('records'):
        page=None if pd.isna(row['page']) else int(row['page'])
        original=originals[(row['document_id'],page)]
        if original[int(row['char_start']):int(row['char_end'])]!=row['texte']:
            raise ValueError('Position source non conforme : '+row['passage_id'])
        if row.get('type_passage')=='paragraphe_chiffre_verifie':
            start,end=int(row['char_start']),int(row['char_end'])
            end+=int(original[end:end+1]=='.')
            text=original[start:end]
        else:
            text,start,end=parent_complet(original,int(row['char_start']),int(row['char_end']))
        parents.append((text,start,end))
    passages[['texte_parent','parent_start','parent_end']]=pd.DataFrame(parents,index=passages.index)
    path.mkdir(parents=True,exist_ok=False)
    passages.to_parquet(path/'passages.parquet',index=False)
    np.save(path/'embeddings.npy',np.concatenate([base.vecteurs,vectors]),allow_pickle=False)
    tokens=lire(root/config['base_index_path']/'bm25_tokens.json')+[tokenizer_bm25(texte_indexe(row)) for row in records]
    ecrire(path/'bm25_tokens.json',tokens)
    facts.to_parquet(path/'faits_sentinelles.parquet',index=False)
    audit.to_csv(path/'audit_sentinelles.csv',index=False)
    ecrire(path/'manifest.json',{'configuration':base.config,'signature':digest(config),'contrat':contract,
        'origine_index':config['base_index_path'],'manifest_base_sha256':sha256(root/config['base_index_path']/'manifest.json'),
        'corpus_sha256':sha256(root/base.config['corpus_path']),
        'passages_existants':len(base.passages),'nouveaux_paragraphes':len(facts),
        'embeddings_existants_recalcules':False,'pdf_sans_ocr':True,
        'fichiers':{p.name:sha256(p) for p in path.iterdir() if p.is_file()}})
    return IndexRecherche(root,path)
