"""Collecte quotidienne Météo-France et agrégation strictement compatible V1."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import Archive, atomic_json, digest, utcnow

URL = 'https://www.data.gouv.fr/api/1/datasets/donnees-climatologiques-de-base-quotidiennes/'
VARIABLE = 'meteo_tm_groupes_panel_variable'
COLS = ['NUM_POSTE','LAT','LON','ALTI','AAAAMMJJ','TM','QTM','TN','QTN','TX','QTX']


def station_months(frame, department, reference):
    """Même sélection Q0/1, bornes, cohérence et station complète que l'étape 05."""
    d = frame.copy()
    d['date'] = pd.to_datetime(d.AAAAMMJJ, format='%Y%m%d', errors='raise')
    if d.duplicated(['NUM_POSTE','date']).any():
        raise ValueError('Doublons station/jour : fichier à vérifier')
    for col in ['LAT','LON','ALTI','TM','TN','TX']:
        d[col] = pd.to_numeric(d[col], errors='coerce')
    geo = d.LAT.between(41,52) & d.LON.between(-6,10) & d.ALTI.between(-100,5000)
    for col in ['TM','TN','TX']:
        d[col+'_ok'] = d[col].where(d['Q'+col].isin(['0','1']) & d[col].between(-60,60) & geo)
    bad = (d.TN_ok > d.TX_ok) | (d.TM_ok < d.TN_ok-.2) | (d.TM_ok > d.TX_ok+.2)
    d.loc[bad, ['TM_ok','TN_ok','TX_ok']] = np.nan
    d['periode'] = d.date.dt.to_period('M').dt.to_timestamp()
    result = d.groupby(['NUM_POSTE','periode']).agg(
        jours=('TM_ok','count'), valeur=('TM_ok','mean')).reset_index()
    closed = pd.Timestamp(reference).tz_convert('Europe/Paris').tz_localize(None)
    result = result[result.jours.eq(result.periode.dt.days_in_month)
                    & (result.periode + pd.offsets.MonthBegin() <= closed)].copy()
    result['departement'] = department
    return result


def aggregate(stations):
    if stations.empty: raise ValueError('Aucune station complète')
    dep = stations.groupby(['departement','periode']).agg(
        valeur=('valeur','mean'), stations=('NUM_POSTE','nunique')).reset_index()
    return dep.groupby('periode').agg(valeur=('valeur','mean'), groupes=('departement','nunique'),
                                      stations=('stations','sum')).sort_index()


def compare(monthly, baseline):
    overlap = monthly.index.intersection(baseline.dropna().index)
    if overlap.empty: raise ValueError('Aucun mois commun avec la V1 : intégration bloquée')
    result = pd.DataFrame({'recalcule': monthly.loc[overlap,'valeur'], 'v1': baseline.loc[overlap]})
    result['ecart'] = result.recalcule-result.v1
    result['conforme'] = np.isclose(result.recalcule,result.v1,rtol=1e-12,atol=1e-10)
    return result


def reproduce_frozen(root, chosen, baseline, reference, folder):
    """Distinguer une révision des bruts d'un changement d'algorithme ou d'unité."""
    raw_folder=Path(root)/'data/raw/meteo_france'
    pieces, proofs=[],[]
    for dep,resource in sorted(chosen.items()):
        matches=list(raw_folder.glob('*__'+resource['title']+'.csv.gz'))
        if len(matches)!=1:raise ValueError('Brut V1 figé absent ou ambigu pour le département '+dep)
        path=matches[0]
        frame=pd.read_csv(path,compression='gzip',sep=';',usecols=COLS,dtype=str)
        pieces.append(station_months(frame,dep,reference))
        proofs.append({'departement':dep,'fichier':str(path),'sha256':digest(path)})
    delta=compare(aggregate(pd.concat(pieces,ignore_index=True)),baseline)
    delta.to_csv(folder/'controle_reproduction_v1.csv')
    result={'mois':len(delta),'ecart_max':float(delta.ecart.abs().max()),
            'conforme':bool(delta.conforme.all()),'fichiers_figes':proofs}
    atomic_json(folder/'preuve_reproduction_v1.json',result)
    if not result['conforme']:raise ValueError('Le traitement ne reproduit pas la V1 : aucune intégration')
    return {k:v for k,v in result.items() if k!='fichiers_figes'}


def update_weather(root):
    root = Path(root).resolve()
    folder = root/'data/processed/meteo_actualisee_v1'; folder.mkdir(parents=True, exist_ok=True)
    archive_path = root/'data/raw/actualisation_publique/meteo'
    config = json.loads((root/'config/pharmademand/chronos2_small_lora_v1.json').read_text(encoding='utf-8'))
    base = pd.read_parquet(root/config['data_path'],columns=['periode',VARIABLE]).groupby('periode')[VARIABLE].first()
    catalog, catalogue_proof = Archive(archive_path).json(URL)
    reference = pd.Timestamp.now(tz='UTC')
    chosen, frozen, windows = {}, {}, {}
    last_v1_year = base.dropna().index.max().year
    for resource in catalog['resources']:
        m = re.fullmatch(r'QUOT_departement_(\d+)_periode_(\d{4})-(\d{4})_RR-T-Vent',resource['title'])
        if m and 1 <= int(m[1]) <= 95 and int(m[3]) >= last_v1_year and int(m[2]) <= reference.year:
            key=m[1]+'_'+m[2]
            if key in chosen: raise ValueError('Ressource départementale ambiguë : '+key)
            chosen[key] = resource
            windows.setdefault((int(m[2]),int(m[3])),set()).add(m[1])
            if int(m[2]) <= last_v1_year <= int(m[3]):frozen[m[1]]=resource
    expected = {str(i).zfill(2) for i in range(1,96)}
    if not windows or any(deps != expected for deps in windows.values()) or set(frozen)!=expected:
        raise ValueError('Le catalogue ne couvre pas les 95 groupes départementaux V1')
    covered={year for start,end in windows for year in range(start,end+1)}
    if not set(range(last_v1_year,reference.year+1)).issubset(covered):
        raise ValueError('Fenêtre annuelle météo absente : actualisation bloquée')
    transform = digest(Path(__file__))[:16]
    cache = folder/'station_months';cache.mkdir(exist_ok=True)

    def collect(item):
        key, resource = item
        dep=key.split('_')[0]
        raw, proof = Archive(archive_path).fetch(resource['url'])
        cached = cache/(dep+'_'+proof['sha256']+'_'+transform+'_'+reference.strftime('%Y%m')+'.parquet')
        # La sélection des mois clos est refaite à chaque passage, même avec un brut inchangé.
        if cached.exists(): stations = pd.read_parquet(cached)
        else:
            pieces=[]
            for chunk in pd.read_csv(raw,compression='gzip',sep=';',usecols=COLS,dtype=str,chunksize=250000):
                # Les fichiers courants sont petits ; tout doublon à une frontière est contrôlé après lecture.
                pieces.append(chunk)
            data=pd.concat(pieces,ignore_index=True)
            stations=station_months(data,dep,reference)
            stations.to_parquet(cached,index=False)
        return stations, {'departement': dep, 'resource_id':resource['id'], **proof}

    report={'statut':'bloque','cree_le':utcnow(),'variable':VARIABLE,'unite':'degC',
            'catalogue':catalogue_proof,'poids_modifies':False}
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results=list(executor.map(collect, sorted(chosen.items())))
        stations=pd.concat([v[0] for v in results],ignore_index=True)
        report['sources']=[v[1] for v in results]
        monthly=aggregate(stations)
        delta=compare(monthly,base)
        delta.to_csv(folder/'comparaison_v1.csv')
        monthly.to_parquet(folder/'mensuels_proposes.parquet')
        report.update(mois_communs=len(delta),mois_differents=int((~delta.conforme).sum()),
            ecart_max=float(delta.ecart.abs().max()),departements=95,
            fichiers_nouveaux_ou_modifies=sum(s['changed'] for s in report['sources']))
        reproduction=reproduce_frozen(root,frozen,base,reference,folder)
        report['reproduction_figee']=reproduction
        if reproduction['conforme']:
            new=monthly.loc[monthly.index>base.dropna().index.max()].reset_index()
            new['variable']=VARIABLE;new['unite']='degC'
            new['available_at']=max(s['first_seen'] for s in report['sources'])
            new['source']=URL
            import hashlib
            new['sha256_source']=hashlib.sha256(''.join(sorted(s['sha256'] for s in report['sources'])).encode()).hexdigest()
            # Fichier content-addressé, puis pointeur atomique : l'ancien accepté reste préservé.
            sha=new.to_json(date_format='iso').encode()
            sha=hashlib.sha256(sha).hexdigest();report['sha256_agregat']=sha
            target=folder/('mensuels_acceptes_'+sha+'.parquet');new.to_parquet(target,index=False)
            report.update(statut='compatible' if delta.conforme.all() else 'compatible_revisions_source_documentees',mois_actualises=len(new),fichier=str(target),
                dernier_mois=str(new.periode.max().date()) if len(new) else None)
            report['historique_v1_reconserve']=True
            report['politique_revisions']='Égalité du traitement sur les bruts V1 figés ; révisions des bruts publics consignées, seules les périodes postérieures au socle V1 sont proposées.'
            atomic_json(folder/'courant.json',{'fichier':str(target),'sha256':digest(target)})
    except Exception as error:
        report['erreur']=type(error).__name__+': '+str(error)
    atomic_json(folder/'bilan.json',report)
    return report
