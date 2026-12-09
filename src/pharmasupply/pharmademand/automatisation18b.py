"""Snapshots atomiques et inférence V1 sur changement des seules entrées qualifiées."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.application.jobs import verrou_processus, lire
from pharmasupply.ingestion.public_archive import atomic_json, digest, utcnow
from pharmasupply.pharmademand.alimentation18b import read_accepted, apply_snapshot, source_table
from pharmasupply.pharmademand.covariables_actualisees import apply_updates
from pharmasupply.pharmademand.moteur import PharmaDemandEngine
from pharmasupply.pharmademand import sources18b


def read_optional(path, default=None):
    return lire(path) if Path(path).exists() else ({} if default is None else default)


def normalize_monthly(data):
    data = data.copy()
    data['periode'] = pd.to_datetime(data.periode)
    data['available_at'] = pd.to_datetime(data.available_at, utc=True, format='mixed')
    keys = ['periode', 'variable']
    if data.groupby(keys).valeur.nunique(dropna=False).gt(1).any():
        raise ValueError('Valeurs mensuelles contradictoires : snapshot refusé')
    if not np.isfinite(data.valeur.to_numpy(float)).all():
        raise ValueError('Valeurs mensuelles non finies : snapshot refusé')
    return data.sort_values(keys + ['available_at']).drop_duplicates(keys).reset_index(drop=True)


def semantic_hash(monthly, calendar, pharma=None):
    """Dates de mesure et valeurs, jamais les dates de collecte ou l'ordre des lignes."""
    parts = [monthly[['periode', 'variable', 'valeur']].sort_values(['periode', 'variable']).reset_index(drop=True),
             calendar.sort_index().sort_index(axis=1)]
    if pharma is not None:
        parts.append(pharma[['periode', 'atc3', 'nombre_boites']].sort_values(['periode', 'atc3']).reset_index(drop=True))
    return hashlib.sha256('|'.join(d.to_json(date_format='iso', orient='split', double_precision=15) for d in parts).encode()).hexdigest()


def resolve_snapshot(pointer):
    pointer = Path(pointer)
    record = lire(pointer)
    if 'snapshot' not in record:
        return pointer
    path = (pointer.parent / record['snapshot']).resolve()
    if not path.is_relative_to(pointer.parent.resolve()) or digest(path) != record['manifest_sha256']:
        raise ValueError('Pointeur de snapshot invalide')
    return path


def publish(root, folder, monthly, calendar, pharma, reference, sources):
    """Ne déplacer le pointeur courant qu'après validation complète et écriture des fichiers."""
    root, folder = Path(root), Path(folder)
    engine = PharmaDemandEngine(root)
    if engine.config.values['adapter_version'] != 'LoRA-V1':
        raise ValueError('Automatisation réservée au contrat V1')
    monthly = normalize_monthly(monthly)
    monthly = apply_updates(engine, monthly, calendar, reference)
    content = semantic_hash(monthly, calendar, pharma)
    origin = reference.tz_convert('Europe/Paris').tz_localize(None).to_period('M').start_time
    start = origin - pd.DateOffset(months=engine.config.values['context_length']-1)
    relevant = monthly.loc[monthly.periode.between(start, origin)]
    relevant_cal = calendar.loc[calendar.index.to_series().between(start, origin+pd.DateOffset(months=6))]
    relevant_pharma = pharma.loc[pharma.periode.between(start, origin)] if len(pharma) else pharma
    input_hash = semantic_hash(relevant, relevant_cal, relevant_pharma)
    signature = hashlib.sha256(json.dumps([input_hash, engine.config.file_sha256,
        digest(engine.config.path('data_path')), str(origin.date())]).encode()).hexdigest()
    current_path = folder / 'current.json'
    old = read_optional(current_path)
    if old.get('content_sha256') == content and old.get('prediction_signature') == signature:
        return old, False
    # Les fichiers sont immuables ; une nouvelle publication n'écrase aucun snapshot.
    target = folder / 'history' / (reference.strftime('%Y%m%dT%H%M%S%fZ') + '_' + content[:12])
    target.mkdir(parents=True)
    monthly.to_parquet(target / 'mensuels.parquet', index=False)
    calendar.to_parquet(target / 'calendrier.parquet')
    names = ['mensuels.parquet', 'calendrier.parquet']
    if len(pharma):
        pharma.to_parquet(target / 'medicam.parquet', index=False)
        names.append('medicam.parquet')
    manifest = {'reference': reference.isoformat(), 'modele':'LoRA-V1', 'covariables':engine.data.covariates,
        'files':{name:digest(target/name) for name in names}, 'sources':sources,
        'content_sha256':content,'prediction_signature':signature,
        'politique':'Mois clos, contrôles V1 inchangés, disponibilités constatées, aucune substitution'}
    atomic_json(target/'manifest.json', manifest)
    # Relire le résultat publié, y compris le contrôle des fichiers et du schéma.
    verified=PharmaDemandEngine(root)
    apply_snapshot(verified, target/'manifest.json', reference)
    from pharmasupply.pharmademand.actualisation import preparer
    preparer(verified,reference,engine.config.values['atc3'],[1,3,6])
    pointer = {'snapshot':(target/'manifest.json').relative_to(folder).as_posix(),
               'manifest_sha256':digest(target/'manifest.json'), 'content_sha256':content,
               'prediction_signature':signature, 'published_at':reference.isoformat()}
    atomic_json(current_path, pointer)
    return pointer, old.get('prediction_signature') != signature


def seed_cache(run):
    """Réutiliser le snapshot contrôlé du notebook, sans nouvelle collecte pour l'initialisation."""
    run = Path(run); previous = run/'sources/manifest.json'
    if not previous.exists():
        return
    manifest = lire(previous)
    for name, expected in manifest['files'].items():
        if digest(previous.parent/name) != expected:
            raise ValueError('Snapshot initial altéré')
    folder = run/'automation/cache';folder.mkdir(parents=True,exist_ok=True)
    if not (folder/'sentinelles.json').exists():
        monthly = pd.read_parquet(previous.parent/'mensuels.parquet')
        sentinel = monthly.loc[monthly.variable.str.startswith('sentinelles__')].copy()
        version = (previous.parent/'originaux/sentinelles_version.bin').read_text().strip().strip('"')
        sources18b.save_cache(folder,'sentinelles',sentinel,{'version':version,'checked_at':manifest['reference'],
            'sources':manifest['sources']['sentinelles_calendriers']})
    if not (folder/'calendrier.json').exists():
        sources18b.save_cache(folder,'calendrier',pd.read_parquet(previous.parent/'calendrier.parquet'),
            {'checked_at':manifest['reference'],'sources':manifest['sources']['sentinelles_calendriers']})


def update(root, run, reference=None):
    """Un passage quotidien ; chaque source a sa cadence et conserve son dernier lot valide."""
    root, run = Path(root), Path(run)
    folder=run/'automation';folder.mkdir(parents=True,exist_ok=True)
    reference=pd.Timestamp(reference or utcnow()).tz_convert('UTC')
    with verrou_processus(folder/'update.lock',timeout=1):
        seed_cache(run)
        previous=read_optional(folder/'status.json')
        status={'checked_at':reference.isoformat(),'sources':{},'alerts':[],
                'last_successful_update':previous.get('last_successful_update')}
        engine=PharmaDemandEngine(root)
        cache=folder/'cache';cache.mkdir(exist_ok=True)
        def component(name, operation):
            failure=read_optional(cache/(name+'_failure.json'))
            try:
                if failure and pd.Timestamp(failure['retry_after'])>reference:
                    raise RuntimeError('Reprise différée après échec : '+failure['error'])
                data,proof=operation()
                (cache/(name+'_failure.json')).unlink(missing_ok=True)
                status['sources'][name]={'status':'ok','checked_at':proof.get('checked_at'),
                    'last_data':str(data.periode.max().date()) if 'periode' in data and len(data) else
                                str(data.index.max().date()) if isinstance(data.index,pd.DatetimeIndex) and len(data) else None}
                return data,proof
            except Exception as error:
                reason=type(error).__name__+': '+str(error)
                if not failure or pd.Timestamp(failure['retry_after'])<=reference:
                    atomic_json(cache/(name+'_failure.json'),{'error':reason,'retry_after':(reference+pd.Timedelta(hours=1)).isoformat()})
                status['sources'][name]={'status':'error','message':reason}
                status['alerts'].append(name+' : '+reason)
                old=sources18b.load_cache(cache,name)
                if old:
                    status['sources'][name]['retained_previous']=True
                    frame=old[0]
                    status['sources'][name]['last_data']=str(frame.periode.max().date()) if 'periode' in frame and len(frame) else None
                    return old
                return None,None
        try:
            sent,sent_proof=component('sentinelles',lambda:sources18b.sentinel(cache,reference))
            cal,cal_proof=component('calendrier',lambda:sources18b.calendar(cache,reference))
            pharma,pharma_proof=component('medicam',lambda:sources18b.medicam(cache,reference,engine.data.frame,engine.config.values['atc3']))
            status['sources']['medicam']['last_qualified_data']=engine.data.coverage['max'].min().strftime('%Y-%m')
            monthly=[sent] if sent is not None else []
            for source,path in [('meteo','meteo_actualisee_v1'),('geodair','geodair_actualise_v1')]:
                try:
                    data,proof=read_accepted(root,'data/processed/'+path+'/courant.json')
                    monthly.append(data)
                    status['sources'][source]={'status':'ok','last_data':str(data.periode.max().date()),'sha256':proof['sha256'],
                        'checked_at':reference.isoformat()}
                    # Conserver le bilan du collecteur, sans injecter ses mois rejetés.
                    quality=read_optional(root/('data/processed/'+path+'/bilan.json'))
                    status['sources'][source]['last_collection_check']=quality.get('cree_le')
                    if quality.get('statut','').startswith(('partiel','bloque')):
                        status['alerts'].append(source+' : '+quality.get('motif',quality.get('erreur',quality['statut'])))
                    elif quality.get('accepted_under_tolerance'):
                        status['alerts'].append(source+' : '+quality['tolerance_policy']['label'])
                except Exception as error:
                    status['sources'][source]={'status':'error','message':str(error)}
                    status['alerts'].append(source+' : '+str(error))
                    # Le snapshot entier déjà publié reste intact si un flux accepté est illisible.
                    raise
            if sent is None or cal is None:
                raise ValueError('Sentinelles ou calendrier qualifié indisponible')
            if pharma is None:
                pharma=pd.DataFrame(columns=['periode','atc3','nombre_boites'])
            pointer,changed=publish(root,folder,pd.concat(monthly,ignore_index=True),cal,pharma,reference,status['sources'])
            status.update(status='partial' if status['alerts'] else 'ok',prediction_inputs_changed=changed,
                content_sha256=pointer['content_sha256'],prediction_signature=pointer['prediction_signature'],
                published_at=pointer['published_at'])
            if not status['alerts']:
                status['last_successful_update']=reference.isoformat()
            status['last_successful_snapshot']=pointer['published_at']
        except Exception as error:
            status.update(status='failed',prediction_inputs_changed=False)
            status['alerts'].append(type(error).__name__+': '+str(error))
        atomic_json(folder/'status.json',status)
        # Journaux locaux et alertes dans PharmaSupply AI ; aucun envoi à un service tiers.
        journal=folder/'events.jsonl'
        if journal.exists() and journal.stat().st_size>1_000_000:
            journal.replace(folder/'events.previous.jsonl')
        with journal.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(status,ensure_ascii=False)+'\n')
        return status


def active_folder():
    value=os.environ.get('PHARMASUPPLY_AUTOMATION_18B')
    return Path(value) if value else None


def current_signature(pointer, month=None):
    from pharmasupply.pharmademand.actualisation import echeances
    month=month or echeances()['origine']
    return hashlib.sha256(json.dumps([pointer.get('prediction_signature'),month]).encode()).hexdigest()


def forecast_status(manager):
    folder=active_folder()
    record=read_optional(folder/'forecast.json')
    current=read_optional(folder/'current.json')
    if record.get('job_id'):
        try:
            job=manager.read(record['job_id'])
        except (OSError,ValueError) as error:
            return {**record,'status':'echec','error':'Journal de prévision absent ou altéré : '+str(error),'matches_current_inputs':False}
        record['status']=job['statut']
        from pharmasupply.pharmademand.actualisation import echeances
        # Migration du premier job du notebook, sans recommencer l'inférence déjà vérifiée.
        if record.get('signature')==current.get('prediction_signature') and job['parametres'].get('origine')==echeances()['origine']:
            record['signature']=current_signature(current)
        if job['statut']=='echec':
            record['error']=job.get('erreur')
        record['matches_current_inputs']=record.get('signature')==current_signature(current)
    else:
        record['status']='non_calculees'
    return record


def ensure_forecasts(root, manager):
    """Réutiliser le job des seize classes tant que ses entrées qualifiées sont identiques."""
    folder=active_folder()
    with verrou_processus(folder/'forecast.lock',timeout=5):
        pointer=lire(folder/'current.json')
        signature=current_signature(pointer)
        record=forecast_status(manager)
        if record.get('signature')==signature and record.get('job_id'):
            job=manager.read(record['job_id'])
            if job['statut']!='echec' or pd.Timestamp(record['requested_at'])+pd.Timedelta(hours=1)>pd.Timestamp.now(tz='UTC'):
                return job
        engine=PharmaDemandEngine(root)
        from pharmasupply.pharmademand.actualisation import echeances
        params={'mode':'actuel',**{k:v for k,v in echeances().items() if k in ['date_reference','origine']},
                'classes':engine.config.values['atc3'],'horizons':[1,3,6],
                'empreinte_sources':signature,
                'source_snapshot':str(resolve_snapshot(folder/'current.json'))}
        job_id=manager.submit('demand',params)
        atomic_json(folder/'forecast.json',{'signature':signature,'job_id':job_id,'requested_at':utcnow()})
        return manager.read(job_id)


def public_status(root, manager):
    folder=active_folder()
    status=read_optional(folder/'status.json')
    inference=read_optional(folder/'last_inference_check.json')
    return {**status,'forecasts':forecast_status(manager),'last_inference_check':inference,'schedule':'Chaque jour à 09:00, Europe/Paris',
            'automatic':True}
