"""Complément du collecteur public Geod'air : candidats E2, contrôle V1 bloquant."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import Archive, atomic_json, digest, utcnow

VARIABLES={'NO2':'geodair__no2__moyenne_organismes','PM2.5':'geodair__pm2_5__moyenne_organismes'}
CATALOGUE='https://www.data.gouv.fr/api/1/datasets/donnees-temps-reel-de-mesure-des-concentrations-de-polluants-atmospheriques-reglementes-1/'
RENAME={'Date de début':'debut','Date de fin':'fin','Organisme':'organisme','code site':'station',
        'Polluant':'polluant',"type d'influence":'influence',"type d'évaluation":'evaluation',
        'type de valeur':'type_valeur','valeur':'valeur','unité de mesure':'unite',
        'validité':'validite','Latitude':'latitude','Longitude':'longitude','couverture de données':'couverture'}


def public_collector():
    """Réutiliser découverte, contrôle CSV et collecteur réseau déjà présents."""
    path=Path(__file__).resolve().parents[3]/'scripts/telecharger_geodair_brut.py'
    spec=importlib.util.spec_from_file_location('geodair_public_existant',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def normalize_unit(value):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(value)) if not unicodedata.combining(c)).lower().strip().replace('μ','u').replace('µ','u')


def daily_v1(frame):
    """Filtres de l'étape 07, y compris conflits, quarantaine et configurations."""
    d=frame.rename(columns=RENAME).copy()
    for col in ['valeur','validite','latitude','longitude','couverture']:
        d[col]=pd.to_numeric(d[col].astype('string').str.replace(',','.',regex=False),errors='coerce')
    for col in ['debut','fin']:d[col]=pd.to_datetime(d[col],format='%Y/%m/%d %H:%M:%S',errors='coerce')
    d['polluant']=d.polluant.replace({'NO₂':'NO2','PM2,5':'PM2.5'})
    d['date']=d.debut.dt.normalize()
    keys=['station','polluant','debut','fin','type_valeur','evaluation','influence']
    signatures=d.assign(signature=d.valeur.astype('string').fillna('<missing>')).groupby(keys,dropna=False).signature.transform('nunique')
    d['conflit']=signatures.gt(1)
    d=d.drop_duplicates(keys)
    geo=d.latitude.between(-90,90)&d.longitude.between(-180,180)&~(d.latitude.eq(0)&d.longitude.eq(0))
    duration=(d.fin-d.debut).dt.total_seconds()/3600
    retained=(d.validite.ge(1)&d.unite.map(normalize_unit).isin(['ug-m3','ug/m3','ug/m³','ug.m-3'])
              &d.valeur.notna()&d.valeur.ge(0)&~d.conflit&geo&duration.between(23.99,24.01)&d.couverture.ge(75))
    d=d[d.polluant.isin(VARIABLES)&d.type_valeur.eq('Moy. journalière')].copy()
    d['retenu']=retained.loc[d.index]
    d['concentration']=d.valeur.where(d.retenu&d.valeur.le(500))
    multiples=d.loc[d.retenu].groupby(['station','polluant','date']).size()
    ambiguous=pd.MultiIndex.from_frame(d[['station','polluant','date']]).isin(multiples[multiples.gt(1)].index)
    d.loc[ambiguous,'concentration']=np.nan
    d['metropole']=geo.loc[d.index]&d.latitude.between(41,52)&d.longitude.between(-6,10)
    return d


def monthly_v1(daily,reference):
    q=daily.loc[daily.concentration.notna()&daily.evaluation.eq('mesures fixes')&daily.metropole].copy()
    q['periode']=q.date.dt.to_period('M').dt.to_timestamp()
    stations=q.groupby(['station','polluant','periode']).agg(
        valeur=('concentration','mean'),jours=('date','nunique'),organisme=('organisme','first'),
        influence=('influence','first'),influences=('influence','nunique')).reset_index()
    closed=pd.Timestamp(reference).tz_convert('UTC').tz_localize(None)
    stations=stations.loc[(stations.jours/stations.periode.dt.days_in_month>=.9)
        &(stations.periode+pd.offsets.MonthBegin()<=closed)&stations.influences.eq(1)&stations.influence.eq('Fond')]
    org=stations.groupby(['polluant','periode','organisme']).agg(valeur=('valeur','mean'),stations=('station','nunique')).reset_index()
    result=org.groupby(['polluant','periode']).agg(valeur=('valeur','mean'),organismes=('organisme','nunique'),stations=('stations','sum')).reset_index()
    result['variable']=result.polluant.map(VARIABLES);result['unite']='ug/m3'
    return result


def compare_v1(monthly,baseline):
    rows=[]
    for variable in VARIABLES.values():
        old=baseline[variable].dropna()
        new=monthly.loc[monthly.variable.eq(variable)].set_index('periode').valeur
        common=old.index.intersection(new.index)
        for date in common:
            rows.append({'variable':variable,'periode':date,'v1':float(old.loc[date]),
                'recalcule':float(new.loc[date]),'ecart':float(new.loc[date]-old.loc[date]),
                'conforme':bool(np.isclose(new.loc[date],old.loc[date],rtol=1e-12,atol=1e-10))})
    return pd.DataFrame(rows,columns=['variable','periode','v1','recalcule','ecart','conforme'])


def compatibility(delta):
    covered=set(delta.variable) if len(delta) else set()
    return covered==set(VARIABLES.values()) and bool(delta.conforme.all())


def accepted_tolerance(diagnostic, maximum):
    """Politique explicite, sans déclarer un arrondi ou une équivalence exacte."""
    return bool(diagnostic['station_jours_communs']>0 and diagnostic['absents_E2']==0
        and diagnostic['supplementaires_E2']==0 and np.isfinite(diagnostic['ecart_journalier_max'])
        and diagnostic['ecart_journalier_max']<=maximum+1e-10)


def authorize_e2(root, folder, report):
    policy_path=Path(__file__).resolve().parents[3]/'config/pharmademand/geodair_e2_policy18b.json'
    if not policy_path.exists():return False
    policy=json.loads(policy_path.read_text(encoding='utf-8'))
    if not policy['enabled'] or not report['reproduction_figee']['compatible']:return False
    from pharmasupply.pharmademand.diagnostics18b import geodair
    diagnostic=geodair(root,Path(folder)/'diagnostic_tolerance.json',report)
    approved=accepted_tolerance(diagnostic,policy['maximum_daily_delta_ug_m3'])
    report['accepted_under_tolerance']=approved
    report['tolerance_policy']=policy
    report['motif']=policy['label'] if approved else 'Tolérance E2 dépassée ou panel différent : E2 non injecté.'
    return approved


def frozen_control(root,baseline,month,folder):
    registry=json.loads((root/'data/metadata/consolidation_sources_autorisees.json').read_text(encoding='utf-8'))
    source=next(s for s in registry['sources'] if s['code']=='geodair')
    inventory=pd.read_parquet((root/source['fichier']).parent/'inventaire_sources.parquet')
    inventory=inventory.loc[~inventory.copie_contenu&inventory.fichier.str.endswith(
        ('_'+str(month.year)+'.csv','_'+str(month.year)+'.csv.gz'))]
    pieces=[];proofs=[]
    for row in inventory.itertuples():
        path=root/row.fichier
        if digest(path)!=row.source_id:raise ValueError('Un brut Geodair V1 figé a changé : contrôle impossible')
        proofs.append({'fichier':row.fichier,'sha256':row.source_id})
        for chunk in pd.read_csv(path,sep=';',encoding='utf-8-sig',dtype=str,chunksize=100000):
            pieces.append(chunk)
    if not pieces:raise ValueError('Bruts V1 absents pour le mois commun')
    monthly=monthly_v1(daily_v1(pd.concat(pieces,ignore_index=True)),pd.Timestamp.now(tz='UTC'))
    monthly.to_parquet(folder/'mensuels_qualifies_figes.parquet',index=False)
    delta=compare_v1(monthly,baseline);delta.to_csv(folder/'reproduction_v1_figee.csv',index=False)
    result={'compatible':compatibility(delta),'mois':month.strftime('%Y-%m'),
            'comparaison':delta.assign(periode=delta.periode.astype(str)).to_dict('records'),'fichiers':proofs,
            'mensuels':str(folder/'mensuels_qualifies_figes.parquet')}
    atomic_json(folder/'preuve_v1_figee.json',result)
    if not result['compatible']:raise ValueError('Le calcul ne reproduit pas la V1 figée : intégration bloquée')
    return result


def publish_accepted(folder,qualified,e2,overlap,report):
    """Origines explicites : journaliers V1 locaux et E2 si compatible ou accepté sous tolérance explicite."""
    local=qualified.loc[qualified.periode>overlap].copy()
    local['source']='Geodair : exports journaliers qualifies V1 locaux, collecte du 2026-11-05'
    local['sha256_source']=hashlib.sha256(''.join(p['sha256'] for p in report['reproduction_figee']['fichiers']).encode()).hexdigest()
    local['available_at']=report['cree_le']
    pieces=[local]
    if report.get('compatible') or report.get('accepted_under_tolerance'):
        recent=e2.loc[(e2.periode>overlap)&~e2.periode.isin(local.periode)].copy()
        recent['source']=CATALOGUE+(' — E2 provisoire, tolérance explicite 0.5 ug/m3' if report.get('accepted_under_tolerance') else '')
        recent['available_at']=max(s['first_seen'] for s in report['sources'])
        recent['sha256_source']=hashlib.sha256(''.join(s['sha256'] for s in report['sources']).encode()).hexdigest()
        pieces.append(recent)
    accepted=pd.concat(pieces,ignore_index=True)
    if accepted.empty:return
    sha=hashlib.sha256(accepted.to_json(date_format='iso').encode()).hexdigest()
    target=folder/('mensuels_acceptes_'+sha+'.parquet');accepted.to_parquet(target,index=False)
    report.update(raccordement_autorise=True,fichier=str(target),mois_actualises=int(accepted.periode.nunique()),
                  dernier_mois_accepte=str(accepted.periode.max().date()),
                  origine_mois_acceptes=accepted[['periode','source']].drop_duplicates().assign(periode=lambda x:x.periode.astype(str)).to_dict('records'))
    atomic_json(folder/'courant.json',{'fichier':str(target),'sha256':digest(target)})


def hourly_candidates(frame,stations,reference):
    """Candidats quotidiens E2, jamais déclarés équivalents aux journaliers qualifiés."""
    d=frame.loc[frame.Polluant.isin(VARIABLES)].copy()
    d['start']=pd.to_datetime(d['Date de début'],format='%Y/%m/%d %H:%M:%S',errors='raise')
    d['end']=pd.to_datetime(d['Date de fin'],format='%Y/%m/%d %H:%M:%S',errors='raise')
    d['number']=pd.to_numeric(d.valeur.astype('string').str.replace(',','.',regex=False),errors='coerce')
    keys=['code site','Polluant','start','end',"type d'évaluation","type d'influence",'discriminant']
    count=d.assign(signature=d.number.astype('string').fillna('<missing>')).groupby(keys,dropna=False).signature.transform('nunique')
    valid=(pd.to_numeric(d['validité'],errors='coerce').ge(1)&d.number.notna()&np.isfinite(d.number)
           &d['unité de mesure'].map(normalize_unit).isin(['ug-m3','ug/m3','ug/m³','ug.m-3'])
           &(d.end-d.start).eq(pd.Timedelta(hours=1))&count.eq(1)
           &d.start.dt.minute.eq(0)&d.start.dt.second.eq(0))
    d['value_ok']=d.number.where(valid)
    d=d.drop_duplicates(keys);d['date']=d.start.dt.normalize()
    group=['code site','Polluant','date',"type d'évaluation","type d'influence",'discriminant']
    result=d.groupby(group,dropna=False).agg(valeur=('value_ok','mean'),heures=('value_ok','count'),Organisme=('Organisme','first')).reset_index()
    stop=pd.Timestamp(reference).tz_convert('UTC').tz_localize(None)
    result=result[result.date+pd.Timedelta(days=1)<=stop].copy()
    result['Date de début']=result.date.dt.strftime('%Y/%m/%d 00:00:00')
    result['Date de fin']=(result.date+pd.Timedelta(days=1)).dt.strftime('%Y/%m/%d 00:00:00')
    result['couverture de données']=result.heures/24*100
    result['validité']=1;result['unité de mesure']='ug/m3';result['type de valeur']='Moy. journalière'
    result=result.merge(stations,on='code site',how='left',validate='many_to_one')
    result['coordonnees_absentes']=result.Latitude.isna()|result.Longitude.isna()
    # Ni arrondi inventé ni fusion arbitraire d'instruments parallèles.
    return result


def update_pollution(root,start=None,end=None):
    root=Path(root).resolve();folder=root/'data/processed/geodair_actualise_v1';folder.mkdir(parents=True,exist_ok=True)
    archive_path=root/'data/raw/actualisation_publique/geodair'
    archive=Archive(archive_path);helper=public_collector();reference=pd.Timestamp.now(tz='UTC')
    report={'statut':'bloque','cree_le':utcnow(),'injection_chronos':False,'sources':[]}
    try:
        config=json.loads((root/'config/pharmademand/chronos2_small_lora_v1.json').read_text(encoding='utf-8'))
        baseline=pd.read_parquet(root/config['data_path'],columns=['periode',*VARIABLES.values()]).groupby('periode').first()
        overlap=max(baseline[v].dropna().index.max() for v in VARIABLES.values())
        report['reproduction_figee']=frozen_control(root,baseline,overlap,folder)
        qualified=pd.read_parquet(report['reproduction_figee']['mensuels'])
        publish_accepted(folder,qualified,pd.DataFrame(),overlap,report)
        first_new=qualified.periode.max()+pd.offsets.MonthBegin()
        first=pd.Timestamp(start) if start else overlap
        closed_day=reference.tz_localize(None).normalize()-pd.Timedelta(days=1)
        last=min(pd.Timestamp(end),closed_day) if end else closed_day
        catalog,cp=archive.json(CATALOGUE);report['catalogue']=cp
        refs=[r for r in catalog['resources'] if r['format']=='xls' and r['title'].startswith('Dataset D')]
        if len(refs)!=1:raise ValueError('Référentiel public des stations absent ou ambigu')
        raw,rp=archive.fetch(refs[0]['url']);report['referentiel']=rp
        sites=pd.read_excel(raw,sheet_name='AirQualityStations',engine='xlrd',dtype=str)
        sites=sites.rename(columns={'NatlStationCode':'code site'})[['code site','Latitude','Longitude']].drop_duplicates()
        if sites['code site'].duplicated().any():raise ValueError('Coordonnées publiques ambiguës : pas de choix silencieux')
        for c in ['Latitude','Longitude']:sites[c]=pd.to_numeric(sites[c],errors='coerce')
        urls=[]
        for year in range(first.year,last.year+1):
            urls.extend(helper.list_public_objects(archive.session,370,year))
        report['dernier_fichier_public']=max(url.rsplit('/',1)[-1][6:-4] for url in urls)
        selected=[]
        for url in urls:
            date=pd.Timestamp(url.rsplit('/',1)[-1][6:-4])
            if first<=date<=last and (start is not None or date.to_period('M')==overlap.to_period('M') or date>=first_new):
                selected.append((date,url))
        if not selected:raise ValueError('Aucune observation horaire dans la période demandée')
        selected.sort();report['premier_fichier']=str(selected[0][0].date());report['dernier_fichier']=str(selected[-1][0].date())
        cache=folder/'quotidiens_candidats';cache.mkdir(exist_ok=True)
        state_path=folder/'collecte.json';state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
        transform=digest(Path(__file__))[:16]

        def collect(item):
            date,url=item;old=state.get(url)
            # Les sept derniers jours sont recontrôlés ; les versions archivées ne sont jamais écrasées.
            if old and date<last-pd.Timedelta(days=7) and Path(old['file']).exists():
                path=Path(old['file']);proof={**old,'changed':False}
            else:path,proof=Archive(archive_path).fetch(helper.public_object_url(url))
            with path.open('rb') as stream:prefix=stream.read(4096)
            if not helper.is_csv(prefix):raise ValueError('Réponse E2 non CSV : '+url)
            target=cache/(proof['sha256']+'_'+rp['sha256'][:12]+'_'+transform+'.parquet')
            if not target.exists():
                data=pd.read_csv(path,sep=';',encoding='utf-8-sig',dtype=str)
                times=pd.to_datetime(data['Date de début'],format='%Y/%m/%d %H:%M:%S',errors='raise')
                if not times.dt.normalize().eq(date).all():raise ValueError('Dates incompatibles avec le nom du fichier E2')
                prepared=hourly_candidates(data,sites,reference);prepared.to_parquet(target,index=False)
            return proof,str(target)

        with ThreadPoolExecutor(max_workers=2) as executor:
            for proof,target in executor.map(collect,selected):
                state[proof['url']]=proof
                # Les URL redirigées ne remplacent pas l'identité publiée dans l'index.
                original=selected[len(report['sources'])][1];state[original]=proof
                report['sources'].append({**proof,'quotidien':target})
                atomic_json(state_path,state)
        pieces=[pd.read_parquet(s['quotidien']) for s in report['sources']]
        candidates=pd.concat(pieces,ignore_index=True)
        report['jours_fichiers']=len(selected)
        report['fichiers_nouveaux_ou_modifies']=sum(s['changed'] for s in report['sources'])
        report['coordonnees_absentes']=int(candidates.coordonnees_absentes.sum())
        monthly=monthly_v1(daily_v1(candidates),reference)
        monthly.to_parquet(folder/'mensuels_candidats.parquet',index=False)
        delta=compare_v1(monthly,baseline);delta.to_csv(folder/'comparaison_v1.csv',index=False)
        report['comparaison']=delta.assign(periode=delta.periode.astype(str)).to_dict('records')
        report['compatible']=compatibility(delta)
        report['dernier_mois_candidat']=str(monthly.periode.max().date()) if len(monthly) else None
        report['nature']='E2 provisoire ; moyenne des valeurs horaires publiées, sans arrondi quotidien supposé'
        if report['compatible']:
            report['statut']='compatible'
            publish_accepted(folder,qualified,monthly,overlap,report)
        elif authorize_e2(root,folder,report):
            report['statut']='compatible_sous_tolerance'
            publish_accepted(folder,qualified,monthly,overlap,report)
        else:
            report['statut']='partiel_e2_incompatible'
            report['motif']='Les journaliers reconstruits depuis E2 ne reproduisent pas les deux covariables V1 sur les mois communs. Aucune substitution.'
    except Exception as error:report['erreur']=type(error).__name__+': '+str(error)
    atomic_json(folder/'bilan.json',report)
    return report
