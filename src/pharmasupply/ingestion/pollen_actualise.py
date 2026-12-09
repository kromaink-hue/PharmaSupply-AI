"""Historisation pollinique : Atmo modélisé et RNSA mesuré restent séparés."""
import hashlib
import json
import sqlite3
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import Archive, atomic_json, utcnow

CATALOG = 'https://www.data.gouv.fr/api/1/datasets/'
TAXA = {'aul':'ALNUS','boul':'BETULA','oliv':'OLEA','gram':'GRAMINEE','arm':'ARTEMISI','ambr':'AMBROSIA'}
FIELDS = ['code_zone','type_zone','date_ech','date_dif','source','code_qual'] + [p+k for k in TAXA for p in ['code_','conc_']]


def database(path):
    conn=sqlite3.connect(path,timeout=60)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA cache_size=-262144')
    conn.execute('''CREATE TABLE IF NOT EXISTS observations (
        id TEXT PRIMARY KEY, source TEXT, nature TEXT, date TEXT, territoire TEXT,
        type_territoire TEXT, taxon TEXT, indicateur TEXT, unite TEXT, valeur REAL,
        qualite TEXT, emission TEXT, first_seen TEXT, snapshot_sha TEXT)''')
    conn.execute('CREATE INDEX IF NOT EXISTS observations_date ON observations(source,date,territoire,taxon)')
    conn.execute('CREATE TABLE IF NOT EXISTS archives_traitees (sha TEXT PRIMARY KEY, date TEXT)')
    conn.execute('CREATE TABLE IF NOT EXISTS fichiers_traites (archive_sha TEXT, fichier TEXT, PRIMARY KEY (archive_sha,fichier))')
    conn.execute('CREATE TABLE IF NOT EXISTS contenus_traites (sha TEXT PRIMARY KEY)')
    return conn


def insert(conn, records):
    rows=[]
    for r in records:
        # L'identité est indépendante de l'heure de collecte ; conserver les révisions.
        identity=[r[k] for k in ['source','nature','date','territoire','type_territoire','taxon',
                                'indicateur','unite','valeur','qualite','emission']]
        sha=hashlib.sha256(json.dumps(identity,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        rows.append((sha,)+tuple(r[k] for k in ['source','nature','date','territoire','type_territoire','taxon',
            'indicateur','unite','valeur','qualite','emission','first_seen','snapshot_sha']))
    before=conn.total_changes
    conn.executemany('INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',rows)
    conn.commit()
    return conn.total_changes-before


def atmo_records(features, proof):
    for f in features:
        p=f['properties']
        if not p.get('code_zone') or not p.get('date_dif') or not p.get('date_ech'):
            raise ValueError('Territoire, date d’émission ou échéance Atmo manquante')
        target=pd.Timestamp(p['date_ech']).date().isoformat()
        issued=pd.Timestamp(p['date_dif'])
        if issued.tzinfo is None:raise ValueError('Émission Atmo sans fuseau')
        if issued.tz_convert('UTC') > pd.Timestamp(proof['checked_at']):
            raise ValueError('Date d’émission Atmo future')
        nature='estimation_atmo' if target==issued.tz_convert('Europe/Paris').date().isoformat() else 'prevision_atmo'
        for short,taxon in TAXA.items():
            for prefix,indicator,unit in [('conc_','concentration_modelisee','grains/m3'),('code_','indice_pollen','indice_ordinal_source')]:
                raw=p.get(prefix+short)
                try:value=float(raw) if raw is not None else None
                except (TypeError,ValueError):value=None
                if value is not None and (not np.isfinite(value) or value<0):value=None
                yield {'source':'atmo','nature':nature,'date':target,'territoire':str(p['code_zone']),
                    'type_territoire':str(p.get('type_zone','non_precise')),'taxon':taxon,
                    'indicateur':indicator,'unite':unit,'valeur':value,
                    'qualite':'modele_source' if value is not None else 'valeur_absente_ou_invalide',
                    'emission':issued.tz_convert('UTC').isoformat(),'first_seen':proof['first_seen'],
                    'snapshot_sha':proof['sha256']}


def collect_atmo(archive,conn):
    catalog,catalogue_proof=archive.json(CATALOG+'indice-pollen/')
    choices=[r for r in catalog['resources'] if r.get('format')=='wfs']
    if len(choices)!=1:raise ValueError('Catalogue pollen : WFS absent ou ambigu')
    endpoint=choices[0]['url'].split('?')[0]
    cap,proof=archive.fetch(endpoint,{'service':'WFS','version':'2.0.0','request':'GetCapabilities'},limit=5_000_000)
    xml=ET.fromstring(cap.read_bytes())
    layers=[x.text for x in xml.findall('.//{*}FeatureType/{*}Name')]
    layer=next((x for x in layers if x.endswith(':ind_pol')),None)
    if not layer:raise ValueError('Couche pollinique attendue absente : pas de substitution automatique')
    start, count, total, inserted, consistent=0,5000,None,0,True
    snapshots=[]
    while True:
        params={'service':'WFS','version':'2.0.0','request':'GetFeature','typeNames':layer,
            'outputFormat':'application/json','count':count,'startIndex':start,
            'sortBy':'code_zone A,date_ech A','propertyName':','.join(FIELDS)}
        page,p=archive.json(endpoint,params)
        if page.get('type')!='FeatureCollection':raise ValueError('Réponse WFS inattendue')
        features=page.get('features',[])
        matched=page.get('numberMatched')
        if not isinstance(matched,int):raise ValueError('Pagination WFS sans nombre total fiable')
        if total is None:total=matched
        if matched!=total:consistent=False
        inserted+=insert(conn,atmo_records(features,p));snapshots.append(p['sha256'])
        start+=len(features)
        if start>=matched:break
        if not features or start>2_000_000:raise ValueError('Pagination WFS incomplète')
    return {'statut':'collecte' if consistent else 'pagination_source_modifiee',
        'entites_recuperees':start,'observations_nouvelles':inserted,'pages':len(snapshots),
        'snapshots':snapshots,'catalogue':catalogue_proof,
        'limite':'Instantané WFS non transactionnel ; émissions et versions archivées. Les échéances futures sont conservées comme prévisions, jamais comme mesures.'}


def rnsa_records(data, proof):
    if len(data.columns)<4 or 'Total' not in data.columns:raise ValueError('CSV RNSA sans Total fourni')
    data=data.rename(columns={data.columns[0]:'date_source',data.columns[1]:'station',data.columns[2]:'taxon'})
    dates=pd.to_datetime(data.date_source,format='%d/%m/%Y',errors='coerce')
    if dates.isna().any():raise ValueError('Date RNSA invalide : fichier à vérifier')
    for row,date in zip(data.to_dict('records'),dates):
        value=pd.to_numeric(row['Total'],errors='coerce')
        value=float(value) if pd.notna(value) and np.isfinite(value) and value>=0 else None
        if not str(row['station']).strip() or not str(row['taxon']).strip():raise ValueError('Station ou taxon RNSA absent')
        yield {'source':'rnsa','nature':'mesure_rnsa','date':date.date().isoformat(),
            'territoire':str(row['station']).strip(),'type_territoire':'capteur','taxon':str(row['taxon']).strip().upper(),
            'indicateur':'total_quotidien_fourni','unite':'nombre_compte_total_quotidien_fourni',
            'valeur':value,'qualite':'total_source' if value is not None else 'valeur_absente_ou_invalide',
            'emission':None,'first_seen':proof['first_seen'],'snapshot_sha':proof['sha256']}


def collect_rnsa(archive,conn):
    catalog,cp=archive.json(CATALOG+'donnees-historiques-de-surveillance-des-pollens-et-des-moisissures/')
    resources=[r for r in catalog['resources'] if r.get('format')=='zip' and 'daily' in r['title'].lower()]
    if not resources:raise ValueError('Archive quotidienne RNSA absente')
    if len(resources)>1:
        if any(not r.get('last_modified') for r in resources):raise ValueError('Archives RNSA sans chronologie fiable')
        resources.sort(key=lambda r:pd.Timestamp(r['last_modified']),reverse=True)
        if resources[0]['last_modified']==resources[1]['last_modified']:raise ValueError('Archives quotidiennes RNSA ambiguës')
    raw,proof=archive.fetch(resources[0]['url'])
    unchanged=bool(conn.execute('SELECT 1 FROM archives_traitees WHERE sha=?',(proof['sha256'],)).fetchone())
    inserted, files, rejected=0,0,[]
    with zipfile.ZipFile(raw) as z:
        members=[m for m in z.infolist() if m.filename.lower().endswith(('.csv','.xls')) and not m.is_dir()]
        if not members or sum(m.file_size for m in members)>2_000_000_000:
            raise ValueError('Archive RNSA vide ou excessive après décompression')
        for member in members:
            if member.file_size>30_000_000:raise ValueError('CSV RNSA excessif')
            body=z.read(member);content_sha=hashlib.sha256(body).hexdigest()
            if unchanged or conn.execute('SELECT 1 FROM fichiers_traites WHERE archive_sha=? AND fichier=?',
                            (proof['sha256'],member.filename)).fetchone() or conn.execute(
                                'SELECT 1 FROM contenus_traites WHERE sha=?',(content_sha,)).fetchone():
                files+=1
                conn.execute('INSERT OR IGNORE INTO contenus_traites VALUES (?)',(content_sha,));conn.commit()
                continue
            try:
                if member.filename.lower().endswith('.xls'):
                    records=rnsa_xls_records(body,proof)
                else:
                    with z.open(member) as stream:
                        data=pd.read_csv(stream,sep=';',encoding='utf-8-sig',dtype=str)
                    records=rnsa_records(data,proof)
                inserted+=insert(conn,records);files+=1
                conn.execute('INSERT OR IGNORE INTO fichiers_traites VALUES (?,?)',(proof['sha256'],member.filename));conn.commit()
                conn.execute('INSERT OR IGNORE INTO contenus_traites VALUES (?)',(content_sha,));conn.commit()
            except (ValueError,UnicodeError) as e:
                rejected.append({'fichier':member.filename,'erreur':str(e)})
    if not rejected:
        conn.execute('INSERT OR IGNORE INTO archives_traitees VALUES (?,?)',(proof['sha256'],utcnow()));conn.commit()
    return {'statut':('inchange' if unchanged else 'collecte') if not rejected else 'partiel','fichiers_lus':files,'rejets':rejected,
        'observations_nouvelles':inserted,'sha256':proof['sha256'],'catalogue':cp,
        'limite':'CSV : comptes fournis ; XLS : valeurs natives, unité à vérifier. Aucune conversion en grains/m3 et aucun remplacement par Atmo.'}


def rnsa_xls_records(body,proof):
    """Matrices quotidiennes XLS natives ; unité non assimilée aux CSV ni à Atmo."""
    import xlrd
    book=xlrd.open_workbook(file_contents=body)
    if book.nsheets!=1:raise ValueError('Classeur RNSA à plusieurs feuilles : format à vérifier')
    sheet=book.sheet_by_index(0)
    station=str(sheet.cell_value(0,0)).strip()
    columns=[(i,str(sheet.cell_value(0,i)).strip()) for i in range(1,sheet.ncols)
             if str(sheet.cell_value(0,i)).strip() not in ['Total Taxons','Total','']]
    if not station or len({t for _,t in columns})!=len(columns):
        raise ValueError('Station ou taxons XLS RNSA ambigus')
    for row in range(1,sheet.nrows):
        cell=sheet.cell(row,0)
        date=(pd.Timestamp(xlrd.xldate_as_datetime(cell.value,book.datemode))
              if cell.ctype==xlrd.XL_CELL_DATE else pd.to_datetime(cell.value,format='%Y-%m-%d',errors='raise'))
        if pd.isna(date):raise ValueError('Date XLS RNSA absente')
        for col,taxon in columns:
            cell=sheet.cell(row,col)
            if cell.ctype in [xlrd.XL_CELL_EMPTY,xlrd.XL_CELL_BLANK]:continue
            value=pd.to_numeric(cell.value,errors='coerce') if cell.ctype!=xlrd.XL_CELL_ERROR else None
            value=float(value) if pd.notna(value) and np.isfinite(value) and value>=0 else None
            yield {'source':'rnsa','nature':'mesure_rnsa','date':date.date().isoformat(),
                'territoire':station,'type_territoire':'capteur','taxon':taxon.upper(),
                'indicateur':'valeur_quotidienne_xls','unite':'unite_xls_source_non_documentee',
                'valeur':value,'qualite':'valeur_source_unite_a_verifier' if value is not None else 'valeur_absente_ou_invalide',
                'emission':None,'first_seen':proof['first_seen'],'snapshot_sha':proof['sha256']}


def monthly(conn,reference):
    """Mois complets seulement ; concentrations et indices gardent des agrégations distinctes."""
    # Une estimation Atmo du jour J doit avoir été émise le jour J, pas être une ancienne prévision J+1/2.
    query='''WITH ranked AS (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY source,date,territoire,type_territoire,taxon,indicateur
        ORDER BY emission DESC, first_seen DESC,id DESC) AS rn
        FROM observations WHERE source='atmo' AND nature='estimation_atmo' AND first_seen<=?
        AND date<=?
    ), rnsa_daily AS (
        SELECT source,nature,date,territoire,type_territoire,taxon,indicateur,unite,
        CASE WHEN COUNT(DISTINCT valeur)=1 THEN MAX(valeur) END AS valeur,
        CASE WHEN COUNT(DISTINCT valeur)>1 THEN 1 ELSE 0 END AS conflit
        FROM observations WHERE source='rnsa' AND first_seen<=? AND date<=?
        GROUP BY source,date,territoire,type_territoire,taxon,indicateur,unite
    ), daily AS (
        SELECT source,nature,date,territoire,type_territoire,taxon,indicateur,unite,valeur,0 AS conflit
        FROM ranked WHERE rn=1
        UNION ALL SELECT * FROM rnsa_daily
    ) SELECT source,nature,substr(date,1,7) AS periode,territoire,type_territoire,taxon,indicateur,unite,
        COUNT(valeur) AS jours_valides,SUM(conflit) AS jours_conflit,
        AVG(valeur) AS moyenne_jours_disponibles,MAX(valeur) AS maximum_disponible
        FROM daily GROUP BY source,nature,periode,territoire,type_territoire,taxon,indicateur,unite'''
    stamp=pd.Timestamp(reference);date=stamp.tz_convert('Europe/Paris').date().isoformat()
    result=pd.read_sql_query(query,conn,params=[stamp.isoformat(),date,stamp.isoformat(),date])
    if result.empty:return result
    month=pd.to_datetime(result.periode+'-01');days=month.dt.days_in_month
    result['jours_attendus']=days;result['couverture']=result.jours_valides/days
    closed=(month+pd.offsets.MonthBegin()).dt.tz_localize('Europe/Paris').dt.tz_convert('UTC')<=stamp
    complete=closed & result.jours_valides.eq(days) & result.jours_conflit.eq(0)
    ordinal=result.indicateur.eq('indice_pollen')
    result.loc[ordinal,'moyenne_jours_disponibles']=np.nan
    result['valeur_mensuelle']=result.moyenne_jours_disponibles.where(complete & ~ordinal)
    result['maximum_mensuel_indice']=result.maximum_disponible.where(complete & ordinal)
    result['qualite']=np.where(complete,'mois_complet',np.where(result.jours_conflit.gt(0),'conflit_a_verifier','mois_incomplet'))
    result['qualite_unite']=np.where(result.unite.eq('unite_xls_source_non_documentee'),'unite_a_verifier','unite_source')
    return result


def update_pollen(root):
    root=Path(root).resolve();folder=root/'data/processed/pollen_actualise';folder.mkdir(parents=True,exist_ok=True)
    conn=database(folder/'historique.sqlite');report={'cree_le':utcnow(),'injection_chronos':False,'sources':{}}
    try:
        for name,collector in [('atmo',collect_atmo),('rnsa',collect_rnsa)]:
            try:
                archive=Archive(root/'data/raw/actualisation_publique/pollen'/name)
                report['sources'][name]=collector(archive,conn)
            except Exception as e:report['sources'][name]={'statut':'erreur','erreur':type(e).__name__+': '+str(e)}
        table=monthly(conn,utcnow());table.to_parquet(folder/'mensuels.parquet',index=False)
        report['lignes_mensuelles']=len(table)
        report['couverture_historique']=pd.read_sql_query('SELECT source,MIN(date) AS debut,MAX(date) AS fin,COUNT(*) AS versions FROM observations GROUP BY source',conn).to_dict('records')
        report['statut']='termine' if all(x['statut'] in ['collecte','inchange'] for x in report['sources'].values()) else 'partiel'
    finally:conn.close()
    atomic_json(folder/'bilan.json',report)
    return report
