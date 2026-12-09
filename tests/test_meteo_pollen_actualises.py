import pandas as pd
import numpy as np
import pytest

from pharmasupply.ingestion.public_archive import Archive
from pharmasupply.ingestion.meteo_actualisee import station_months,aggregate,compare
from pharmasupply.ingestion.pollen_actualise import database,insert,atmo_records,rnsa_records,rnsa_xls_records,monthly


def weather(station,value):
    dates=pd.date_range('2026-01-01','2026-01-31')
    return pd.DataFrame({'NUM_POSTE':station,'AAAAMMJJ':dates.strftime('%Y%m%d'),
        'LAT':'48','LON':'2','ALTI':'50','TM':str(value),'TN':str(value-5),
        'TX':str(value+5),'QTM':'0','QTN':'1','QTX':'0'})


def test_meteo_ponderation_groupes_et_stations_completes():
    ref=pd.Timestamp('2026-02-02T00:00:00Z')
    first=pd.concat([weather('a',10),weather('b',20)],ignore_index=True)
    second=weather('c',30)
    stations=pd.concat([station_months(first,'01',ref),station_months(second,'02',ref)])
    assert aggregate(stations).valeur.iloc[0]==22.5
    first.loc[0,'QTM']='2'
    stations=pd.concat([station_months(first,'01',ref),station_months(second,'02',ref)])
    assert aggregate(stations).valeur.iloc[0]==25  # a incomplet : seuls b=20 et c=30


def test_meteo_filtres_geo_coherence_mois_courant():
    d=weather('a',10)
    assert station_months(d,'01',pd.Timestamp('2026-01-15T00:00:00Z')).empty
    d.loc[0,'TX']='0'
    assert station_months(d,'01',pd.Timestamp('2026-02-02T00:00:00Z')).empty
    d=weather('a',10);d['LAT']='0'
    assert station_months(d,'01',pd.Timestamp('2026-02-02T00:00:00Z')).empty


def test_meteo_revision_numerique_explicitement_identifiee():
    index=pd.to_datetime(['2026-01-01'])
    delta=compare(pd.DataFrame({'valeur':[10.001]},index=index),pd.Series([10.],index=index))
    assert not delta.conforme.iloc[0] and delta.ecart.iloc[0]>0


def test_archive_conditionnelle_et_objets_preserves(tmp_path):
    class Response:
        def __init__(self,status,body,etag):
            self.status_code=status;self.body=body;self.url='https://example.org/public'
            self.headers={'ETag':etag}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def raise_for_status(self):pass
        def iter_content(self,*args):yield self.body
    class Session:
        def __init__(self):self.headers=[];self.responses=iter([Response(200,b'v1','a'),Response(304,b'','a'),Response(200,b'v2','b')])
        def get(self,*args,**kwargs):self.headers.append(kwargs['headers']);return next(self.responses)
    session=Session();archive=Archive(tmp_path,session)
    old,p1=archive.fetch('https://example.org/public')
    same,p2=archive.fetch('https://example.org/public')
    new,p3=archive.fetch('https://example.org/public')
    assert old==same and old!=new and old.read_bytes()==b'v1'
    assert p2['first_seen']==p1['first_seen'] and not p2['changed'] and p3['changed']
    assert session.headers[1]['If-None-Match']=='a'


def proof():return {'sha256':'fictif','first_seen':'2026-02-02T14:00:00+00:00','checked_at':'2026-02-02T14:00:00+00:00'}


def atmo(date,issue,value):
    return {'properties':{'code_zone':'31069','type_zone':'commune','date_ech':date,
        'date_dif':issue,'conc_boul':value,'code_boul':2}}


def test_atmo_futur_historise_mais_exclu_du_mensuel(tmp_path):
    conn=database(tmp_path/'p.sqlite')
    rows=list(atmo_records([atmo('2026-02-03','2026-02-02T13:00:00Z',123)],proof()))
    assert all(r['nature']=='prevision_atmo' for r in rows)
    assert insert(conn,rows)==len(rows) and insert(conn,rows)==0
    assert monthly(conn,'2026-02-04T00:00:00Z').empty
    assert conn.execute('SELECT COUNT(*) FROM observations').fetchone()[0]==len(rows)
    conn.close()


def test_pollen_sources_unites_separees_et_mois_complet(tmp_path):
    conn=database(tmp_path/'p.sqlite')
    days=pd.date_range('2026-01-01','2026-01-31')
    records=[]
    for day in days:
        records.extend(atmo_records([atmo(day.date().isoformat(),day.strftime('%Y-%m-%dT13:00:00Z'),10)],proof()))
    insert(conn,records)
    frame=pd.DataFrame({'date':days.strftime('%d/%m/%Y'),'site':'31069','taxon':'BETULA','Total':'20'})
    insert(conn,rnsa_records(frame,proof()))
    result=monthly(conn,'2026-02-05T00:00:00Z')
    pollen=result[result.taxon.eq('BETULA')].set_index(['source','indicateur'])
    assert pollen.loc[('atmo','concentration_modelisee'),'valeur_mensuelle']==10
    assert pollen.loc[('rnsa','total_quotidien_fourni'),'valeur_mensuelle']==20
    assert pd.isna(pollen.loc[('atmo','indice_pollen'),'moyenne_jours_disponibles'])
    assert pollen.loc[('atmo','indice_pollen'),'maximum_mensuel_indice']==2
    assert pollen.loc[('rnsa','total_quotidien_fourni'),'unite']!='grains/m3'
    conn.close()


def test_rnsa_conflit_pas_de_valeur_mensuelle_inventee(tmp_path):
    conn=database(tmp_path/'p.sqlite')
    a=pd.DataFrame({'date':['01/01/2026'],'site':['AGEN'],'taxon':['ALNUS'],'Total':['10']})
    insert(conn,rnsa_records(a,proof()));a['Total']='12';insert(conn,rnsa_records(a,proof()))
    result=monthly(conn,'2026-02-05T00:00:00Z').iloc[0]
    assert result.jours_conflit==1 and pd.isna(result.valeur_mensuelle)
    assert result.qualite=='conflit_a_verifier'
    conn.close()


def test_rnsa_xls_valeurs_natives_zero_et_absence_distincts(monkeypatch):
    import xlrd
    from types import SimpleNamespace
    cells=[['AGEN','ALNUS','BETULA','Total Taxons'],['2026-01-01',0,'',1]]
    class Sheet:
        nrows,ncols=2,4
        def cell_value(self,r,c):return cells[r][c]
        def cell(self,r,c):
            value=cells[r][c]
            kind=xlrd.XL_CELL_EMPTY if value=='' else xlrd.XL_CELL_NUMBER if isinstance(value,int) else xlrd.XL_CELL_TEXT
            return SimpleNamespace(value=value,ctype=kind)
    monkeypatch.setattr(xlrd,'open_workbook',lambda **k:SimpleNamespace(nsheets=1,sheet_by_index=lambda _:Sheet(),datemode=0))
    result=list(rnsa_xls_records(b'fictif',proof()))
    assert len(result)==1 and result[0]['valeur']==0 and result[0]['taxon']=='ALNUS'
    assert result[0]['unite']=='unite_xls_source_non_documentee'


def test_rnsa_reprise_fichier_valide_et_rejet_explicitement_signale(tmp_path):
    import zipfile
    from pharmasupply.ingestion.pollen_actualise import collect_rnsa
    path=tmp_path/'source.zip'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('ok.csv','date;site;taxon;Total\n01/01/2026;AGEN;ALNUS;0\n')
        z.writestr('invalide.csv','date;site;taxon;Total\ndate_invalide;AGEN;ALNUS;1\n')
    class ArchiveFictive:
        def json(self,*a):return {'resources':[{'format':'zip','title':'daily fictif','url':'https://example.org/source.zip'}]},{}
        def fetch(self,*a):return path,proof()
    conn=database(tmp_path/'p.sqlite')
    first=collect_rnsa(ArchiveFictive(),conn)
    assert first['statut']=='partiel' and first['observations_nouvelles']==1
    assert len(first['rejets'])==1 and first['rejets'][0]['fichier']=='invalide.csv'
    second=collect_rnsa(ArchiveFictive(),conn)
    assert second['observations_nouvelles']==0 and second['fichiers_lus']==1
    assert not conn.execute('SELECT * FROM archives_traitees').fetchall()
    conn.close()


def test_rnsa_nouvelle_archive_ne_retraite_pas_les_fichiers_identiques(tmp_path,monkeypatch):
    import zipfile
    from pharmasupply.ingestion import pollen_actualise as module
    path=tmp_path/'source.zip';version=['v1']
    old='date;site;taxon;Total\n01/01/2026;AGEN;ALNUS;0\n'
    with zipfile.ZipFile(path,'w') as z:z.writestr('ancien.csv',old)
    class ArchiveFictive:
        def json(self,*a):return {'resources':[{'format':'zip','title':'daily fictif','url':'https://example.org/source.zip'}]},{}
        def fetch(self,*a):return path,{**proof(),'sha256':version[0]}
    conn=database(tmp_path/'p.sqlite');module.collect_rnsa(ArchiveFictive(),conn)
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('ancien.csv',old)
        z.writestr('nouveau.csv','date;site;taxon;Total\n02/01/2026;AGEN;ALNUS;2\n')
    version[0]='v2';calls=[];original=module.rnsa_records
    def spy(data,p):
        calls.append(data.iloc[0,0]);return original(data,p)
    monkeypatch.setattr(module,'rnsa_records',spy)
    result=module.collect_rnsa(ArchiveFictive(),conn)
    assert result['observations_nouvelles']==1 and calls==['02/01/2026']
    assert conn.execute('SELECT COUNT(*) FROM observations').fetchone()[0]==2
    conn.close()
