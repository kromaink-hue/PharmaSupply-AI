"""Contrats d'actualisation sur les mensuels réels du notebook, sans prédictions simulées."""
import copy
import json
import os
from pathlib import Path
import shutil

import pandas as pd
import pytest
import requests

from pharmasupply.pharmademand import automatisation18b as auto
from pharmasupply.pharmademand import sources18b
from pharmasupply.pharmademand.alimentation18b import apply_snapshot
from pharmasupply.pharmademand.moteur import PharmaDemandEngine
from pharmasupply.ingestion.public_archive import digest

RUN=Path(os.environ['PHARMASUPPLY_18B_RUN'])
ROOT=Path(os.environ['PHARMASUPPLY_18B_DATA'])


@pytest.fixture
def qualified():
    path=auto.resolve_snapshot(RUN/'automation/current.json')
    return pd.read_parquet(path.parent/'mensuels.parquet'),pd.read_parquet(path.parent/'calendrier.parquet')


def test_metadata_and_row_order_do_not_invalidate_predictions(qualified):
    monthly,calendar=qualified
    changed=monthly.iloc[::-1].copy()
    changed['available_at']=pd.Timestamp.now(tz='UTC')
    assert auto.semantic_hash(monthly,calendar)==auto.semantic_hash(changed,calendar)
    assert auto.semantic_hash(monthly,calendar)!=auto.semantic_hash(monthly.iloc[:-1],calendar)


def test_new_month_changes_projection_context_but_new_day_does_not():
    pointer={'prediction_signature':'hash-qualified-snapshot'}
    assert auto.current_signature(pointer,'2026-12')==auto.current_signature(pointer,'2026-12')
    assert auto.current_signature(pointer,'2026-12')!=auto.current_signature(pointer,'2027-01')


def test_duplicate_identical_rows_collapse_and_conflicts_fail(qualified):
    monthly,_=qualified
    assert len(auto.normalize_monthly(pd.concat([monthly,monthly.iloc[:1]])))==len(monthly)
    conflict=monthly.iloc[:1].copy()
    conflict['valeur']+=1
    with pytest.raises(ValueError,match='contradictoires'):
        auto.normalize_monthly(pd.concat([monthly,conflict]))


def test_same_qualified_content_does_not_republish_or_request_inference(tmp_path,qualified):
    monthly,calendar=qualified
    reference=pd.Timestamp.now(tz='UTC')
    pharma=pd.DataFrame(columns=['periode','atc3','nombre_boites'])
    first,changed=auto.publish(ROOT,tmp_path,monthly,calendar,pharma,reference,{})
    before=digest(tmp_path/'current.json')
    second,recompute=auto.publish(ROOT,tmp_path,monthly,calendar,pharma,reference+pd.Timedelta(seconds=1),{})
    assert changed and not recompute and first==second
    assert before==digest(tmp_path/'current.json')
    assert len(list((tmp_path/'history').glob('*/manifest.json')))==1


def test_new_real_months_publish_new_inputs_only_once(tmp_path,qualified):
    monthly,calendar=qualified
    old=monthly.loc[monthly.periode<pd.Timestamp('2026-11-01')]
    pharma=pd.DataFrame(columns=['periode','atc3','nombre_boites'])
    ref=pd.Timestamp.now(tz='UTC')
    first,_=auto.publish(ROOT,tmp_path,old,calendar,pharma,ref,{})
    second,changed=auto.publish(ROOT,tmp_path,monthly,calendar,pharma,ref+pd.Timedelta(seconds=1),{})
    third,repeated=auto.publish(ROOT,tmp_path,monthly,calendar,pharma,ref+pd.Timedelta(seconds=2),{})
    assert first['prediction_signature']!=second['prediction_signature']
    assert changed and not repeated and second==third


def test_recent_sources_are_not_downloaded_again(tmp_path,monkeypatch):
    shutil.copytree(RUN/'sources',tmp_path/'sources')
    auto.seed_cache(tmp_path)
    # Panne déjà constatée : la temporisation interdit de marteler le site.
    ref=pd.Timestamp.now(tz='UTC')
    auto.atomic_json(tmp_path/'automation/cache/medicam_failure.json',{'error':'403 déjà journalisé',
        'retry_after':(ref+pd.Timedelta(hours=1)).isoformat()})
    def forbidden(*args,**kwargs):
        raise AssertionError('Aucun téléchargement supplémentaire attendu dans cette fenêtre de cache')
    monkeypatch.setattr(sources18b.Archive,'fetch',forbidden)
    result=auto.update(ROOT,tmp_path,ref)
    assert result['status']=='partial' and (tmp_path/'automation/current.json').exists()
    assert result['sources']['sentinelles']['status']=='ok'


def test_corrupted_snapshot_is_rejected_and_active_pointer_not_replaced(tmp_path,qualified):
    monthly,calendar=qualified
    pointer,_=auto.publish(ROOT,tmp_path,monthly,calendar,pd.DataFrame(columns=['periode','atc3','nombre_boites']),pd.Timestamp.now(tz='UTC'),{})
    file=auto.resolve_snapshot(tmp_path/'current.json')
    (file.parent/'mensuels.parquet').write_bytes(b'corrupted-test-copy')
    with pytest.raises(ValueError,match='Intégrité'):
        apply_snapshot(PharmaDemandEngine(ROOT),tmp_path/'current.json',pd.Timestamp.now(tz='UTC'))
    assert auto.lire(tmp_path/'current.json')==pointer


def test_unavailable_api_retains_last_qualified_snapshot_and_alerts(tmp_path,monkeypatch):
    shutil.copytree(RUN/'sources',tmp_path/'sources')
    auto.seed_cache(tmp_path)
    ref=pd.Timestamp.now(tz='UTC')
    monkeypatch.setattr(sources18b,'sentinel',lambda *a: sources18b.load_cache(tmp_path/'automation/cache','sentinelles'))
    monkeypatch.setattr(sources18b,'calendar',lambda *a: sources18b.load_cache(tmp_path/'automation/cache','calendrier'))
    def unavailable(*args):
        raise requests.Timeout('fixture de panne réseau, aucune donnée produite')
    monkeypatch.setattr(sources18b,'medicam',unavailable)
    first=auto.update(ROOT,tmp_path,ref)
    checksum=digest(tmp_path/'automation/current.json')
    monkeypatch.setattr(sources18b,'sentinel',unavailable)
    second=auto.update(ROOT,tmp_path,ref+pd.Timedelta(seconds=1))
    assert first['status']=='partial' and second['status']=='partial'
    assert second['sources']['sentinelles']['retained_previous']
    assert second['alerts'] and not second['prediction_inputs_changed']
    assert digest(tmp_path/'automation/current.json')==checksum


def test_medicam_reader_never_accepts_changed_historical_counts():
    engine=PharmaDemandEngine(ROOT)
    base=engine.data.frame[['atc3','periode','nombre_boites']].dropna()
    month=base.periode.max()
    data=base[base.periode.eq(month)].copy()
    data['mois']=data.periode.dt.strftime('%Y-%m')
    additions,common=sources18b.qualify_medicam(data,base,engine.config.values['atc3'])
    assert common==16 and additions.empty
    data.loc[data.index[0],'nombre_boites']+=1
    with pytest.raises(ValueError,match='révisions'):
        sources18b.qualify_medicam(data,base,engine.config.values['atc3'])


def test_http_same_inputs_reuse_single_real_job():
    headers={'X-API-Key':(RUN/'state/api.key').read_text().strip()}
    url='http://127.0.0.1:8018'
    first=requests.post(url+'/v1/previsions/actuelles',headers=headers,json={'classes':['R06A']},timeout=30)
    second=requests.post(url+'/v1/previsions/actuelles',headers=headers,json={'classes':['R06A','R01A']},timeout=30)
    assert first.status_code==second.status_code==202
    assert first.json()['id']==second.json()['id']
    state=requests.get(url+'/v1/alimentation',headers=headers,timeout=30).json()
    assert state['automatic'] and state['forecasts']['matches_current_inputs']


def test_status_exposes_dates_errors_and_no_secrets():
    headers={'X-API-Key':(RUN/'state/api.key').read_text().strip()}
    response=requests.get('http://127.0.0.1:8018/v1/alimentation',headers=headers,timeout=30)
    assert response.status_code==200
    payload=response.json()
    assert payload['last_successful_snapshot'] and payload['checked_at']
    assert {'meteo','geodair','medicam','sentinelles','calendrier'}<=set(payload['sources'])
    assert headers['X-API-Key'] not in response.text


def test_official_zip_fallback_and_sheet_name_not_filename(tmp_path,monkeypatch):
    import zipfile
    import requests
    from pharmasupply.ingestion.public_archive import digest
    workbook=next((ROOT/'data/raw/medicam').rglob('2026-07_medic-am-par-classe-atc_serie-mensuelle.xlsx'))
    archive=tmp_path/'official_fixture.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(workbook,'2026_medicam.xlsx')
    requested=[]
    def fetch(self,url,**kwargs):
        requested.append(url)
        if url==sources18b.MEDICAM_URL:
            raise requests.HTTPError('403 page de test ; ZIP officiel disponible dans la fixture')
        assert url==sources18b.OFFICIAL_ZIPS[-1]
        return archive,{'sha256':digest(archive),'first_seen':pd.Timestamp.now(tz='UTC').isoformat()}
    monkeypatch.setattr(sources18b.Archive,'fetch',fetch)
    engine=PharmaDemandEngine(ROOT)
    rows,proof=sources18b.medicam(tmp_path/'cache',pd.Timestamp.now(tz='UTC'),engine.data.frame,engine.config.values['atc3'])
    assert requested==[sources18b.MEDICAM_URL,sources18b.OFFICIAL_ZIPS[-1]]
    assert rows.empty and proof['recouvrement_identique']==16
    assert proof['feuille'].lower()=='2026_atc3_total'
