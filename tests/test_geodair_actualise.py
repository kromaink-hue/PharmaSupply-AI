import numpy as np
import pandas as pd
import pytest

from pharmasupply.ingestion.geodair_actualise import (
    VARIABLES, daily_v1, monthly_v1, hourly_candidates, compare_v1, compatibility,
    public_collector, publish_accepted,
)


def daily(station='a',org='A',value=10,days=31):
    dates=pd.date_range('2026-01-01',periods=days)
    return pd.DataFrame({'Date de début':dates.strftime('%Y/%m/%d 00:00:00'),
        'Date de fin':(dates+pd.Timedelta(days=1)).strftime('%Y/%m/%d 00:00:00'),
        'Organisme':org,'code site':station,'Polluant':'NO2',"type d'influence":'Fond',
        "type d'évaluation":'mesures fixes','type de valeur':'Moy. journalière',
        'valeur':value,'unité de mesure':'µg-m3','validité':2,'Latitude':48.,'Longitude':2.,
        'couverture de données':75.0})


def test_moyenne_organismes_egaux_et_seuil_mensuel_v1():
    data=pd.concat([daily('a','A',0),daily('b','A',20),daily('c','B',30)],ignore_index=True)
    result=monthly_v1(daily_v1(data),'2026-02-02T00:00:00Z')
    assert result.valeur.iloc[0]==20 and result.organismes.iloc[0]==2
    assert monthly_v1(daily_v1(daily(days=27)),'2026-02-02T00:00:00Z').empty
    assert not monthly_v1(daily_v1(daily(days=28)),'2026-02-02T00:00:00Z').empty
    assert monthly_v1(daily_v1(data),'2026-01-31T00:00:00Z').empty


def test_filtres_v1_negative_couverture_unites_extremes_coordonnees():
    d=daily().iloc[:5].copy()
    d.loc[0,'valeur']=-1;d.loc[1,'couverture de données']=74.9
    d.loc[2,'unité de mesure']='mg/m3';d.loc[3,'valeur']=501;d.loc[4,'Latitude']=np.nan
    assert daily_v1(d).concentration.isna().all()
    assert daily_v1(daily()).concentration.eq(10).all()  # validité >=1, pas seulement ==1


def test_conflits_et_configurations_non_fusionnes():
    a=daily().iloc[:1];b=a.copy();b['valeur']=11
    assert daily_v1(pd.concat([a,b],ignore_index=True)).concentration.isna().all()
    b=a.copy();b["type d'évaluation"]='mesures indicatives'
    assert daily_v1(pd.concat([a,b],ignore_index=True)).concentration.isna().all()


def hours(n):
    times=pd.date_range('2026-01-01',periods=n,freq='h')
    d=daily().iloc[:1].drop(columns=['Latitude','Longitude','couverture de données'])
    d=pd.concat([d]*n,ignore_index=True)
    d['Date de début']=times.strftime('%Y/%m/%d %H:%M:%S')
    d['Date de fin']=(times+pd.Timedelta(hours=1)).strftime('%Y/%m/%d %H:%M:%S')
    d['discriminant']='A';d['type de valeur']='moyenne horaire validée'
    return d


def test_horaire_75_pourcent_et_negatif_non_supprime_avant_moyenne():
    sites=pd.DataFrame({'code site':['a'],'Latitude':[48.],'Longitude':[2.]})
    h=hours(18);h.loc[0,'valeur']=-8
    d=hourly_candidates(h,sites,'2026-02-01T00:00:00Z')
    assert d['couverture de données'].iloc[0]==75
    assert daily_v1(d).concentration.iloc[0]==9  # (-8+17*10)/18
    d=hourly_candidates(hours(17),sites,'2026-02-01T00:00:00Z')
    assert daily_v1(d).concentration.isna().all()
    assert hourly_candidates(h,sites,'2026-01-01T12:00:00Z').empty


def test_validation_exige_les_deux_covariables_et_egalite():
    index=pd.to_datetime(['2026-01-01'])
    base=pd.DataFrame({v:[10.] for v in VARIABLES.values()},index=index)
    rows=pd.DataFrame({'periode':[index[0]]*2,'variable':list(VARIABLES.values()),'valeur':[10.,10.]})
    assert compatibility(compare_v1(rows,base))
    assert not compatibility(compare_v1(rows.iloc[:1],base))
    rows.loc[1,'valeur']=10.001
    assert not compatibility(compare_v1(rows,base))


def test_public_existant_sans_authentification():
    module=public_collector()
    url=module.PUBLIC_INDEX+'2026/FR_E2_2026-01-01.csv'
    assert module.public_object_url(url).startswith(module.PUBLIC_OBJECT_BASE)


def test_e2_incompatible_non_publie_et_journaliers_locaux_identifies(tmp_path):
    q=pd.DataFrame({'periode':pd.to_datetime(['2026-08-01']),
        'variable':[VARIABLES['NO2']],'valeur':[8.],'unite':['ug/m3']})
    e=pd.DataFrame({'periode':pd.to_datetime(['2026-09-01']),
        'variable':[VARIABLES['NO2']],'valeur':[999.],'unite':['ug/m3']})
    r={'cree_le':'2026-12-07T00:00:00+00:00','compatible':False,
       'reproduction_figee':{'fichiers':[{'sha256':'fictif'}]}}
    publish_accepted(tmp_path,q,e,pd.Timestamp('2026-07-01'),r)
    accepted=pd.read_parquet(r['fichier'])
    assert len(accepted)==1 and accepted.valeur.iloc[0]==8
    assert accepted.source.str.contains('journaliers qualifies V1 locaux').all()


@pytest.mark.parametrize('pollution_status,exit_code',[('partiel_e2_incompatible',0),('bloque',2)])
def test_tache_distingue_blocage_raccordement_et_echec_collecte(tmp_path,monkeypatch,pollution_status,exit_code):
    import json,runpy,sys
    from pathlib import Path
    from pharmasupply.ingestion import meteo_actualisee,pollen_actualise,geodair_actualise
    monkeypatch.setattr(meteo_actualisee,'update_weather',lambda root:{'statut':'compatible'})
    monkeypatch.setattr(geodair_actualise,'update_pollution',lambda root:{'statut':pollution_status,'raccordement_autorise':True})
    calls=[]
    def pollen(root):calls.append('pollen');return {'statut':'termine'}
    monkeypatch.setattr(pollen_actualise,'update_pollen',pollen)
    script=Path(__file__).resolve().parents[1]/'scripts/actualiser_meteo_pollen.py'
    monkeypatch.setattr(sys,'argv',[str(script),'--root',str(tmp_path)])
    with pytest.raises(SystemExit) as result:runpy.run_path(str(script),run_name='__main__')
    assert result.value.code==exit_code and calls==['pollen']
    report=json.loads((tmp_path/'data/processed/collecte_meteo_pollen/dernier_passage.json').read_text())
    assert report['sources']['pollution']['statut']==pollution_status
    assert not report['inference_executee']
