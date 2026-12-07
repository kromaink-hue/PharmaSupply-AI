import numpy as np
import pandas as pd
import pytest

from pharmasupply.ingestion.pollen_validation import POLLEN,monthly_historical,normalize_gru


def observations(station,value,days=31,start='2026-01-01'):
    return pd.DataFrame({'station':station,'taxon':'GRAMINEE',
        'date':pd.date_range(start,periods=days),'valeur':value})


def test_90_pourcent_et_stations_equiponderees():
    d=pd.concat([observations('A',0,31),observations('B',20,28)],ignore_index=True)
    stations,national=monthly_historical(d,'2026-02-02T00:00:00Z')
    assert national.valeur.iloc[0]==10 and national.stations_90.iloc[0]==2
    assert stations.loc[stations.station.eq('B'),'couverture'].iloc[0]==28/31
    assert monthly_historical(observations('A',20,27),'2026-02-02T00:00:00Z')[1].valeur.isna().all()


def test_fermeture_mois_et_annee_bissextile():
    d=observations('A',10,26,'2024-02-01')
    assert monthly_historical(d,'2024-03-02T00:00:00Z')[1].valeur.isna().all()  # 26/29 <90 %
    d=observations('A',10,27,'2024-02-01')
    assert monthly_historical(d,'2024-03-02T00:00:00Z')[1].valeur.iloc[0]==10
    assert monthly_historical(d,'2024-02-28T00:00:00Z')[1].valeur.isna().all()


def test_conflits_absences_et_negatifs_sans_imputation():
    d=observations('A',10);other=d.iloc[:1].copy();other['valeur']=np.nan
    d.loc[1,'valeur']=-1
    stations,national=monthly_historical(pd.concat([d,other],ignore_index=True),'2026-02-02T00:00:00Z')
    assert stations.jours_valides.iloc[0]==29 and national.valeur.iloc[0]==10


def test_scaler_gru_existant_et_masque_zero_distinct_de_manquant():
    variable=POLLEN['GRAMINEE']
    monthly=pd.DataFrame({'variable':variable,'valeur':[0.,np.expm1(10),np.nan]})
    params={'externes':{variable:{'methode':'log1p_robust','centre':[2.],'echelle':[4.]}}}
    result=normalize_gru(monthly,params)
    assert result.encodage_gru.tolist()==[-.5,2.,0.]
    assert result.manquant.tolist()==[False,False,True]
    assert pd.isna(result.valeur_normalisee_gru.iloc[2])


def test_transformation_differente_refusee():
    variable=POLLEN['GRAMINEE']
    with pytest.raises(ValueError,match='Transformation'):
        normalize_gru(pd.DataFrame({'variable':[variable],'valeur':[10.]}),
                      {'externes':{variable:{'methode':'standard'}}})
