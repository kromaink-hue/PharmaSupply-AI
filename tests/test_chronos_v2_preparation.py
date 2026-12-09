from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmademand.chronos_v2_preparation import load_config,common_origins,month_close,build_plan


def config():
    return load_config(Path(__file__).resolve().parents[1])


def test_profil_isole_et_entrainement_desactive():
    c=config()
    assert not c['allow_training'] and not c['allow_production_activation']
    assert len(c['profiles']['pollen_covariates'])==3
    assert c['profiles']['v2_candidate']=='v2_pollen_13'
    assert 'spf' not in ' '.join(c['profiles']['pollen_covariates'])
    assert 'chronos_v2_pollen27' in c['adapter_output_template']


def test_origines_test_apres_gel_selection_et_horizons_apparies():
    dates=pd.date_range('2022-01-01','2024-12-01',freq='MS')
    origins=common_origins(dates,'2023-09-01','2024-12-01',[1,3,6],'2023-08-31T22:00:00+00:00')
    assert origins==list(pd.date_range('2023-08-01','2024-06-01',freq='MS'))
    assert all(month_close(o)>=pd.Timestamp('2023-08-31T22:00:00Z') for o in origins)
    assert all(o+pd.DateOffset(months=6)<=pd.Timestamp('2024-12-01') for o in origins)


def test_cloture_en_heure_de_paris_ete_hiver():
    assert month_close('2023-07-01')==pd.Timestamp('2023-07-31T22:00:00Z')
    assert month_close('2023-01-01')==pd.Timestamp('2023-01-31T23:00:00Z')


def fake_data(value):
    rows=[]
    for atc in ['R06A','A02B']:
        for month in pd.date_range('2021-01-01','2024-12-01',freq='MS'):
            rows.append({'atc3':atc,'periode':month,'nombre_boites':100.,
                         **{v:value for v in config()['profiles']['pollen_covariates']}})
    return pd.DataFrame(rows)


def test_les_manques_pollen_ne_changent_pas_la_cohorte_principale():
    active={'atc3':['R06A','A02B'],'medicam_lag':3};c=config()
    a=build_plan(fake_data(np.nan),c,active);b=build_plan(fake_data(10.),c,active)
    keys=['split','atc3','origin_month','horizon','context_length']
    pd.testing.assert_frame_equal(a[keys],b[keys])
    assert not a.pollen_3_present_at_origin.any() and b.pollen_3_present_at_origin.all()


def test_cible_absente_retire_tous_les_horizons_de_la_meme_origine():
    c=config();active={'atc3':['R06A','A02B'],'medicam_lag':3};base=fake_data(10.)
    base.loc[base.atc3.eq('R06A')&base.periode.eq(pd.Timestamp('2023-11-01')),'nombre_boites']=np.nan
    result=build_plan(base,c,active)
    assert result.loc[result.atc3.eq('R06A')&result.origin_month.eq(pd.Timestamp('2023-08-01'))].empty
    other=result.loc[result.atc3.eq('A02B')&result.origin_month.eq(pd.Timestamp('2023-08-01'))]
    assert set(other.horizon)=={1,3,6}
