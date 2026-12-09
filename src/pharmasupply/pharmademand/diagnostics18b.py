"""Diagnostic ciblé Geod’air sur les fichiers déjà archivés, sans collecte ni injection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.ingestion.geodair_actualise import RENAME, daily_v1, monthly_v1
from pharmasupply.ingestion.public_archive import digest, atomic_json


def geodair(root, output, report=None):
    root=Path(root)
    if report is None:
        report=json.loads((root/'data/processed/geodair_actualise_v1/bilan.json').read_text(encoding='utf-8'))
    month=pd.Timestamp(report['reproduction_figee']['mois']+'-01')
    frozen=[]
    start_column=next(k for k,v in RENAME.items() if v=='debut')
    for source in report['reproduction_figee']['fichiers']:
        path=root/source['fichier']
        if digest(path)!=source['sha256']:
            raise ValueError('Brut V1 altéré')
        for chunk in pd.read_csv(path,sep=';',encoding='utf-8-sig',dtype=str,chunksize=100000):
            subset=chunk.loc[chunk[start_column].str.startswith(month.strftime('%Y/%m/'))]
            if len(subset):frozen.append(subset)
    candidates=[]
    for source in report['sources']:
        data=pd.read_parquet(source['quotidien'])
        data=data.loc[data.date.ge(month)&data.date.lt(month+pd.offsets.MonthBegin())]
        if len(data):candidates.append(data)
    raw=pd.concat(candidates,ignore_index=True)
    a,b=daily_v1(pd.concat(frozen,ignore_index=True)),daily_v1(raw)
    def selected(data):
        return data.loc[data.concentration.notna()&data.evaluation.eq('mesures fixes')&data.metropole&data.influence.eq('Fond')]
    keys=['station','polluant','date','evaluation','influence']
    paired=selected(a)[keys+['concentration']].merge(selected(b)[keys+['concentration']],on=keys,
        validate='one_to_one',how='outer',indicator=True,suffixes=('_v1','_e2'))
    common=paired.loc[paired._merge.eq('both')]
    delta=(common.concentration_e2-common.concentration_v1).abs()
    rounded=raw.copy();rounded['valeur']=rounded.valeur.round(1)
    rounding=monthly_v1(daily_v1(rounded),pd.Timestamp.now(tz='UTC'))
    diagnostic={'mois':str(month.date()),'station_jours_communs':len(common),
        'absents_E2':int(paired._merge.eq('left_only').sum()),'supplementaires_E2':int(paired._merge.eq('right_only').sum()),
        'valeurs_identiques':int(np.isclose(delta,0,rtol=0,atol=1e-10).sum()),
        'ecart_journalier_max':float(delta.max()),'ecart_journalier_moyen':float(delta.mean()),
        'identiques_apres_arrondi_1_decimale':int(np.isclose(common.concentration_e2.round(1),common.concentration_v1,rtol=0,atol=1e-10).sum()),
        'mensuels_v1_et_E2':report['comparaison'],'mensuels_arrondi_test_seulement':rounding[['variable','valeur']].to_dict('records'),
        'correction_appliquee':False,
        'conclusion':'Même panel station/jour ; les moyennes des heures E2 publiées ne reproduisent pas les journaliers qualifiés V1. Un simple arrondi ne suffit pas. Précision et validation amont non reconstituées : E2 reste exclu.'}
    policy_path=Path(__file__).resolve().parents[3]/'config/pharmademand/geodair_e2_policy18b.json'
    if policy_path.exists():
        from pharmasupply.ingestion.geodair_actualise import accepted_tolerance
        policy=json.loads(policy_path.read_text(encoding='utf-8'))
        diagnostic['accepted_under_tolerance']=bool(policy['enabled'] and accepted_tolerance(diagnostic,policy['maximum_daily_delta_ug_m3']))
        diagnostic['conclusion']='Équivalence exacte V1 non atteinte. '+(policy['label'] if diagnostic['accepted_under_tolerance'] else 'Tolérance non satisfaite : E2 non injecté.')
    atomic_json(output,diagnostic)
    return diagnostic
