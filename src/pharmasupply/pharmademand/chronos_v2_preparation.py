"""Préparer un protocole V2 pollen isolé : aucun modèle ni entraînement."""
import json
from pathlib import Path
import shutil
from datetime import datetime,timezone

import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import atomic_json,digest
from pharmasupply.pharmademand.chronos16 import construire_entrees


def month_close(month):
    return (pd.Timestamp(month)+pd.offsets.MonthBegin()).tz_localize('Europe/Paris').tz_convert('UTC')


def common_origins(index,start,end,horizons,not_before=None):
    """Tous les horizons partagent l'origine ; gel connu avant l'origine."""
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    dates=[]
    for origin in index:
        if not_before is not None and month_close(origin)<pd.Timestamp(not_before):continue
        if all(start<=origin+pd.DateOffset(months=h)<=end for h in horizons):dates.append(origin)
    return dates


def load_config(code):
    return json.loads((Path(code)/'config/pharmademand/experiments/chronos2_small_lora_v2_pollen.json').read_text(encoding='utf-8'))


def protected_files(root,active):
    paths=[root/'config/pharmademand/chronos2_small_lora_v1.json',root/active['data_path']]
    for w in [12,24]:
        folder=root/active['training_bundle']/'execution_gpu'/f'fenetre_{w}'/'adaptation/adapter'
        paths.extend([folder/'adapter_config.json',folder/'adapter_model.safetensors'])
    return {str(p.relative_to(root)):digest(p) for p in paths}


def build_plan(base,config,active):
    pollen=config['profiles']['pollen_covariates'];months=pd.DatetimeIndex(sorted(base.periode.unique()))
    signals=base.groupby('periode')[pollen].first()
    drug=base.set_index(['atc3','periode']).nombre_boites
    val=config['validation'];test=config['historical_test']
    split_origins={
        'validation':common_origins(months,val['target_start'],val['target_end'],config['horizons'],config['training']['availability_freeze']),
        'test_historique':common_origins(months,pd.Timestamp(test['first_origin_month'])+pd.offsets.MonthBegin(),test['last_target_month'],config['horizons'],val['selection_freeze'])}
    rows=[]
    for split,origins in split_origins.items():
        for w in config['context_lengths']:
            for origin in origins:
                dates=pd.date_range(end=origin,periods=w,freq='MS')
                if not dates.isin(months).all():continue
                coverage=signals.reindex(dates).notna()
                for atc in active['atc3']:
                    cutoff=origin-pd.DateOffset(months=active['medicam_lag'])
                    observed=dates[dates<=cutoff]
                    if not drug.loc[atc].reindex(observed).notna().all():continue
                    targets=[origin+pd.DateOffset(months=h) for h in config['horizons']]
                    if not drug.loc[atc].reindex(targets).notna().all():continue
                    for h,target in zip(config['horizons'],targets):
                        row={'split':split,'atc3':atc,'origin_month':origin,'origin_available_at':month_close(origin),
                             'horizon':h,'target_month':target,'context_length':w,
                             'pollen_3_present_at_origin':bool(coverage.iloc[-1].all()),
                             'pollen_3_complete_over_context':bool(coverage.all().all())}
                        row.update({v+'_context_fraction':float(coverage[v].mean()) for v in pollen})
                        rows.append(row)
    result=pd.DataFrame(rows)
    if result.duplicated(['atc3','origin_month','horizon','context_length','split']).any():raise ValueError('Clés de comparaison dupliquées')
    return result


def prepare(root,code):
    root,code=Path(root).resolve(),Path(code).resolve();config=load_config(code)
    if config['allow_training'] or config['allow_production_activation']:raise ValueError('Ce préparateur ne peut autoriser entraînement ou production')
    active=json.loads((root/config['v1_config']).read_text(encoding='utf-8'))
    safety=protected_files(root,active);source=root/config['source_bundle']
    previous=json.loads((source/'configuration.json').read_text(encoding='utf-8'))
    for key in ['model_id','model_revision','chronos_commit']:
        if config[key]!=previous[key] or config[key]!=active[key]:raise ValueError('Base différente de la V1')
    for key in ['learning_rate','num_steps','batch_size','seed','prediction_length','cross_learning']:
        if config['training'][key]!=previous[key]:raise ValueError('Budget ou protocole différent de la référence V1')
    if config['training']['lora_target_modules']!=previous['lora_config']['target_modules']:
        raise ValueError('Modules LoRA différents de la référence V1')
    pollen=config['profiles']['pollen_covariates'];v1=active['covariates'];v2=v1+pollen
    if len(v1)!=10 or len(v2)!=13 or len(set(v2))!=13:raise ValueError('Profil V2 différent de 10+3')
    audit_path=root/'data/processed/validation_pollen_v1/validation.json'
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    if audit['agregations']['conformes']!=540 or audit['agregations']['ecart_max']!=0:raise ValueError('Validation mensuelle RNSA indisponible')
    base=pd.read_parquet(root/active['data_path'])
    if base.duplicated(['atc3','periode']).any():raise ValueError('Doublons pharmaceutiques')
    monthly=base.groupby('periode')[pollen].first()
    canonical=pd.read_parquet(root/'data/processed/validation_pollen_v1/pollen_historique_normalise_gru.parquet')
    # Comparer les valeurs brutes, sans prendre les colonnes de normalisation GRU.
    canonical=canonical.pivot(index='periode',columns='variable',values='valeur')
    common=monthly.index.intersection(canonical.index)
    if not np.allclose(monthly.loc[common,pollen],canonical.loc[common,pollen],equal_nan=True,rtol=1e-12,atol=1e-10):
        raise ValueError('Les séries polliniques ne correspondent plus aux agrégations validées')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=root/config['output_root']/('preparation_'+stamp);bundle=folder/'bundle_isole';bundle.mkdir(parents=True)
    hashes={}
    for name in ['historique_autorise.parquet','metadonnees_train_validation.parquet','disponibilite_medicam.parquet']:
        shutil.copy2(source/name,bundle/name);hashes[name]=digest(bundle/name)
        if hashes[name]!=digest(source/name):raise ValueError('Copie expérimentale différente de sa source')
    params=json.loads((source/'parametres.json').read_text(encoding='utf-8'))
    if params['configurations']['essentielle']!=v1:raise ValueError('La référence V1 a changé')
    params['configurations']={'essentielle':v1,config['profiles']['v2_candidate']:v2}
    atomic_json(bundle/'parametres.json',params)
    atomic_json(folder/'configuration_experimentale.json',config)
    plan=build_plan(base,config,active);plan.to_parquet(folder/'plan_backtest_apparie.parquet',index=False)
    pharma=base.groupby('atc3').agg(debut=('periode','min'),fin=('periode','max'),mois=('nombre_boites','count')).reset_index()
    pharma.to_csv(folder/'couverture_pharmaceutique.csv',index=False)
    coverage=[]
    for variable in pollen:
        series=monthly[variable].dropna()
        coverage.append({'variable':variable,'debut':str(series.index.min().date()),'fin':str(series.index.max().date()),
                         'mois_renseignes':len(series),'mois_total':len(monthly),'fraction':len(series)/len(monthly)})
    probes=[]
    for w in config['context_lengths']:
        reference,_,_=construire_entrees(bundle,'essentielle',w,active['medicam_lag'],'train')
        candidate,_,_=construire_entrees(bundle,config['profiles']['v2_candidate'],w,active['medicam_lag'],'train')
        if len(reference)!=len(candidate):raise ValueError('Cohortes d’entraînement différentes')
        for a,b in zip(reference,candidate):
            if not np.array_equal(a['target'],b['target'],equal_nan=True):raise ValueError('Cibles V1/V2 différentes')
            if list(b['past_covariates'])!=v2 or list(b['future_covariates'])!=active['known_future_covariates']:
                raise ValueError('Contrat de covariables incorrect')
            if any(not np.isnan(b['past_covariates'][v][-6:]).all() for v in pollen):raise ValueError('Pollen futur divulgué')
        probes.append({'fenetre':w,'exemples_train_v1':len(reference),'exemples_train_v2':len(candidate),
                       'covariables_v1':10,'covariables_v2':13,'calendaires_futures':5,'cibles_identiques':True,'pollen_futur_masque':True})
    summary=plan.groupby(['split','context_length']).agg(origines=('origin_month','nunique'),classes=('atc3','nunique'),
        exemples=('atc3','size'),origine_min=('origin_month','min'),origine_max=('origin_month','max'),
        pollen_3_present=('pollen_3_present_at_origin','sum'),pollen_fenetre_complete=('pollen_3_complete_over_context','sum')).reset_index()
    summary.to_csv(folder/'cohortes_comparaison.csv',index=False)
    if protected_files(root,active)!=safety:raise ValueError('Un actif V1 a été modifié')
    report={'statut':'preparation_terminee_sans_entrainement','sortie':str(folder),'bundle_isole':str(bundle),
            'entrainement_execute':False,'inference_executee':False,'metriques_calculees':False,'v1_inchangee':True,
            'profils':{'essentielle':v1,config['profiles']['v2_candidate']:v2},'couverture_pollen':coverage,
            'mois_pollen_3_simultanement':int(monthly.notna().all(axis=1).sum()),
            'validation_mensuelle':{'reutilisee':True,'comparaisons':540,'ecart_max':0},
            'copies_source_sha256':hashes,'actifs_v1_sha256':safety,'validation_pollen_sha256':digest(audit_path),
            'controle_entrees_natives':probes,'limites':['Unité physique CSV non confirmée ; valeurs natives sans conversion.',
            'CSV historiques jusque décembre 2024 ; XLS public courant jusque mai 2024 : sources distinctes.',
            'Atmo modélisé communal, sans transfert démontré et sans recouvrement local.',
            'Dates de publication historiques et vintages non reconstitués ; conventions de disponibilité V1.',
            'Modèle de fond postérieur aux périodes historiques ; relecture rétrospective, pas validation prospective.',
            'Historique et validations déjà explorés : aucun caractère de holdout entièrement inédit revendiqué.']}
    atomic_json(folder/'preparation.json',report)
    return report
