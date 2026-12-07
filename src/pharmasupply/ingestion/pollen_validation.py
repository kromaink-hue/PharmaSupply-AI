"""Contrôle du contrat pollen historique, sans charger ni modifier un modèle."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import digest

POLLEN={'GRAMINEE':'rnsa__graminee__moyenne_90','BETULA':'rnsa__betula__moyenne_90',
        'AMBROSIA':'rnsa__ambrosia__moyenne_90'}


def monthly_historical(daily,reference):
    """Étape 08 : Total fourni, seuil station 90 %, puis stations équipondérées."""
    d=daily.loc[daily.taxon.isin(POLLEN),['station','taxon','date','valeur']].copy()
    d['date']=pd.to_datetime(d.date,errors='raise')
    d['valeur']=pd.to_numeric(d.valeur,errors='coerce')
    keys=['station','taxon','date']
    if d.duplicated(keys).any():
        groups=d.groupby(keys,dropna=False)
        d=groups.agg(valeur=('valeur','first'),distinctes=('valeur','nunique'),
                     lignes=('valeur','size'),presentes=('valeur','count')).reset_index()
        d['distinctes']+=d.lignes.gt(d.presentes).astype(int)
    else:d['distinctes']=1
    d['valeur']=d.valeur.where(d.distinctes.eq(1)&d.valeur.ge(0)&np.isfinite(d.valeur))
    d['periode']=d.date.dt.to_period('M').dt.to_timestamp()
    stations=d.groupby(['station','taxon','periode']).agg(
        moyenne=('valeur','mean'),jours_valides=('valeur','count')).reset_index()
    stations['couverture']=stations.jours_valides/stations.periode.dt.days_in_month
    stop=pd.Timestamp(reference).tz_convert('UTC').tz_localize(None)
    closed=stations.periode+pd.offsets.MonthBegin()<=stop
    stations['moyenne_90']=stations.moyenne.where(stations.couverture.ge(.9)&closed)
    national=stations.groupby(['taxon','periode']).agg(
        valeur=('moyenne_90','mean'),stations_90=('moyenne_90','count')).reset_index()
    national['variable']=national.taxon.map(POLLEN)
    national['unite_historique']='nombre_compte_par_jour'
    national['validation_unite_physique']='non_documentee'
    return stations,national


def normalize_gru(monthly,preprocessors):
    """Paramètres log1p/RobustScaler sauvegardés, sans aucun nouvel ajustement."""
    result=monthly.copy()
    values=[]
    for row in result.itertuples():
        params=preprocessors['externes'][row.variable]
        if params['methode']!='log1p_robust':raise ValueError('Transformation pollen GRU différente du contrat retrouvé')
        scale=float(params['echelle'][0]);center=float(params['centre'][0])
        if not scale>0:raise ValueError('Échelle GRU invalide')
        if pd.isna(row.valeur):values.append(np.nan)
        elif row.valeur<0:raise ValueError('Valeur pollen négative')
        else:values.append((np.log1p(row.valeur)-center)/scale)
    result['valeur_normalisee_gru']=values
    result['manquant']=result.valeur_normalisee_gru.isna()
    # Encodage des tenseurs GRU seulement, jamais imputation d'une observation.
    result['encodage_gru']=result.valeur_normalisee_gru.fillna(0.)
    return result


def inspect_checkpoints(root):
    root=Path(root);processed=root/'data/processed'
    result={'chronos':[],'autres_familles':{},'recettes_gru_historiques':[]}
    for adapter in sorted(processed.glob('chronos*/execution_gpu/fenetre_*/adaptation/adapter')):
        bundle=adapter.parents[3];manifest=json.loads((bundle/'execution_gpu/manifeste.json').read_text(encoding='utf-8'))
        params=json.loads((bundle/'parametres.json').read_text(encoding='utf-8'))
        profile=manifest['configuration']['pilote']['configuration']
        variables=params['configurations'][profile]
        weights=adapter/'adapter_model.safetensors';sha=digest(weights)
        expected=manifest['fichiers'][weights.relative_to(bundle/'execution_gpu').as_posix()]
        if sha!=expected:raise ValueError('Poids Chronos différents du manifeste')
        result['chronos'].append({'checkpoint':str(adapter.relative_to(root)),
            'profil_entraine':profile,'covariables':variables,'pollen':[v for v in variables if v.startswith('rnsa__')],
            'sha256':sha,'entrainement_atteste':manifest['finetuning_execute']})
    prep_meta=json.loads((root/'data/metadata/preparation_modeles_export_courant.json').read_text(encoding='utf-8'))
    prep=root/prep_meta['dossier']
    for pattern in ['gru_base_12_*','architectures_gru_13_*','architectures_mlp_14_*','optimisation_gru_15_*']:
        for folder in processed.glob(pattern):
            base=list((folder/'modeles').glob('*etendue*.pt'))
            trials=list((folder/'essais').glob('etendue_*/modele.pt'))
            result['autres_familles'][folder.name]={'checkpoints_etendus':len(base)+len(trials)}
            if not folder.name.startswith('optimisation_gru_15_'):continue
            for horizon in [1,3,6]:
                trial=folder/'essais'/f'etendue_12_{horizon}_3_B16_s42'
                metadata=json.loads((trial/'termine.json').read_text(encoding='utf-8'))
                sha=digest(trial/'modele.pt')
                if sha!=metadata['fichiers']['modele.pt']:raise ValueError('Poids GRU différents du manifeste')
                pollen=[v for v in metadata['canaux'] if v.startswith('rnsa__')]
                if set(pollen)!=set(POLLEN.values()):raise ValueError('Contrat pollen GRU incomplet')
                result['recettes_gru_historiques'].append({'checkpoint':str((trial/'modele.pt').relative_to(root)),
                    'sha256':sha,'horizon':horizon,'classe_preparable':'R06A','canaux':metadata['canaux'],
                    'pretraitements':str((prep/'parametres_pretraitements.json').relative_to(root)),
                    'pretraitements_sha256':digest(prep/'parametres_pretraitements.json'),
                    'objet_pretraitements_sha256':digest(prep/'pretraitements.joblib'),
                    'source_implementation':'pharmasupply.pharmademand.optimisation_gru15.GRUOptimise',
                    'entrees':'34 canaux : 17 valeurs normalisées et leurs 17 masques ; calendrier futur 5, classe et deux horizons',
                    'statut':'contrat_historique_prepare_non_deploye',
                    'blocages_actuels':['unite_physique_archive_non_documentee','aucun_RNSA_recent_2026_compatible',
                                        'Atmo_non_equivalent_aux_observations_historiques']})
    result['chronos_pollen_entraine_trouve']=any(c['pollen'] and c['entrainement_atteste'] for c in result['chronos'])
    return result
