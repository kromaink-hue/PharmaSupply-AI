"""Inférence GRU expérimentale séparée, sur tenseurs historiques d'origine seulement."""
import json
from pathlib import Path

import pandas as pd

from pharmasupply.ingestion.public_archive import digest


def prepare(root,origin=None,classe='R06A'):
    root=Path(root).resolve()
    validation=json.loads((root/'data/processed/validation_pollen_v1/validation.json').read_text(encoding='utf-8'))
    recipes=validation['checkpoints']['recettes_gru_historiques']
    cases=[];available=None
    for recipe in recipes:
        checkpoint=root/recipe['checkpoint'];prep=(root/recipe['pretraitements']).parent
        metadata=json.loads((checkpoint.parent/'termine.json').read_text(encoding='utf-8'))
        schema=json.loads((prep/'schema_tenseurs.json').read_text(encoding='utf-8'))['etendue']
        if recipe['canaux']!=schema['X'] or len(recipe['canaux'])!=34:
            raise ValueError('Ordre ou nombre des canaux GRU différent de l’entraînement')
        if digest(checkpoint)!=recipe['sha256'] or digest(prep/'parametres_pretraitements.json')!=recipe['pretraitements_sha256']:
            raise ValueError('Poids ou paramètres de prétraitement modifiés')
        if digest(prep/'pretraitements.joblib')!=recipe['objet_pretraitements_sha256']:
            raise ValueError('Objet de prétraitement différent de l’original')
        source=metadata['fichiers_entree']['validation'];tensor=prep/source['chemin']
        if digest(tensor)!=source['sha256']:raise ValueError('Tenseur historique différent de celui du checkpoint')
        meta=pd.read_parquet(prep/'metadonnees_fenetres.parquet')
        meta=meta[meta.jeu.eq('validation')&meta.fenetre.eq(12)&meta.retard_medicam.eq(3)
                  &meta.horizon.eq(recipe['horizon'])&meta.atc3.eq(classe)]
        dates=set(meta.origine_mois)
        available=dates if available is None else available.intersection(dates)
        cases.append({'recipe':recipe,'checkpoint':checkpoint,'tenseur':tensor,'metadata':meta})
    if not available:raise ValueError('Aucune origine historique commune')
    chosen=pd.Timestamp(origin) if origin else max(available)
    if chosen not in available:raise ValueError('Origine absente des tenseurs historiques ; aucune donnée actuelle ou Atmo ne sera substituée')
    prepared=[]
    for case in cases:
        row=case.pop('metadata').loc[lambda d:d.origine_mois.eq(chosen)]
        if len(row)!=1:raise ValueError('Exemple historique absent ou ambigu')
        prepared.append({'horizon':case['recipe']['horizon'],'sample_id':int(row.sample_id.iloc[0]),
            'mois_cible':str(row.cible_mois.iloc[0].date()),'checkpoint':str(case['checkpoint']),
            'tenseur':str(case['tenseur']),'canaux':case['recipe']['canaux']})
    return {'statut':'prepare_historique_uniquement','classe':classe,'origine':str(chosen.date()),
            'modeles':'GRU B16 expérimentaux, profil étendu ; aucun Chronos',
            'unite_physique_rnsa':'non_confirmee','donnees':'tenseurs originaux inchangés, aucune substitution Atmo',
            'checkpoint_actif_modifie':False,'entrainement_execute':False,'inference_executee':False,'cas':prepared}


def infer(root,prepared):
    """Appel explicite uniquement : un exemple historique par horizon, aucun score."""
    import torch
    from pharmasupply.pharmademand.optimisation_gru15 import GRUOptimise
    from pharmasupply.pharmademand.experiences_gru13 import contexte
    from pharmasupply.pharmademand.premiers_modeles import retour_boites
    torch.set_num_threads(1)
    preprocessors=contexte(str(Path(root).resolve()))[0]['pretraitements']
    results=[]
    for case in prepared['cas']:
        lot=torch.load(case['tenseur'],map_location='cpu',weights_only=True)
        checkpoint=torch.load(case['checkpoint'],map_location='cpu',weights_only=True)
        if checkpoint['canaux']!=case['canaux'] or checkpoint['spec']['residuel']:
            raise ValueError('Checkpoint différent du contrat GRU B16 préparé')
        positions=(lot['sample_id']==case['sample_id']).nonzero().flatten()
        if len(positions)!=1:raise ValueError('Identifiant historique absent ou ambigu')
        model=GRUOptimise(checkpoint['entrees'],checkpoint['spec']);model.load_state_dict(checkpoint['state_dict'],strict=True);model.eval()
        horizons=torch.column_stack([lot['horizon'][positions],lot['horizon_from_last_observed'][positions]]).float()
        ids=lot['atc3_id'][positions]
        with torch.inference_mode():
            prediction=model(lot['X'][positions],lot['future_calendar'][positions],ids,horizons).numpy().ravel()
        boxes,raw=retour_boites(prediction,ids.numpy(),preprocessors)
        results.append({'horizon':case['horizon'],'mois_cible':case['mois_cible'],
                        'prevision_boites':float(boxes[0]),'prevision_brute':float(raw[0])})
    return {**prepared,'inference_executee':True,'previsions_historiques':results}
