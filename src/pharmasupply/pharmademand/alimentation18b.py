"""Alimenter le contrat V1 avec les mensuels officiels qualifiés, sans réentraînement."""
import json
import os
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import atomic_json, digest
from pharmasupply.pharmademand.covariables_actualisees import PublicSources, apply_updates, now
from pharmasupply.pharmademand.donnees_moteur import DataAvailabilityError


def read_accepted(root, relative):
    """Lire le fichier mensuel autorisé par son pointeur et contrôler son empreinte."""
    pointer = Path(root) / relative
    record = json.loads(pointer.read_text(encoding='utf-8'))
    path = Path(record['fichier'])
    if not path.is_file():
        # Le pointeur Windows accompagne les mêmes fichiers montés sous Linux.
        name = PureWindowsPath(record['fichier']).name
        path = pointer.parent / name
    if not path.is_file() or digest(path) != record['sha256']:
        raise DataAvailabilityError('Mensuels qualifiés absents ou altérés : ' + relative)
    return pd.read_parquet(path), {'pointeur': relative, 'fichier': path.name, 'sha256': digest(path)}


def collect(root, output):
    """Réutiliser Sentinelles/calendriers et les publications météo/Geod’air déjà validées."""
    from pharmasupply.pharmademand.moteur import PharmaDemandEngine
    root, output = Path(root).resolve(), Path(output).resolve()
    if (output / 'manifest.json').exists():
        raise FileExistsError('Utiliser un nouveau dossier de collecte, sans écraser un snapshot validé')
    collector = PublicSources(output / 'originaux')
    sentinel = collector.sentinelles()
    weather, weather_proof = read_accepted(root, 'data/processed/meteo_actualisee_v1/courant.json')
    pollution, pollution_proof = read_accepted(root, 'data/processed/geodair_actualise_v1/courant.json')
    stamp = now()
    origin = stamp.tz_convert('Europe/Paris').tz_localize(None).to_period('M').start_time
    calendar = collector.calendar(origin - pd.DateOffset(months=23), origin + pd.DateOffset(months=6))
    stamp = now()
    monthly = pd.concat([sentinel, weather, pollution], ignore_index=True)
    monthly['periode'] = pd.to_datetime(monthly.periode)
    monthly['available_at'] = pd.to_datetime(monthly.available_at, utc=True, format='mixed')
    engine = PharmaDemandEngine(root)
    if engine.config.values['adapter_version'] != 'LoRA-V1' or len(engine.data.covariates) != 10:
        raise DataAvailabilityError('Le notebook 18b exige le contrat V1 original à dix covariables')
    used = apply_updates(engine, monthly, calendar, stamp)
    used.to_parquet(output / 'mensuels.parquet', index=False)
    calendar.to_parquet(output / 'calendrier.parquet')
    manifest = {'reference': stamp.isoformat(), 'modele': 'LoRA-V1', 'covariables': engine.data.covariates,
                'files': {name: digest(output / name) for name in ['mensuels.parquet', 'calendrier.parquet']},
                'sources': {'sentinelles_calendriers': collector.proofs, 'meteo': weather_proof, 'geodair': pollution_proof},
                'politique': 'Mois clos, disponibilité constatée conservée, unités V1 brutes, aucune imputation ni substitution'}
    atomic_json(output / 'manifest.json', manifest)
    return manifest


def apply_snapshot(engine, pointer, reference):
    from pharmasupply.pharmademand.automatisation18b import resolve_snapshot
    pointer = resolve_snapshot(pointer)
    folder = Path(pointer).resolve().parent
    manifest = json.loads(Path(pointer).read_text(encoding='utf-8'))
    c = engine.config.values
    if manifest['modele'] != 'LoRA-V1' or manifest['covariables'] != c['covariates']:
        raise DataAvailabilityError('Snapshot incompatible avec les dix covariables V1')
    reference = pd.Timestamp(reference)
    if reference.tzinfo is None:
        reference = reference.tz_localize('Europe/Paris')
    reference = reference.tz_convert('UTC')
    if pd.Timestamp(manifest['reference']) > reference:
        raise DataAvailabilityError('Snapshot collecté après la date demandée ; aucune disponibilité rétrospective inventée')
    for name, expected in manifest['files'].items():
        if name not in ['mensuels.parquet', 'calendrier.parquet', 'medicam.parquet'] or digest(folder / name) != expected:
            raise DataAvailabilityError('Intégrité du snapshot mensuel invalide')
    if not {'mensuels.parquet', 'calendrier.parquet'} <= set(manifest['files']):
        raise DataAvailabilityError('Snapshot mensuel incomplet')
    monthly = pd.read_parquet(folder / 'mensuels.parquet')
    used = apply_updates(engine, monthly, pd.read_parquet(folder / 'calendrier.parquet'), reference)
    if 'medicam.parquet' in manifest['files']:
        pharma = pd.read_parquet(folder/'medicam.parquet')
        if pharma.duplicated(['atc3','periode']).any() or not set(pharma.atc3)<=set(c['atc3']):
            raise DataAvailabilityError('Doublons ou classes Medic’AM non autorisés')
        if not np.isfinite(pharma.nombre_boites).all() or pharma.nombre_boites.lt(0).any() or pharma.nombre_boites.mod(1).ne(0).any():
            raise DataAvailabilityError('Comptages Medic’AM invalides')
        pharma = pharma.loc[pd.to_datetime(pharma.available_at,utc=True).le(reference)].copy()
        current = engine.data.series
        changes = pharma.set_index(['atc3','periode'])
        old = current.nombre_boites.dropna()
        common = old.index.intersection(changes.index)
        if not np.array_equal(old.loc[common],changes.loc[common,'nombre_boites']):
            raise DataAvailabilityError('Révision Medic’AM non autorisée dans le snapshot')
        current = current.reindex(current.index.union(changes.index))
        current.loc[changes.index,'nombre_boites']=changes.nombre_boites
        engine.data.series=current.sort_index()
        engine.data.frame=engine.data.series.reset_index()
        engine.data.volumes=engine.data.frame.set_index(['periode','atc3']).nombre_boites
        engine.pharma_availability=pd.to_datetime(changes.available_at,utc=True)
    engine.data.hashes.update({str(folder / name): expected for name, expected in manifest['files'].items()})
    engine.monthly_sources = manifest
    return used


def source_table(engine, context):
    names = {'cal__': 'Calendriers officiels', 'sentinelles__': 'Réseau Sentinelles',
             'meteo_': 'Météo-France', 'geodair__': 'LCSQA / Geod’air'}
    rows = []
    for variable in engine.data.covariates:
        dates = context.loc[context[variable].notna(), 'periode']
        source = next(name for prefix, name in names.items() if variable.startswith(prefix))
        rows.append({'variable': variable, 'source': source,
                     'dernier_mois_utilise': dates.max().strftime('%Y-%m') if len(dates) else None,
                     'valeurs_utilisees': int(len(dates)), 'manquantes': int(context[variable].isna().sum())})
    return rows


def forecast(root, classes=None, reference=None):
    """Point d'entrée local pour le notebook ; mêmes moteur et préparation que l'API."""
    from pharmasupply.pharmademand.moteur import PharmaDemandEngine
    from pharmasupply.pharmademand.actualisation import prevoir_actuel, date_paris
    engine = PharmaDemandEngine(root)
    pointer = os.environ.get('PHARMASUPPLY_MONTHLY_SNAPSHOT')
    if not pointer:
        raise DataAvailabilityError('Configurer le snapshot officiel qualifié avant de prévoir')
    apply_snapshot(engine, pointer, date_paris(reference))
    result = prevoir_actuel(engine, reference, classes, [1, 3, 6])
    result.provenance['alimentation_mensuelle'] = engine.monthly_sources
    result.provenance['fraicheur'] = source_table(engine, result.context)
    return engine, result
