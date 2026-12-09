"""Cadencer les connecteurs existants ; qualifier Medic'AM avec son lecteur V1 strict."""
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse
import zipfile

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

from pharmasupply.ingestion.public_archive import Archive, atomic_json, digest
from pharmasupply.ingestion.medicam import parse_workbook
from pharmasupply.ingestion.sentinelles import BASE
from pharmasupply.pharmademand.covariables_actualisees import PublicSources

MEDICAM_URL = 'https://www.assurance-maladie.ameli.fr/etudes-et-donnees/medicaments-classe-atc-medicam'
OFFICIAL_ZIPS = [
    'https://www.assurance-maladie.ameli.fr/sites/default/files/2026-01-a-06_medic-am-par-classe-atc_serie-mensuelle.zip',
    'https://www.assurance-maladie.ameli.fr/sites/default/files/2026-07-a-09_medic-am-par-classe-atc_serie-mensuelle.zip']


def load_cache(folder, name):
    path = Path(folder) / (name + '.json')
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding='utf-8'))
    file = Path(folder) / record['file']
    if digest(file) != record['sha256']:
        raise ValueError('Cache source altéré : ' + name)
    return pd.read_parquet(file), record


def save_cache(folder, name, data, record):
    folder = Path(folder)
    payload = data.to_json(date_format='iso', orient='split', double_precision=15)
    import hashlib
    file = name + '_' + hashlib.sha256(payload.encode()).hexdigest() + '.parquet'
    target = folder / file
    if not target.exists():
        data.to_parquet(target)
    record = dict(record, file=file, sha256=digest(target))
    atomic_json(folder / (name + '.json'), record)
    return data, record


def sentinel(folder, reference):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cached = load_cache(folder, 'sentinelles')
    if cached and pd.Timestamp(cached[1]['checked_at']) + pd.Timedelta(hours=24) > reference:
        return cached
    archive = Archive(folder / 'http')
    version_path, _ = archive.fetch(BASE + 'version')
    version = version_path.read_text().strip().strip('"')
    if cached and cached[1]['version'] == version:
        record = dict(cached[1], checked_at=reference.isoformat())
        atomic_json(folder / 'sentinelles.json', record)
        return cached[0], record
    # Le parsing et la moyenne pondérée restent ceux du connecteur V1.
    collector = PublicSources(folder / 'versions' / digest(version_path))
    data = collector.sentinelles()
    if collector.status['sentinelles']['version'] != version:
        raise ValueError('Version Sentinelles modifiée pendant le contrôle')
    return save_cache(folder, 'sentinelles', data,
                      {'checked_at': reference.isoformat(), 'version': version, 'sources': collector.proofs})


def calendar(folder, reference):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cached = load_cache(folder, 'calendrier')
    origin = reference.tz_convert('Europe/Paris').tz_localize(None).to_period('M').start_time
    end = origin + pd.DateOffset(months=6)
    if (cached and pd.Timestamp(cached[1]['checked_at']) + pd.Timedelta(days=7) > reference
            and cached[0].index.max() >= end):
        return cached
    collector = PublicSources(folder / 'checks' / reference.strftime('%Y%m%dT%H%M%S%fZ'))
    data = collector.calendar(origin - pd.DateOffset(months=23), end)
    return save_cache(folder, 'calendrier', data, {'checked_at': reference.isoformat(), 'sources': collector.proofs})


def qualify_medicam(data, baseline, classes):
    data = data.copy()
    data['periode'] = pd.to_datetime(data.mois + '-01')
    if data.duplicated(['atc3', 'periode']).any():
        raise ValueError('Doublons Medic’AM contradictoires ou non résolus')
    if set(data.atc3) != set(classes) or data.groupby('periode').atc3.nunique().ne(16).any():
        raise ValueError('Medic’AM : les seize classes ne sont pas présentes pour chaque mois')
    values = data.nombre_boites.to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
        raise ValueError('Volumes Medic’AM invalides')
    old = baseline.set_index(['atc3', 'periode']).nombre_boites.dropna()
    new = data.set_index(['atc3', 'periode']).nombre_boites
    common = old.index.intersection(new.index)
    if len(common) < 16 or not np.array_equal(old.loc[common], new.loc[common]):
        raise ValueError('Medic’AM : révisions ou absence de recouvrement V1 ; aucune injection automatique')
    result = data.loc[data.periode > baseline.loc[baseline.nombre_boites.notna(), 'periode'].max(),
                      ['atc3', 'periode', 'nombre_boites']].copy()
    return result, len(common)


def medicam(folder, reference, baseline, classes):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cached = load_cache(folder, 'medicam')
    if cached and pd.Timestamp(cached[1]['checked_at']) + pd.Timedelta(hours=24) > reference:
        return cached
    archive = Archive(folder / 'http')
    try:
        page, _ = archive.fetch(MEDICAM_URL, limit=8_000_000)
    except Exception as error:
        # Liens explicitement fournis par le producteur, pas de miroir ni contournement du contrôle humain.
        raw, proof = archive.fetch(OFFICIAL_ZIPS[-1], limit=25_000_000)
        page = None
    candidates = []
    for link in BeautifulSoup(page.read_text(encoding='utf-8') if page else '', 'html.parser').find_all('a', href=True):
        url = urljoin(MEDICAM_URL, link['href'])
        label = link.get_text(' ', strip=True).lower()
        if not urlparse(url).path.lower().endswith('.zip') or 'cumul' in label:
            continue
        years = re.findall(r'20\d{2}', label + ' ' + url)
        if not years:
            continue
        year = max(int(v) for v in years)
        if year > reference.year:
            continue
        semester = 2 if 'juillet' in label else 1
        if urlparse(url).hostname != 'www.assurance-maladie.ameli.fr':
            raise ValueError('Ressource Medic’AM hors domaine officiel')
        candidates.append((year, semester, url))
    if not candidates and page is not None:
        raise ValueError('Publication mensuelle Medic’AM introuvable')
    url = max(candidates)[2] if candidates else OFFICIAL_ZIPS[-1]
    if page is not None:
        raw, proof = archive.fetch(url, limit=25_000_000)
    if cached and cached[1]['source_sha256'] == proof['sha256']:
        record = dict(cached[1], checked_at=reference.isoformat())
        atomic_json(folder / 'medicam.json', record)
        return cached[0], record
    with zipfile.ZipFile(raw) as z:
        if z.testzip() is not None or sum(i.file_size for i in z.infolist()) > 100_000_000:
            raise ValueError('Archive Medic’AM invalide ou excessive')
        # La classe ATC3 total est une feuille du classeur, pas nécessairement son nom de fichier.
        members = [n for n in z.namelist() if n.lower().endswith('.xlsx') and not n.startswith('__MACOSX/')]
        if len(members) != 1:
            raise ValueError('Classeur ATC3 total ambigu dans la publication officielle')
        target = folder / (proof['sha256'] + '.xlsx')
        if not target.exists():
            target.write_bytes(z.read(members[0]))
    observed, details = parse_workbook(target)
    data, common = qualify_medicam(observed, baseline, classes)
    data['available_at'] = proof['first_seen']
    return save_cache(folder, 'medicam', data, {'checked_at': reference.isoformat(), 'source_sha256': proof['sha256'],
        'url': url, 'recouvrement_identique': common, 'feuille': details['source_sheet'],
        'premier_constat': proof['first_seen']})
