"""Actualisation traçable du contrat LoRA V1, sans changer ses poids ni ses entrées.

Les sources incompatibles sont documentées, jamais converties implicitement.
Les absences restent NaN, comme dans les entrées natives d'entraînement Chronos.
"""
import hashlib
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from pharmasupply.ingestion.sentinelles import BASE, parse_dataset
from pharmasupply.ingestion.sentinel_histories import weekly_mean
from pharmasupply.ingestion.school_calendar import ZONES, normalized_intervals, school_days
from pharmasupply.ingestion.meteo_actualisee import update_weather
from pharmasupply.ingestion.geodair_actualise import update_pollution
from pharmasupply.pharmademand.actualisation import prevoir_actuel
from pharmasupply.pharmademand.donnees_moteur import DataAvailabilityError
from pharmasupply.pharmademand.moteur import PharmaDemandEngine

CATALOGUES = {
    'meteo': 'donnees-climatologiques-de-base-quotidiennes',
    'geodair': 'donnees-temps-reel-de-mesure-des-concentrations-de-polluants-atmospheriques-reglementes-1',
    'rnsa': 'donnees-historiques-de-surveillance-des-pollens-et-des-moisissures',
    'atmo': 'indice-pollen',
}
SCHOOL_URL = 'https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/fr-en-calendrier-scolaire/records'
SENTINELLES = {'3': 'sentinelles__grippe__fr', '6': 'sentinelles__diarrhee_aigue__fr'}


def now():
    return pd.Timestamp.now(tz='UTC')


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


class PublicSources:
    """Snapshots locaux immuables ; nouveau dossier par actualisation automatique."""
    def __init__(self, folder, session=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()
        self.proofs = {}
        self.status = {}

    def get(self, url, label, params=None):
        path = self.folder / (label + '.bin')
        meta = path.with_suffix('.source.json')
        if path.exists() and meta.exists():
            body = path.read_bytes()
            proof = json.loads(meta.read_text(encoding='utf-8'))
            if hashlib.sha256(body).hexdigest() != proof['sha256']:
                raise DataAvailabilityError('Snapshot altéré : ' + label)
        else:
            with self.session.get(url, params=params, timeout=(10, 45), stream=True) as response:
                response.raise_for_status()
                if not response.url.startswith('https://'):
                    raise DataAvailabilityError('Source publique sans HTTPS')
                chunks, size = [], 0
                for chunk in response.iter_content(131072):
                    size += len(chunk)
                    if size > 20_000_000:
                        raise DataAvailabilityError('Réponse trop volumineuse : ' + label)
                    chunks.append(chunk)
                body = b''.join(chunks)
                proof = {'url': response.url, 'retrieved_at': now().isoformat(),
                         'last_modified_http': response.headers.get('Last-Modified'),
                         'sha256': hashlib.sha256(body).hexdigest(), 'bytes': len(body),
                         'available_at_policy': 'snapshot_first_seen', 'file': str(path)}
            path.write_bytes(body)
            write_json(meta, proof)
        self.proofs[label] = proof
        return body, proof, path

    def json(self, url, label, params=None):
        body, proof, path = self.get(url, label, params)
        return json.loads(body.decode('utf-8-sig')), proof, path

    def catalogues(self):
        """Découvrir les ressources sélectionnées ; ne pas télécharger les incompatibles."""
        reasons = {
            'meteo': ('controle_quotidien_requis', 'Le connecteur quotidien doit reproduire la V1 figée et documenter les révisions avant toute intégration de mois nouveaux.'),
            'geodair': ('controle_compatibilite_requis', 'La reconstruction E2 doit reproduire les journaliers qualifiés et les deux agrégats V1 avant toute injection.'),
            'rnsa': ('hors_schema_v1', 'Aucune covariable pollen dans le profil essentiel de cet adaptateur ; archives RNSA historiques, aucune actualisation récente présumée.'),
            'atmo': ('hors_schema_v1', 'Indice local modélisé sur trois jours : aucune équivalence avec les mesures historiques RNSA démontrée ; aucune substitution.'),
        }
        for source, slug in CATALOGUES.items():
            try:
                catalog, proof, _ = self.json('https://www.data.gouv.fr/api/1/datasets/' + slug + '/', source + '_catalogue')
                state, reason = reasons[source]
                self.status[source] = {'statut': state, 'motif': reason,
                    'consulte_le': proof['retrieved_at'], 'modifie_le': catalog.get('last_modified'),
                    'ressources': [{k: r.get(k) for k in ['id', 'title', 'url', 'format', 'last_modified']}
                                   for r in catalog.get('resources', [])], 'valeurs_injectees': 0}
            except (requests.RequestException, ValueError, OSError) as error:
                self.status[source] = {'statut': 'indisponible', 'motif': str(error), 'valeurs_injectees': 0}

    def sentinelles(self):
        version_raw, _, _ = self.get(BASE + 'version', 'sentinelles_version')
        version = version_raw.decode().strip().strip('"')
        catalog, _, _ = self.json(BASE + 'indicators', 'sentinelles_catalogue')
        frames = []
        for code, variable in SENTINELLES.items():
            indicator = next(x for x in catalog if str(x['id']) == code)
            choices = [d for d in indicator['datasets'] if d['geo'] == 'PAY'
                       and d['datasource'] == 'rs' and d['time_scale'] == 'week'
                       and 'all' in d['spans'] and 'csv' in d['formats']]
            if len(choices) != 1:
                raise DataAvailabilityError('Dataset Sentinelles RS national ambigu : ' + code)
            dataset = choices[0]
            _, proof, path = self.get(BASE + 'dataset', 'sentinelles_' + code,
                                     {'id': dataset['id'], 'span': 'all', '$format': 'csv'})
            signals = parse_dataset(path, proof, indicator, dataset, version)
            monthly = sentinel_monthly(signals, variable)
            monthly['source'] = proof['url']
            monthly['sha256_source'] = proof['sha256']
            frames.append(monthly)
        after, _, _ = self.get(BASE + 'version', 'sentinelles_version_fin')
        if after.decode().strip().strip('"') != version:
            raise DataAvailabilityError('Version Sentinelles modifiée pendant la collecte')
        self.status['sentinelles'] = {'statut': 'compatible', 'version': version,
                                    'datasets': [SENTINELLES[k] for k in SENTINELLES]}
        return pd.concat(frames, ignore_index=True)

    def calendar(self, start, end):
        records, offset = [], 0
        years = [f'{y}-{y+1}' for y in range(start.year - 1, end.year + 1)]
        where = 'zones in ("Zone A", "Zone B", "Zone C") and annee_scolaire in (' + ','.join('"'+y+'"' for y in years) + ')'
        while True:
            page, proof, _ = self.json(SCHOOL_URL, 'vacances_' + str(offset),
                {'where': where, 'limit': 100, 'offset': offset,
                 'order_by': 'start_date,location,zones,description'})
            batch = page['results']
            records.extend(batch)
            if len(records) >= page['total_count']:
                break
            if not batch or offset >= 9900:
                raise DataAvailabilityError('Pagination scolaire incomplète')
            offset += len(batch)
        holiday_dates = []
        for year in range(start.year, end.year + 1):
            holidays, _, _ = self.json(f'https://calendrier.api.gouv.fr/jours-feries/metropole/{year}.json', 'feries_' + str(year))
            dates = pd.to_datetime(list(holidays), errors='raise')
            if len(dates) < 10 or any(d.year != year for d in dates):
                raise DataAvailabilityError('Calendrier férié incomplet ou invalide')
            holiday_dates.extend(dates)
        result = calendar_monthly(records, holiday_dates, start, end)
        self.status['vacances'] = {'statut': 'compatible_sous_controle_recouvrement', 'enregistrements': len(records)}
        self.status['feries'] = {'statut': 'compatible', 'territoire': 'metropole'}
        return result


def sentinel_monthly(signals, variable):
    """Même moyenne des taux hebdomadaires pondérée par jours, mois complet requis."""
    data = signals[['periode_debut', 'valeur']].rename(columns={'periode_debut': 'date'})
    data['date'] = pd.to_datetime(data.date)
    values = weekly_mean(data, 'date', 'valeur')
    result = values.rename('valeur').reset_index().rename(columns={'month': 'periode'})
    result['periode'] = pd.to_datetime(result.periode + '-01')
    result['variable'] = variable
    result['available_at'] = pd.to_datetime(signals.available_at, utc=True).max()
    result['unite'] = 'moyenne_taux_hebdomadaire_pour_100000_habitants'
    return result


def calendar_monthly(records, holiday_dates, start, end):
    rows = []
    for month in pd.date_range(start, end, freq='MS'):
        stop = month + pd.offsets.MonthBegin()
        coverage, reason = school_days(month, stop, records)
        if coverage is None:
            raise DataAvailabilityError(f'Calendrier scolaire incomplet {month:%Y-%m} : {reason}')
        days = pd.date_range(month, stop - pd.Timedelta(days=1), freq='D')
        fractions = []
        for zone in ZONES:
            mask = np.zeros(len(days), dtype=bool)
            for year in [month.year - 1, month.year]:
                intervals, _ = normalized_intervals(records, zone, f'{year}-{year+1}')
                for interval in intervals:
                    if interval['kind'] != 'pont':  # V1 : vacances, pas vacances OU pont.
                        mask |= (days >= interval['start']) & (days < interval['end'])
            fractions.append(float(mask.mean()))
        holidays = pd.DatetimeIndex(holiday_dates)
        rows.append({'periode': month, 'cal__mois_sin': float(np.sin(2*np.pi*month.month/12)),
            'cal__mois_cos': float(np.cos(2*np.pi*month.month/12)), 'cal__jours_mois': len(days),
            'cal__jours_feries_hors_weekend': int(((holidays >= month) & (holidays < stop) & (holidays.dayofweek < 5)).sum()),
            'cal__vacances_fraction_moyenne_abc': float(np.mean(fractions))})
    return pd.DataFrame(rows).set_index('periode')


def apply_updates(engine, monthly, calendar, reference):
    """Modifier seulement les entrées en mémoire ; aucun historique ou poids écrit."""
    reference = pd.Timestamp(reference).tz_convert('UTC')
    old = engine.data.calendar
    common = old.index.intersection(calendar.index)
    if common.empty or not np.allclose(old.loc[common], calendar.loc[common, old.columns], rtol=1e-12, atol=1e-12):
        raise DataAvailabilityError('Calendrier actualisé incompatible avec les agrégations V1 sur le recouvrement')
    engine.data.calendar = pd.concat([old, calendar.loc[~calendar.index.isin(old.index), old.columns]]).sort_index()
    if monthly.duplicated(['periode', 'variable']).any():
        raise DataAvailabilityError('Doublons de covariables mensuelles')
    used = monthly.loc[(pd.to_datetime(monthly.available_at, utc=True) <= reference)
        & ((monthly.periode + pd.offsets.MonthBegin()).dt.tz_localize('Europe/Paris').dt.tz_convert('UTC') <= reference)].copy()
    if not set(used.variable).issubset(set(engine.data.covariates) - set(engine.data.calendars)):
        raise DataAvailabilityError('Covariable extérieure au contrat LoRA V1')
    if used.empty or not np.isfinite(used.valeur).all():
        raise DataAvailabilityError('Aucune actualisation mensuelle exploitable')
    series = engine.data.series.reset_index()
    rows = []
    for code in engine.config.values['atc3']:
        part = series.loc[series.atc3.eq(code)].set_index('periode')
        part = part.reindex(part.index.union(pd.DatetimeIndex(used.periode.unique()))).copy()
        part['atc3'] = code
        for variable, group in used.groupby('variable'):
            part.loc[group.periode, variable] = group.set_index('periode').valeur
        rows.append(part.reset_index(names='periode'))
    engine.data.series = pd.concat(rows, ignore_index=True).set_index(['atc3', 'periode']).sort_index()
    return used


def execute(root, output, classe='R06A'):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'inference/manifest.json').exists():
        raise FileExistsError('Inférence déjà publiée dans ce dossier ; choisir une nouvelle sortie, sans écraser la précédente.')
    collector = PublicSources(output / 'sources')
    report = {'entrainement_execute': False, 'v1_modifiee': False, 'statut': 'bloque',
              'classe': classe, 'sortie': str(output)}
    try:
        engine = PharmaDemandEngine(root)
        report['contrat'] = engine.config.values
        report['transformations'] = 'Entrées Chronos natives float32 en unités brutes ; aucun StandardScaler/log1p externe (chronos16.construire_entrees).'
        collector.catalogues()
        monthly = collector.sentinelles()
        weather = update_weather(root)
        collector.status['meteo'] = weather
        weather_ok = weather['statut'].startswith('compatible')
        if weather_ok:
            monthly = pd.concat([monthly, pd.read_parquet(weather['fichier'])], ignore_index=True)
        pollution = update_pollution(root)
        collector.status['geodair'] = pollution
        pollution_ok = bool(pollution.get('raccordement_autorise'))
        if pollution_ok:
            monthly = pd.concat([monthly, pd.read_parquet(pollution['fichier'])], ignore_index=True)
        origin = now().tz_convert('Europe/Paris').tz_localize(None).to_period('M').start_time
        start = origin - pd.DateOffset(months=11)
        end = origin + pd.DateOffset(months=6)
        calendar = collector.calendar(start, end)
        reference = now()
        used = apply_updates(engine, monthly, calendar, reference)
        used = used.loc[used.periode.between(start, origin)]
        used.to_parquet(output / 'observations_actualisees.parquet', index=False)
        used.to_csv(output / 'observations_actualisees.csv', index=False)
        calendar.to_parquet(output / 'calendrier_actualise.parquet')
        result = prevoir_actuel(engine, reference=reference, classes=[classe], horizons=[1, 3, 6])
        report['statut'] = ('previsions_covariables_compatibles_actualisees' if weather_ok and pollution['statut']=='compatible' else
                           'previsions_partielles_pollution_qualifiee_locale_uniquement' if weather_ok and pollution_ok else
                           'previsions_partielles_pollution_non_actualisee' if weather_ok
                           else 'previsions_partielles_covariables_environnementales_non_actualisees')
        report['reference'] = reference.isoformat()
        report['sources_utilisees'] = sorted(used.variable.unique().tolist())
        report['manques_contexte'] = {k: int(result.context[k].isna().sum()) for k in engine.data.covariates}
        report['limites'] = [('Météo quotidienne compatible intégrée uniquement après le socle V1 ; révisions historiques consignées.'
                             if weather_ok else 'Météo non actualisée : consulter le bilan de compatibilité.'),
            ('Pollution intégrée depuis les seuls mois autorisés du bilan ; journaliers locaux et E2 distingués dans les provenances.' if pollution_ok
             else 'Geod’air E2 non substitué aux agrégats V1 : contrôle de compatibilité non satisfait.'),
            'Pollen archivé séparément, hors contrat LoRA.',
            'Observations inconnues conservées NaN selon le contrat natif, sans imputation.',
            'Historique pharmaceutique inchangé ; retard réel documenté, projection indicative.',
            'La disponibilité des nouvelles données est leur constat actuel, pas une publication historique reconstituée.']
        result.provenance['actualisation_exogene'] = {'sources': collector.proofs,
            'decisions_sources': collector.status, 'limites': report['limites'],
            'donnees_mensuelles': 'observations_actualisees.parquet', 'manques_contexte': report['manques_contexte']}
        result.export(output / 'inference')
        report['previsions'] = result.forecasts.to_dict('records')
        report['modele'] = engine.predictor.trace
    except (ValueError, OSError, RuntimeError, requests.RequestException, KeyError, StopIteration) as error:
        report['erreur'] = type(error).__name__ + ': ' + str(error)
    finally:
        report['sources'] = collector.status
        report['provenances_http'] = collector.proofs
        write_json(output / 'actualisation.json', report)
        render_report(output, report)
    return report


def render_report(output, report):
    """Rapport local lisible : vrais résultats, contexte, fraîcheur et limites."""
    output = Path(output)
    blocks = ['<!doctype html><html lang="fr"><meta charset="utf-8">',
        '<title>PharmaDemand — actualisation LoRA V1</title>',
        '<style>body{font:16px system-ui;margin:2rem;color:#153a3d}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccd;padding:6px}section{overflow:auto;margin:2rem 0}.limit{background:#fff2d5;padding:1rem}</style>',
        '<h1>Actualisation des covariables — Chronos-2 Small + LoRA V1</h1>',
        '<p>Statut : ' + escape(report['statut']) + '</p>']
    if report.get('erreur'):
        blocks.append('<p class="limit">' + escape(report['erreur']) + '</p>')
    for message in report.get('limites', []):
        blocks.append('<p class="limit">' + escape(message) + '</p>')
    if report.get('previsions'):
        frame = pd.DataFrame(report['previsions'])
        blocks.append('<section><h2>Prévisions réellement calculées</h2>' + frame[
            ['atc3','horizon','mois_cible','prevision_boites','p10','p90','derniere_consommation_connue','horizon_from_last_observed']
        ].to_html(index=False) + '</section>')
    inference = output / 'inference'
    for name, title in [('contexte_utilise.parquet','Contexte réellement utilisé (NaN = observation absente, non inventée)'),
                        ('calendrier_futur_utilise.parquet','Seules entrées futures : calendrier connu')]:
        path = inference / name
        if path.exists():
            blocks.append('<section><h2>' + title + '</h2>' + pd.read_parquet(path).to_html(index=False) + '</section>')
    path = output / 'observations_actualisees.parquet'
    if path.exists():
        table = pd.read_parquet(path)
        blocks.append('<section><h2>Observations actualisées : unités, dates et provenance</h2>' + table.to_html(index=False) + '</section>')
    rows = [{'source': name, 'statut': data['statut'], 'motif': data.get('motif',''),
             'consulte_le': data.get('consulte_le','')} for name,data in report.get('sources',{}).items()]
    blocks.append('<section><h2>Compatibilité des sources</h2>' + pd.DataFrame(rows).to_html(index=False) + '</section>')
    proofs = [{'snapshot': name, 'url': data['url'], 'collecte_utc': data['retrieved_at'],
               'sha256': data['sha256']} for name,data in report.get('provenances_http',{}).items()]
    blocks.append('<section><h2>Snapshots publics utilisés ou contrôlés</h2>' + pd.DataFrame(proofs).to_html(index=False) + '</section>')
    blocks.append('<p>Aucun entraînement, aucune modification de poids. Les quantiles ne sont pas calibrés ; ce calcul ne valide pas la performance.</p></html>')
    (output / 'rapport.html').write_text('\n'.join(blocks), encoding='utf-8')
