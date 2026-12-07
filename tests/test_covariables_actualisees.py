"""Contrat, temporalité et agrégations de l'actualisation V1 (sans modèle)."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from pharmasupply.pharmademand.covariables_actualisees import (
    PublicSources, SENTINELLES, apply_updates, calendar_monthly, sentinel_monthly,
)
from pharmasupply.pharmademand.donnees_moteur import DataAvailabilityError


def test_sentinelles_moyenne_ponderee_complet_et_manques():
    weeks = pd.date_range('2026-01-26', '2026-03-02', freq='7D')
    s = pd.DataFrame({'periode_debut': weeks, 'valeur': [10, 20, 30, 40, 50, 60],
                      'available_at': '2026-03-10T00:00:00Z'})
    result = sentinel_monthly(s, SENTINELLES['3']).set_index('periode')
    # Février : 1 jour à 10, quatre semaines partiellement couvertes.
    assert result.loc[pd.Timestamp('2026-02-01'), 'valeur'] == (10 + 7*20 + 7*30 + 7*40 + 6*50) / 28
    s.loc[2, 'valeur'] = np.nan
    assert sentinel_monthly(s, SENTINELLES['3']).empty


def fake_engine():
    old = pd.DataFrame({'cal__jours_mois': [31.]}, index=pd.to_datetime(['2026-01-01']))
    series = pd.DataFrame({'atc3': ['R06A'], 'periode': pd.to_datetime(['2026-01-01']),
                           'nombre_boites': [123.], SENTINELLES['3']: [1.], 'cal__jours_mois': [31.]})
    return SimpleNamespace(config=SimpleNamespace(values={'atc3': ['R06A']}), data=SimpleNamespace(
        calendar=old, series=series.set_index(['atc3', 'periode']),
        covariates=['cal__jours_mois', SENTINELLES['3']], calendars=['cal__jours_mois']))


def test_injection_date_disponibilite_mois_complet_et_cible_inchangee():
    engine = fake_engine()
    monthly = pd.DataFrame({'periode': pd.to_datetime(['2026-01-01','2026-02-01','2026-03-01']),
        'variable': SENTINELLES['3'], 'valeur': [8.,9.,10.],
        'available_at': ['2026-02-10T00:00:00Z','2026-03-10T00:00:00Z','2026-02-10T00:00:00Z']})
    used = apply_updates(engine, monthly, engine.data.calendar, '2026-02-20T00:00:00Z')
    assert len(used) == 1
    assert engine.data.series.loc[('R06A',pd.Timestamp('2026-01-01')), 'nombre_boites'] == 123
    assert engine.data.series.loc[('R06A',pd.Timestamp('2026-01-01')), SENTINELLES['3']] == 8


def test_calendrier_incompatible_refuse_avant_injection():
    engine = fake_engine()
    cal = engine.data.calendar * 0
    with pytest.raises(DataAvailabilityError, match='recouvrement'):
        apply_updates(engine, pd.DataFrame(), cal, '2026-03-01T00:00:00Z')


def test_variable_etrangere_pas_de_substitution_pollen():
    engine = fake_engine()
    monthly = pd.DataFrame({'periode': pd.to_datetime(['2026-01-01']), 'variable': ['indice_atmo'],
                           'valeur': [4.], 'available_at': ['2026-02-01T00:00:00Z']})
    with pytest.raises(DataAvailabilityError, match='extérieur'):
        apply_updates(engine, monthly, engine.data.calendar, '2026-03-01T00:00:00Z')


def test_sortie_inference_existante_non_ecrasee(tmp_path):
    from pharmasupply.pharmademand.covariables_actualisees import execute
    folder = tmp_path / 'inference'; folder.mkdir()
    (folder/'manifest.json').write_text('preuve')
    with pytest.raises(FileExistsError, match='déjà'):
        execute(tmp_path, tmp_path)
    assert (folder/'manifest.json').read_text() == 'preuve'


def test_calendrier_incomplet_pas_de_zero_invente():
    with pytest.raises(DataAvailabilityError, match='incomplet'):
        calendar_monthly([], [], pd.Timestamp('2027-01-01'), pd.Timestamp('2027-01-01'))


def test_metadonnees_incompatibles_non_injectees(tmp_path, monkeypatch):
    sources = PublicSources(tmp_path)
    monkeypatch.setattr(sources, 'json', lambda *a, **k: ({'resources': []}, {'retrieved_at': '2026-12-07T00:00:00Z'}, None))
    sources.catalogues()
    assert sources.status['meteo']['statut'] == 'controle_quotidien_requis'
    assert sources.status['geodair']['statut'] == 'controle_compatibilite_requis'
    assert sources.status['rnsa']['statut'] == sources.status['atmo']['statut'] == 'hors_schema_v1'
    assert all(s['valeurs_injectees'] == 0 for s in sources.status.values())
