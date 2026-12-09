"""Contrats purs d'actualisation ; petits exemples techniques, aucune prévision simulée."""
import json

import pandas as pd
import pytest

from pharmasupply.pharmademand.automatisation18b import normalize_monthly, semantic_hash, resolve_snapshot
from pharmasupply.ingestion.public_archive import digest
from pharmasupply.ingestion.geodair_actualise import accepted_tolerance


def monthly():
    return pd.DataFrame({'periode': pd.to_datetime(['2020-01-01', '2020-02-01']),
                         'variable': ['test', 'test'], 'valeur': [1., 2.],
                         'available_at': ['2020-03-01T00:00:00Z']*2})


def test_duplicate_rows_collapse_and_contradictions_fail():
    frame = monthly()
    assert len(normalize_monthly(pd.concat([frame, frame.iloc[:1]]))) == 2
    other = frame.iloc[:1].assign(valeur=3.)
    with pytest.raises(ValueError, match='contradictoires'):
        normalize_monthly(pd.concat([frame, other]))


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_observations_are_rejected(invalid):
    frame = monthly(); frame.loc[0, 'valeur'] = invalid
    with pytest.raises(ValueError, match='non finies'):
        normalize_monthly(frame)


def test_collection_metadata_does_not_invalidate_forecast():
    frame = monthly(); calendar = pd.DataFrame()
    other = frame.iloc[::-1].assign(available_at='2020-04-01T00:00:00Z')
    assert semantic_hash(frame, calendar) == semantic_hash(other, calendar)
    assert semantic_hash(frame, calendar) != semantic_hash(frame.assign(valeur=[1., 3.]), calendar)


def test_snapshot_integrity_and_traversal(tmp_path):
    snapshot = tmp_path/'snapshot.json'; snapshot.write_text('{}')
    pointer = tmp_path/'current.json'
    pointer.write_text(json.dumps({'snapshot': snapshot.name, 'manifest_sha256': digest(snapshot)}))
    assert resolve_snapshot(pointer) == snapshot
    snapshot.write_text('{"tampered": true}')
    with pytest.raises(ValueError, match='invalide'):
        resolve_snapshot(pointer)
    pointer.write_text(json.dumps({'snapshot': '../outside.json', 'manifest_sha256': 'invalid'}))
    with pytest.raises(ValueError, match='invalide'):
        resolve_snapshot(pointer)


@pytest.mark.parametrize('maximum,missing,expected', [(.5, 0, True), (.5001, 0, False), (.1, 1, False)])
def test_e2_tolerance_is_not_silent_substitution(maximum, missing, expected):
    diagnostic = {'station_jours_communs': 10, 'absents_E2': missing,
                  'supplementaires_E2': 0, 'ecart_journalier_max': maximum}
    assert accepted_tolerance(diagnostic, .5) == expected
