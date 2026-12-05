import json
from unittest.mock import Mock

import pytest

from pharmasupply.infrastructure.snapshots import snapshot
from pharmasupply.ingestion.sentinelles import parse_dataset


@pytest.mark.parametrize("raw,expected", [("-", None), ("-1", None), ("12", 12.0)])
def test_real_csv_shape_and_missing_placeholders(tmp_path, raw, expected):
    path = tmp_path / "test.csv"
    meta = {"meta": {"indicator": 25}, "bundle": "version1"}
    path.write_text(
        "# " + json.dumps(meta) + "\nweek,indicator,inc100,geo_insee\n202053,25," + raw + ",FR\n",
        encoding="utf-8",
    )
    proof = {
        "url": "https://example.test/data",
        "retrieved_at": "2026-01-01T00:00:00Z",
        "sha256": "a" * 64,
    }
    indicator = {"id": "25", "case_definition": "Définition IRA de test"}
    dataset = {"geo": "PAY", "time_scale": "week", "datasource": "rs"}
    parsed = parse_dataset(path, proof, indicator, dataset, "version1")
    assert parsed.periode.item() == "2020-W53"
    if expected is None:
        assert parsed.valeur.isna().all()
        assert parsed.qualite.item() == "missing"
    else:
        assert parsed.valeur.item() == expected


def test_cache_preserves_first_seen_and_detects_tampering(tmp_path):
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.content = b'{"real_shape":"fixture_only"}'
    response.url = "https://example.test/source"
    response.headers = {"Content-Type": "application/json"}
    session = Mock()
    session.get.return_value = response
    path = tmp_path / "snapshot.json"
    first = snapshot(session, response.url, path)
    second = snapshot(session, response.url, path)
    assert first == second and session.get.call_count == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="modifiée"):
        snapshot(session, response.url, path)
