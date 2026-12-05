"""Réponses réseau simulées : aucune clé ni connexion nécessaire."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/telecharger_geodair_brut.py"
spec = importlib.util.spec_from_file_location("geodair_script", SCRIPT)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def response(body=b"colonne;valeur\nstation;12\n", status=200, ctype="text/csv"):
    result = requests.Response()
    result.status_code = status
    result._content = body
    result._content_consumed = True
    result.url = "https://www.geodair.fr/api-ext/download?id=export-test"
    result.headers["Content-Type"] = ctype
    return result


def test_default_launch(tmp_path):
    with patch.object(g, "download_public") as download:
        assert g.main([]) == 0
        assert download.call_args.args[1:] == (g.PROJECT_ROOT / "data/raw/geodair", 1, None)


@pytest.mark.parametrize("args", [["--limite", "0"], ["--annee", "0"], ["--id-export", "a"]])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as error:
        g.main(args)
    assert error.value.code == 2


def test_stream_one_iterator_preserves_bytes(tmp_path):
    data = b"colonne;valeur\n" + b"station;12345\n" * 10000
    r = response(data)
    # Simule des paquets réseau très courts et un itérateur non réinitialisable.
    iterator = iter(data[i : i + 17] for i in range(0, len(data), 17))
    r.iter_content = Mock(return_value=iterator)
    target = tmp_path / "file.csv"
    g.save_response_raw(r, target, r.url, {})
    assert target.read_bytes() == data
    assert r.iter_content.call_count == 1
    metadata = json.loads((tmp_path / "file.csv.provenance.json").read_text(encoding="utf-8"))
    assert metadata["sha256"] == g.sha256_file(target)
    assert not list(tmp_path.glob("*.part"))
    g.save_response_raw(response(b"new;content\n"), target, r.url, {})
    assert target.read_bytes() == data


@pytest.mark.parametrize(
    "body,ctype",
    [
        (b"<html>error</html>", "text/csv"),
        (b'{"error":"x,y"}', "application/json"),
        (b"export-id", "text/plain"),
        (b"", "text/csv"),
    ],
)
def test_invalid_payload_not_saved(tmp_path, body, ctype):
    with pytest.raises(RuntimeError):
        g.save_response_raw(
            response(body, ctype=ctype), tmp_path / "bad.csv", "https://example.test", {}
        )
    assert not list(tmp_path.iterdir())


def test_interruption_and_length_mismatch(tmp_path):
    r = response()

    def broken():
        yield b"a;b\n" * 2000
        raise requests.ConnectionError("interrupted")

    r.iter_content = Mock(return_value=broken())
    with pytest.raises(requests.ConnectionError):
        g.save_response_raw(r, tmp_path / "broken.csv", r.url, {})
    r = response()
    r.headers["Content-Length"] = "9999"
    with pytest.raises(RuntimeError, match="incomplet"):
        g.save_response_raw(r, tmp_path / "short.csv", r.url, {})
    assert not list(tmp_path.iterdir())


def test_public_index_recurses_latest_year():
    session = Mock()
    session.get.side_effect = [
        response(
            f'<a href="{g.PUBLIC_INDEX}2025/">2025</a><a href="{g.PUBLIC_INDEX}2026/">2026</a>'.encode(),
            ctype="text/html",
        ),
        response(
            b'<a href="FR_E2_2026-01-01.csv">1</a><a href="FR_E2_2026-02-01.csv">2</a><a href="../">parent</a><a href="https://evil.test/a.csv">bad</a>',
            ctype="text/html",
        ),
    ]
    assert g.list_public_objects(session, 1) == [g.PUBLIC_INDEX + "2026/FR_E2_2026-02-01.csv"]
    assert session.get.call_count == 2


@pytest.mark.parametrize("body", [b"null", b"true", b'{"error":"denied"}', b"<html>error</html>"])
def test_invalid_export_identifiers(body):
    with pytest.raises(RuntimeError):
        g.export_id(response(body))


def test_export_id_formats():
    for body in [b'"abc-123"', b'{"id":"abc-123"}', b"abc-123"]:
        assert g.export_id(response(body)) == "abc-123"


def test_pending_export_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("GEODAIR_API_KEY", "test-only")
    session = Mock()
    session.get.side_effect = [response(b"", status=412), response()]
    with patch.object(g.time, "sleep"):
        g.download_historical(
            session,
            tmp_path,
            "03",
            "a1",
            g.parse_date("2025-01-01"),
            g.parse_date("2025-01-02"),
            ident="abc-123",
        )
    assert list((tmp_path / "historique").glob("*.csv"))
    assert all(call.args[0].endswith("/download") for call in session.get.call_args_list)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_http_errors(status):
    session = Mock()
    session.get.return_value = response(status=status)
    with pytest.raises((RuntimeError, requests.HTTPError)):
        g.get(session, "https://example.test")


def test_missing_key_and_existing_export(tmp_path, monkeypatch):
    monkeypatch.delenv("GEODAIR_API_KEY", raising=False)
    with (
        patch.object(g, "stored_api_key", return_value=""),
        pytest.raises(RuntimeError, match="Clé absente"),
    ):
        g.api_headers()
    target = tmp_path / "historique/geodair_03_a1_20250101_20250102.csv"
    target.parent.mkdir()
    target.write_bytes(b"a;b\n1;2\n")
    session = Mock()
    g.download_historical(
        session, tmp_path, "03", "a1", g.parse_date("2025-01-01"), g.parse_date("2025-01-02")
    )
    session.get.assert_not_called()


def test_local_key_fallback_and_environment_priority(monkeypatch):
    monkeypatch.delenv("GEODAIR_API_KEY", raising=False)
    with patch.object(g, "stored_api_key", return_value="local-test"):
        assert g.api_headers()["apikey"] == "local-test"
    monkeypatch.setenv("GEODAIR_API_KEY", "environment-test")
    with patch.object(g, "stored_api_key") as stored:
        assert g.api_headers()["apikey"] == "environment-test"
        stored.assert_not_called()


def test_server_timeout_explains_remote_failure(capsys):
    with patch.object(g, "download_public", side_effect=requests.Timeout):
        assert g.main([]) == 1
    assert "validité de la clé n'est pas confirmée" in capsys.readouterr().err
