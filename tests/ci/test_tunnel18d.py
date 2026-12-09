"""Contrats du tunnel sans réseau, sans vraie clé et sans démarrer de processus."""
import importlib.util
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('tunnel18d', ROOT/'scripts/tunnel_cloudflare18d.py')
tunnel = importlib.util.module_from_spec(spec); spec.loader.exec_module(tunnel)


def test_only_quick_tunnel_hostname_is_selected(tmp_path):
    log = tmp_path/'log.txt'
    log.write_text('https://evil.example\nhttps://test-first.trycloudflare.com\nhttps://test-last.trycloudflare.com\n')
    assert tunnel.find_url(log) == 'https://test-last.trycloudflare.com'
    log.write_text('https://test.trycloudflare.com.evil.example')
    assert tunnel.find_url(log) is None
    assert tunnel.find_url(tmp_path/'absent') is None


def test_secrets_stay_in_private_file_and_are_not_printed(tmp_path, capsys):
    key = tmp_path/'api.key'; key.write_text('X'*40)
    path = tunnel.secrets_file(tmp_path, 'https://test.trycloudflare.com', key)
    values = tomllib.loads(path.read_text())
    assert values['PHARMASUPPLY_API_KEY'] == 'X'*40
    assert values['PHARMASUPPLY_API_URL'] == 'https://test.trycloudflare.com'
    assert capsys.readouterr().out == ''


def test_disconnect_is_reported_without_exception_or_tls_bypass(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError('unavailable')
    monkeypatch.setattr(tunnel, 'urlopen', unavailable)
    assert tunnel.health('https://test.trycloudflare.com') is False
