"""Exclusions de publication et contrat du checkpoint V1, sans charger ses poids."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('publication18c', ROOT/'scripts/verifier_publication18c.py')
guard = importlib.util.module_from_spec(spec); spec.loader.exec_module(guard)


@pytest.mark.parametrize('path', ['data/stocks.csv', 'models/adapter.json', 'archive.zip',
                                '.streamlit/secrets.toml', 'nested/token.key', '.env.prod'])
def test_private_paths_are_refused(path):
    assert guard.private_path(path)


@pytest.mark.parametrize('path', ['uv.lock', '.env.example', 'src/pharmasupply/application/api.py'])
def test_technical_code_is_publishable(path):
    assert not guard.private_path(path)


def test_v1_keeps_its_ten_covariates_and_hashes():
    config = json.loads((ROOT/'config/pharmademand/chronos2_small_lora_v1.json').read_text(encoding='utf-8'))
    assert config['adapter_version'] == 'LoRA-V1'
    assert len(config['covariates']) == 10
    assert not any('rnsa' in variable for variable in config['covariates'])
    assert all(len(value) == 64 for value in config['adapter_hashes'].values())
