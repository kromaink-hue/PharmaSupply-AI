"""Les exports restent du Python technique ; les notebooks et résultats restent locaux."""
import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT/'notebook_code/manifest.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('entry', MANIFEST, ids=lambda entry: entry['etape'])
def test_export_is_present_and_valid_python(entry):
    path = ROOT/'notebook_code'/entry['etape']/'code.py'
    ast.parse(path.read_text(encoding='utf-8'))
    assert len(entry['source_sha256']) == 64
    assert len(entry['code_sha256']) == 64
    assert entry['cellules_code'] > 0


def test_only_retained_stages_are_exported():
    names = {entry['etape'] for entry in MANIFEST}
    folders = {path.name for path in (ROOT/'notebook_code').iterdir() if path.is_dir()}
    assert names == folders
    assert len(names) == 30
    assert '22_finetuning_qlora_gemma4' not in names
    assert '27_experimentation_chronos2_lora_v2_pollens' not in names
    assert {'13_experimentation_architectures_gru', '14_experimentation_architectures_mlp',
            '28_comparaison_chronos_v1_v2_pollens', '29_robustesse_chronos_v2_pollens'} <= names
