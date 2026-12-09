"""Limite explicite E2, panel obligatoire et conservation du contrôle exact V1."""
import copy
import json
import os
from pathlib import Path
import numpy as np
import pytest
from pharmasupply.ingestion.geodair_actualise import accepted_tolerance


@pytest.mark.parametrize('change,expected',[
    ({'ecart_journalier_max':.5},True),
    ({'ecart_journalier_max':.5001},False),
    ({'ecart_journalier_max':np.nan},False),
    ({'absents_E2':1},False)])
def test_tolerance_has_a_hard_boundary_and_requires_the_same_panel(change,expected):
    folder=Path(os.environ['PHARMASUPPLY_18B_RUN'])
    measured=json.loads((folder/'automation/diagnostic_geodair.json').read_text(encoding='utf-8'))
    measured.update(change)
    assert accepted_tolerance(measured,.5)==expected
