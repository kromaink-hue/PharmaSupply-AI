"""Compatibilite historique ; implementation dans pharmasupply.api.schemas."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pharmasupply.api.schemas")
