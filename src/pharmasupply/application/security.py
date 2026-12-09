"""Compatibilite historique ; implementation dans pharmasupply.api.security."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pharmasupply.api.security")
