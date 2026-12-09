"""Compatibilite historique ; implementation dans front.charts."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("front.charts")
