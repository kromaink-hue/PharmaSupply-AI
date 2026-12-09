"""Compatibilite historique ; implementation dans front.presentation."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("front.presentation")
