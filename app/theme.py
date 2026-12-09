"""Compatibilite historique ; implementation dans front.theme."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("front.theme")
