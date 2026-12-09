"""Compatibilite historique ; implementation dans pharmasupply.smart_reorder.stocks."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pharmasupply.smart_reorder.stocks")
