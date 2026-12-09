"""Import, contrôle et analyse des stocks d'officine."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pharmasupply.smart_reorder.stocks")
