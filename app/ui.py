"""Vues Streamlit de PharmaSupply AI."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("front.ui")
