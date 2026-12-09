"""Mise en forme des résultats de l'application."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("front.presentation")
