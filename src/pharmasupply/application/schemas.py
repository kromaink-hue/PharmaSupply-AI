"""Schémas des requêtes et réponses de l'API."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pharmasupply.api.schemas")
