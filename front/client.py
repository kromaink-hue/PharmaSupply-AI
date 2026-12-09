"""Client HTTP partage avec les workers, sans dependance Streamlit."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pharmasupply.application.client")
