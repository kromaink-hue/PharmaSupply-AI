"""Interface de PharmaSupply AI ; modèles et services d'inférence inchangés."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import streamlit as st

from front import ui
from front.theme import appliquer
from front.client import ApiError

st.set_page_config(
    page_title="PharmaSupply AI", page_icon="🌿", layout="wide", initial_sidebar_state="auto"
)
appliquer()
with st.sidebar:
    st.markdown(
        '<div class="ps-brand"><span class="ps-mark">PS</span>PharmaSupply AI</div>',
        unsafe_allow_html=True,
    )
    st.caption("Votre espace d'anticipation et de veille")
    st.write("")
    if st.session_state.get("navigation") == "PharmaDecision":
        st.session_state.navigation = "Smart Reorder"
    section = st.radio(
        "Navigation",
        ["Vue d'ensemble", "PharmaDemand", "PharmaSentinel", "Smart Reorder"],
        key="navigation",
        label_visibility="collapsed",
    )
    st.divider()
    try:
        ui.veille_sidebar()
    except ApiError:
        st.caption("La veille est momentanément indisponible. Réessayez dans quelques instants.")
    st.divider()
    st.caption(
        "Des données nationales, des sources officielles. À croiser avec la situation de votre officine."
    )
try:
    from front.decision import decision

    {
        "Vue d'ensemble": ui.accueil,
        "PharmaDemand": ui.demand,
        "PharmaSentinel": ui.sentinel,
        "Smart Reorder": decision,
    }[section]()
except (ApiError, FileNotFoundError, ValueError, KeyError, IndexError):
    st.error("Cette vue est momentanément indisponible. Réessayez dans quelques instants.")
    st.caption("Vous pouvez consulter l'autre module pendant ce temps.")
