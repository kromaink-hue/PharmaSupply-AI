"""Styles de présentation et cartes adaptatives de l'application."""

from html import escape

import streamlit as st

CSS = """<style>
:root { --ink:#183b35; --muted:#546c65; --green:#126c58; --mint:#edf6f0; --line:#dce7e1; }
.stApp { background:#f5f7f4; color:var(--ink); font-family:Inter,'Segoe UI',sans-serif; }
.block-container { max-width:1320px; padding:2.6rem 2.5rem 3rem; }
h1,h2,h3 { color:var(--ink)!important; letter-spacing:-.035em; font-weight:650!important; }
h1 { font-size:2.25rem!important; margin-bottom:.2rem!important; }
h2 { font-size:1.45rem!important; }
h3 { font-size:1.12rem!important; }
p,li { line-height:1.65; }
[data-testid="stCaptionContainer"] { color:var(--muted); font-size:.85rem; }
[data-testid="stSidebar"] { background:#edf2ed; border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding:2rem 1.3rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.45rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { background:#ffffff80; border-radius:12px; padding:.7rem .8rem; border:1px solid #dce7e1; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#d7eae0; border-color:#accdba; }
[data-testid="stMetric"] { padding:1.25rem; border:1px solid var(--line); border-radius:18px; background:white; }
[data-testid="stMetricValue"] { color:var(--ink); font-weight:650; font-size:1.8rem; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-color:var(--line)!important; border-radius:18px!important; background:#fff; }
[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button, [data-testid="stLinkButton"] a { border-radius:11px; min-height:42px; font-weight:600; }
[data-testid="stButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] { background:var(--green); border-color:var(--green); color:white; }
[data-testid="stButton"] button:hover { border-color:var(--green); color:var(--green); }
[data-testid="stButton"] button[kind="primary"]:hover { background:#0b5544; color:white; }
[data-testid="stTabs"] [role="tablist"] { gap:1.5rem; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] [role="tab"] { padding-bottom:.8rem; font-size:1rem; }
[data-testid="stTabs"] [aria-selected="true"] { color:var(--green)!important; }
[data-testid="stPlotlyChart"] { background:white; border-radius:16px; }
.ps-brand { display:flex; gap:.65rem; align-items:center; font-size:1.1rem; font-weight:750; color:var(--ink); letter-spacing:-.025em; }
.ps-mark { width:38px; height:38px; border-radius:12px; display:grid; place-items:center; color:white; background:#126c58; font-size:.9rem; letter-spacing:-.05em; }
.ps-eyebrow { color:#48675b; font-size:.71rem; font-weight:750; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.4rem; }
.ps-lead { color:var(--muted); font-size:1.02rem; margin:0 0 1.4rem; max-width:780px; }
.ps-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:1rem; margin:.7rem 0 1.3rem; }
.ps-card { border:1px solid var(--line); border-radius:18px; background:#fff; padding:1.3rem; box-shadow:0 4px 14px #183b3505; min-width:0; }
.ps-card:first-child { background:#f0f8f3; border-color:#bfd9cb; }
.ps-horizon { font-size:.76rem; font-weight:700; color:#48675b; text-transform:uppercase; letter-spacing:.08em; }
.ps-month { font-size:1.1rem; font-weight:600; color:var(--ink); margin:.45rem 0 .7rem; text-transform:capitalize; }
.ps-value { font-size:clamp(1.6rem,2.6vw,2.25rem); line-height:1.2; font-weight:700; color:var(--ink); font-variant-numeric:tabular-nums; letter-spacing:-.04em; }
.ps-unit { font-size:.8rem; color:var(--muted); margin-top:.25rem; }
.ps-trend { display:inline-block; margin-top:1rem; padding:.25rem .6rem; border-radius:7px; font-size:.8rem; font-weight:650; background:#f0f3f1; color:#3e6054; }
.ps-trend.hausse { color:#79521b; background:#fff1d9; }
.ps-trend.baisse { color:#255f64; background:#e7f2f3; }
.ps-tag { display:inline-block; border:1px solid #d6e6dd; border-radius:20px; color:#3a6251; font-weight:600; font-size:.72rem; padding:.2rem .65rem; margin:0 .3rem .4rem 0; background:#f4faf6; }
.ps-source { font-size:.74rem; color:#48675b; font-weight:700; letter-spacing:.05em; text-transform:uppercase; }
.ps-reading { background:#f1f6f2; border-left:3px solid #8fbaa0; padding:.9rem 1rem; border-radius:0 10px 10px 0; color:#35544a; }
.ps-footnote { color:var(--muted); font-size:.78rem; margin-top:.8rem; }
@media (max-width:760px) {
 .block-container { padding:1.8rem 1rem 2.5rem; }
 h1 { font-size:1.8rem!important; }
 .ps-grid { grid-template-columns:1fr; gap:.65rem; }
 .ps-card { padding:1rem 1.2rem; }
 .ps-value { font-size:1.9rem; }
 .ps-trend { margin-top:.65rem; }
 [data-testid="stMetricValue"] { font-size:1.5rem; }
}
</style>"""


def appliquer():
    st.markdown(CSS, unsafe_allow_html=True)


def entete(titre, sous_titre, etiquette):
    st.markdown('<div class="ps-eyebrow">' + escape(etiquette) + "</div>", unsafe_allow_html=True)
    st.title(titre)
    st.markdown('<p class="ps-lead">' + escape(sous_titre) + "</p>", unsafe_allow_html=True)


def etiquettes(*items):
    st.markdown(
        "".join('<span class="ps-tag">' + escape(item) + "</span>" for item in items),
        unsafe_allow_html=True,
    )


def cartes_prevision(cartes):
    parts = []
    for card in cartes:
        parts.append(
            '<div class="ps-card"><div class="ps-horizon">À '
            + escape(str(card["horizon"]))
            + ' mois</div><div class="ps-month">'
            + escape(card["mois"])
            + '</div><div class="ps-value">'
            + escape(card["volume"])
            + '</div><div class="ps-unit">boîtes, consommation nationale</div>'
            + '<span class="ps-trend '
            + escape(card["sens"])
            + '">'
            + escape(card["tendance"])
            + "</span></div>"
        )
    st.markdown('<div class="ps-grid">' + "".join(parts) + "</div>", unsafe_allow_html=True)
