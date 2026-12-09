"""Tableau de bord : présentation des conclusions et données servies par FastAPI."""

import pandas as pd
import streamlit as st

from front.charts import forecast_figure
from front.presentation import mois, nombre
from front.theme import cartes_prevision, entete
from front.ui import message_indisponible
from pharmasupply.referentiels.atc3 import libelle

NIVEAUX = ["élevée", "modérée", "faible", "indéterminée"]
STATUTS = {
    "rupture_confirmee": "rupture",
    "tension": "tension",
    "risque_rupture": "risque documenté",
    "arret_commercialisation": "arrêt de commercialisation",
}


def filtrer(rows, niveaux, alertes, hausse, horizon):
    return [
        r
        for r in rows
        if r["vigilance"] in niveaux
        and (not alertes or r["alertes_verifiees"] > 0)
        and (
            not hausse
            or any(
                e["horizon"] == horizon
                and e["variation_pct"] is not None
                and e["variation_pct"] > 0
                for e in r["evolutions"]
            )
        )
    ]


def pourcentage(value):
    return "Non disponible" if value is None else f"{value:+.1f} %".replace(".", ",")


def table_affichage(rows, echeances):
    table = []
    symbols = {"élevée": "🔴", "modérée": "🟠", "faible": "🟢", "indéterminée": "⚪"}
    for r in rows:
        row = {"Classe thérapeutique": libelle(r["atc3"])}
        for target in echeances:
            value = next(
                (e["variation_pct"] for e in r["evolutions"] if e["horizon"] == target["horizon"]),
                None,
            )
            row[f"À {target['horizon']} mois · {mois(target['mois_cible'])}"] = pourcentage(value)
        row["Alertes vérifiées"] = (
            " · ".join(f"{v} {STATUTS[k]}" for k, v in sorted(r["statuts"].items()) if v)
            or "Aucune identifiée"
        )
        row["Vigilance"] = symbols[r["vigilance"]] + " " + r["vigilance"].capitalize()
        table.append(row)
    return pd.DataFrame(table)


@st.fragment(run_every=5)
@message_indisponible
def tableau():
    from front import ui

    if st.session_state.pop("navigation_requise", False):
        st.rerun(scope="app")
    api = ui.runtime()
    dashboard = api.decision()
    key = (dashboard["date_reference"], dashboard["empreinte_previsions"])
    if st.session_state.get("decision_preparee") != key:
        api.preparer_decision()
        st.session_state.decision_preparee = key
    indicators = dashboard["indicateurs"]
    columns = st.columns(4)
    for col, (title, value) in zip(
        columns,
        [
            ("Classes surveillées", indicators["classes"]),
            ("Vigilance élevée", indicators["elevee"]),
            ("Vigilance modérée", indicators["moderee"]),
            ("Tension ou rupture documentée", indicators["avec_tension_rupture"]),
        ],
    ):
        col.metric(title, value)
    quality = dashboard["qualite"]
    st.caption(
        "Référence : "
        + ui.jour(dashboard["date_reference"])
        + " · Europe/Paris. Dernière vérification BDPM : "
        + ui.jour(quality.get("consulte_le"))
        + " · Fichier officiel du "
        + ui.jour(quality.get("date_bdpm"))
        + "."
    )
    if indicators["previsions_disponibles"] < 16:
        st.info(
            f"{indicators['previsions_disponibles']}/16 classes disposent des prévisions actuelles. Les calculs manquants sont en cours ; les valeurs absentes restent indiquées."
        )
        if st.button("Réessayer les prévisions manquantes", key="decision_reessayer"):
            api.preparer_decision()
            st.rerun(scope="fragment")
    c1, c2 = st.columns(2)
    niveaux = c1.multiselect("Vigilance", NIVEAUX, default=NIVEAUX, key="decision_niveaux")
    horizon = c2.selectbox(
        "Horizon pour le filtre de hausse",
        [1, 3, 6],
        format_func=lambda h: f"À {h} mois",
        key="decision_horizon",
    )
    c1, c2 = st.columns(2)
    alerts = c1.checkbox("Avec alertes documentées", key="decision_alertes")
    rising = c2.checkbox("Consommation prévue en hausse", key="decision_hausse")
    filtered = filtrer(dashboard["lignes"], niveaux, alerts, rising, horizon)
    st.subheader("Priorités de vigilance")
    if filtered:
        event = st.dataframe(
            table_affichage(filtered, dashboard["echeances"]),
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key=f"decision_table_{','.join(niveaux)}_{alerts}_{rising}_{horizon}",
        )
        if event.selection.rows:
            selected = filtered[event.selection.rows[0]]["atc3"]
            if st.session_state.get("decision_ligne") != selected:
                st.session_state.classe_active = selected
                st.session_state.classe_decision = selected
                st.session_state.decision_ligne = selected
    else:
        st.info("Aucune classe ne correspond aux filtres sélectionnés.")
    unknown = [libelle(r["atc3"]) for r in dashboard["lignes"] if r["vigilance"] == "indéterminée"]
    with st.expander(f"Données à vérifier · {len(unknown)} classe(s) en vigilance indéterminée"):
        st.write(
            "Indéterminée ne signifie pas faible. Les informations manquantes ne permettent pas une conclusion rassurante."
        )
        for label in unknown:
            st.write(label)
    options = [r["atc3"] for r in filtered]
    if not options:
        return
    active = st.session_state.get("classe_active", options[0])
    if active not in options:
        active = options[0]
    if st.session_state.get("classe_decision") not in options:
        st.session_state.classe_decision = active
    selected = st.selectbox(
        "Consulter une classe",
        options,
        format_func=libelle,
        key="classe_decision",
        on_change=ui.choisir_classe,
        args=("classe_decision",),
    )
    detail = api.detail_decision(selected)
    st.subheader(libelle(selected))
    {"élevée": st.error, "modérée": st.warning, "faible": st.success, "indéterminée": st.info}[
        detail["vigilance"]
    ]("Vigilance " + detail["vigilance"])
    if detail["previsions"]:
        evolutions = {r["horizon"]: r for r in detail["evolutions"]}
        cartes_prevision(
            [
                {
                    "horizon": r["horizon"],
                    "mois": mois(r["mois_cible"]),
                    "volume": nombre(r["prevision_boites"]),
                    "tendance": pourcentage(evolutions[r["horizon"]]["variation_pct"])
                    + " sur un an",
                    "sens": "inconnu",
                }
                for r in detail["previsions"]
            ]
        )
        st.caption(
            "Dernières consommations connues : "
            + mois(detail["previsions"][0]["derniere_consommation_connue"])
            + "."
        )
        if detail["historique"]:
            with st.expander("Consommations et prévisions"):
                st.plotly_chart(
                    forecast_figure(
                        pd.DataFrame(detail["previsions"]),
                        pd.DataFrame(detail["historique"]),
                        selected,
                    ),
                    width="stretch",
                )
    else:
        st.info("Les prévisions actuelles de cette classe ne sont pas encore disponibles.")
    with st.container(border=True):
        st.subheader("Conclusion")
        st.write(detail["conclusion"])
        st.caption(detail["regle_vigilance"])
        st.markdown("**Actions recommandées**")
        for action in detail["recommandations"]:
            st.markdown("- " + action)
    ui.cartes_alertes(selected, detail["couverture"], detail=True)
    answer = detail.get("synthese_documentaire")
    with st.expander("Synthèse documentaire et citations"):
        if answer and not answer["abstention_finale"]:
            st.markdown(answer["reponse"])
            for proof in answer["preuves_acceptees"]:
                st.link_button(
                    proof["titre"], proof["url"], key="decision_source_" + proof["source"]
                )
        elif answer:
            st.info(
                "Le moteur documentaire s'est abstenu faute de preuve suffisante. Les statuts officiels restent consultables."
            )
        else:
            st.info(
                "La synthèse Gemma est indisponible ou n'a pas encore été demandée. Le tableau conserve les prévisions et alertes officielles ; aucune génération supplémentaire n'est lancée ici."
            )
    c1, c2 = st.columns(2)
    c1.button(
        "Voir les prévisions dans PharmaDemand",
        key="decision_demand",
        on_click=ui.ouvrir_page,
        args=("PharmaDemand", selected),
    )
    c2.button(
        "Consulter les alertes dans PharmaSentinel",
        key="decision_sentinel",
        on_click=ui.ouvrir_page,
        args=("PharmaSentinel", selected),
    )
    st.caption(detail["limites"])


def decision():
    st.session_state.pop("navigation_requise", False)
    entete(
        "Smart Reorder — Tableau de bord décisionnel",
        "Anticipez les évolutions de consommation et identifiez les classes thérapeutiques nécessitant une vigilance particulière à partir des prévisions et des informations sanitaires officielles.",
        "Prioriser les vérifications",
    )
    from pharmasupply.smart_reorder.stocks import autorise, oublier_session

    local = autorise()
    options = ["Analyse nationale", "Mon officine"] if local else ["Analyse nationale"]
    if not local:
        oublier_session(st.session_state)
    if st.session_state.get("mode_smart_reorder") not in options:
        st.session_state.mode_smart_reorder = "Analyse nationale"
    mode = st.radio("Mode d'analyse", options, horizontal=True, key="mode_smart_reorder")
    if mode == "Mon officine":
        from front.officine import officine

        officine()
    else:
        if not local:
            st.caption(
                "L'import Mon officine est désactivé sur cette installation ; il est réservé au mode local isolé."
            )
        tableau()
