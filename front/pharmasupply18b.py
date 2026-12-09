"""Vue PharmaSupply AI du moteur V1 : client HTTP et graphiques existants, sans modèle dans Streamlit."""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from front.charts import forecast_figure
from front.client import ApiClient, ApiError
from pharmasupply.referentiels.atc3 import libelle

st.set_page_config(page_title="PharmaSupply AI — V1", layout="wide")
st.title("PharmaSupply AI — prévision V1")
st.caption("Chronos-2 Small + LoRA V1 · données officielles qualifiées · aucun entraînement")
client = ApiClient(Path(os.environ.get("PHARMASUPPLY_ROOT", "/workspace")))


@st.fragment(run_every=30)
def alimentation_panel():
    try:
        alimentation = client.request("GET", "/v1/alimentation")
    except ApiError as error:
        st.warning(str(error))
        return
    if alimentation.get("automatic"):
        st.subheader("Alimentation automatique")
        st.caption(alimentation.get("schedule", ""))
        st.write(
            "Dernier snapshot qualifié publié : "
            + str(alimentation.get("last_successful_snapshot", "indisponible"))
        )
        st.caption("Dernier contrôle : " + str(alimentation.get("checked_at", "indisponible")))
        statuses = alimentation.get("sources", {})
        table = pd.DataFrame([{"Source": name, **value} for name, value in statuses.items()])
        table = table.drop(columns=["sha256", "message"], errors="ignore").rename(
            columns={
                "status": "État",
                "last_data": "Dernières données",
                "checked_at": "Dernier contrôle",
                "retained_previous": "Dernier lot conservé",
                "last_qualified_data": "Medic’AM qualifié jusqu’à",
                "last_collection_check": "Dernière collecte",
            }
        )
        st.dataframe(table, hide_index=True)
        for message in alimentation.get("alerts", []):
            st.warning(message)
        forecast_state = alimentation.get("forecasts", {})
        st.write("État des prévisions : " + forecast_state.get("status", "non calculées"))
        if forecast_state.get("error"):
            st.error(forecast_state["error"])
        if forecast_state.get("job_id") and forecast_state.get("matches_current_inputs"):
            st.session_state["pharmasupply_job"] = forecast_state["job_id"]
        elif forecast_state.get("job_id"):
            st.warning(
                "Les données qualifiées ont changé ; les anciennes prévisions ne sont pas présentées comme à jour."
            )
            st.session_state.pop("pharmasupply_job", None)
        if not forecast_state.get("matches_current_inputs") and alimentation.get(
            "last_successful_snapshot"
        ):
            try:
                st.session_state["pharmasupply_job"] = client.previsions_actuelles(["R06A"])
            except ApiError as error:
                st.warning(str(error))


try:
    state = client.actualite()
    alimentation_panel()
    options = [row["atc3"] for row in state["classes"]]
    chosen = st.multiselect("Classes ATC3", options, default=["R06A"], format_func=libelle)
    st.caption(
        "Date de référence : "
        + state["date_reference"]
        + " — Europe/Paris. Horizons : 1, 3 et 6 mois."
    )
    if st.button("Calculer les prévisions", disabled=not chosen, type="primary"):
        st.session_state["pharmasupply_job"] = client.previsions_actuelles(chosen)

    @st.fragment(run_every=3)
    def result():
        job_id = st.session_state.get("pharmasupply_job")
        if not job_id:
            st.info("Choisir R06A ou plusieurs classes, puis lancer le calcul.")
            return
        job = client.read(job_id)
        if job["statut"] in ["en_attente", "en_cours"]:
            st.info("Inférence V1 en cours ; les résultats apparaîtront automatiquement.")
            return
        if job["statut"] != "termine":
            st.error("Prévision indisponible : " + job.get("erreur", "Résultat non validé"))
            return
        data = client.result(job_id)
        forecasts, history = pd.DataFrame(data["previsions"]), pd.DataFrame(data["historique"])
        forecasts = forecasts.loc[forecasts.atc3.isin(chosen)].copy()
        if forecasts.empty:
            st.info("Aucune prévision pour cette sélection.")
            return
        history["periode"] = pd.to_datetime(history.periode)
        active = st.selectbox(
            "Classe du graphique", list(forecasts.atc3.unique()), format_func=libelle
        )
        st.plotly_chart(forecast_figure(forecasts, history, active), width="stretch")
        st.dataframe(
            forecasts[["atc3", "mois_cible", "horizon", "prevision_boites", "p10", "p90"]],
            hide_index=True,
        )
        st.caption(
            "Les quantiles ne sont pas calibrés ; la zone ne garantit pas une couverture statistique."
        )
        st.caption(
            "Calcul établi le "
            + str(forecasts.date_reference.iloc[0])
            + ". Réutilisé tant que les entrées qualifiées et le mois de projection restent identiques."
        )
        st.subheader("Sources réellement utilisées et fraîcheur")
        st.dataframe(pd.DataFrame(data["provenance"].get("fraicheur", [])), hide_index=True)
        st.caption(
            "Les absences restent absentes : aucune observation future ou valeur de remplacement inventée."
        )

    result()
except ApiError as error:
    st.error(str(error))
