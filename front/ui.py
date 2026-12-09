"""Présentation des résultats existants ; calculs et modèles servis par l'API inchangée."""

import json
import os
import threading
from datetime import datetime
from functools import wraps
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from front.charts import forecast_figure
from front.presentation import mois, nombre, tendance
from front.theme import cartes_prevision, entete, etiquettes
from front.client import ApiClient, ApiError
from pharmasupply.referentiels.atc3 import NOMS, libelle

SOURCE_LABELS = {
    "ansm": "ANSM",
    "sante_publique_france": "Santé publique France",
    "sentinelles": "Réseau Sentinelles",
}
ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def runtime():
    if os.environ.get("PHARMASUPPLY_DEPLOYMENT") == "public":
        try:
            url = st.secrets.get("PHARMASUPPLY_API_URL", "")
            key = st.secrets.get("PHARMASUPPLY_API_KEY", "")
        except FileNotFoundError as error:
            raise ApiError("Le service documentaire est temporairement indisponible.") from error
        return ApiClient(ROOT, url=url, key=key, remote=True)
    return ApiClient(ROOT)


@st.cache_data(show_spinner=False, ttl=300)
def catalogue(classes=None, horizons=None):
    return runtime().catalogue(classes, horizons)


@st.cache_resource
def affichages_previsions():
    return {}, threading.Lock()


def prevision_automatique(classes, etat, actualiser=False):
    """Un cache par date et version des sources."""
    client = runtime()
    cache, lock = affichages_previsions()
    source = getattr(client, "url", str(id(client)))
    signature = (
        source,
        tuple(sorted(classes)),
        etat["date_reference"],
        etat.get("empreinte_previsions", etat["empreinte_sources"]),
    )
    with lock:
        if not actualiser and signature in cache:
            return cache[signature]
        job_id = client.previsions_actuelles(classes)
        cache[signature] = job_id
        return job_id


def ouvrir_page(page, code, alerte=None):
    st.session_state.navigation = page
    st.session_state.classe_active = code
    st.session_state.alerte_active = alerte
    st.session_state.navigation_requise = True
    choices = st.session_state.get("classes_selectionnees", [code])
    if code not in choices:
        choices.append(code)
    st.session_state.classes_selectionnees = choices


def choisir_classe(key):
    st.session_state.classe_active = st.session_state[key]


def conserver_classes():
    st.session_state.classes_selectionnees = list(st.session_state.classes_prevision)
    if (
        st.session_state.classes_selectionnees
        and st.session_state.get("classe_active") not in st.session_state.classes_selectionnees
    ):
        st.session_state.classe_active = st.session_state.classes_selectionnees[0]


def documentaire_automatique(code, etat):
    client = runtime()
    cache, lock = affichages_previsions()
    signature = ("sentinel-classe", code, etat["date_reference"], etat["empreinte_sources"])
    with lock:
        job_id = cache.get(signature)
        if job_id and client.read(job_id)["statut"] == "echec":
            del cache[signature]
        if signature not in cache:
            cache[signature] = client.documentaire_classe(code)
        return cache[signature]


def cartes_alertes(code, official, detail=False):
    alerts = official.get("alertes", [])
    st.subheader("Signaux officiels de disponibilité")
    st.caption(
        "ANSM via la BDPM · fichier du "
        + jour(official.get("date_fichier"))
        + ". Le statut concerne les médicaments cités, pas toute la classe."
    )
    if not alerts:
        st.info(
            "Aucune alerte identifiée pour cette classe dans les données officiellement rattachées. Vérifiez aussi les disponibilités fournisseurs."
        )
        return
    labels = {
        "rupture_confirmee": "Rupture de stock documentée",
        "tension": "Tension d'approvisionnement",
        "remise_a_disposition": "Remise à disposition",
        "arret_commercialisation": "Arrêt de commercialisation",
    }
    # Plusieurs présentations et CIS peuvent partager la même fiche ; conserver leur périmètre.
    groups = {}
    for alert in alerts:
        groups.setdefault((alert["url"], alert["statut"]), []).append(alert)
    selected = st.session_state.get("alerte_active")
    ordered = sorted(
        groups.values(),
        key=lambda a: (
            not any(x["id"] == selected for x in a),
            a[0]["statut"] == "remise_a_disposition",
            a[0]["medicament"],
        ),
    )
    for group in ordered if detail else ordered[:4]:
        alert = group[0]
        with st.container(border=True):
            etiquettes("ANSM", labels.get(alert["statut"], alert["statut_source"]))
            st.markdown("**" + alert["medicament"] + "**")
            if alert["statut"] == "rupture_confirmee":
                st.error("Rupture documentée pour cette spécialité.")
            elif alert["statut"] in {"tension", "arret_commercialisation"}:
                st.warning(labels[alert["statut"]] + " : vérifier la fiche officielle.")
            if len(group) > 1:
                st.caption(
                    f"{len(set(a['cis'] for a in group))} spécialité(s) rattachée(s) à cette fiche."
                )
            st.caption(
                "Statut depuis le "
                + jour(alert.get("date_debut"))
                + " · Fiche mise à jour le "
                + jour(alert.get("date_maj"))
            )
            if detail:
                st.link_button("Lire la fiche ANSM", alert["url"], key="ansm_" + alert["id"])
                st.link_button(
                    "Vérifier l'association officielle ATC",
                    alert["preuve_atc"],
                    key="atc_" + alert["id"],
                )
                if len(group) > 1:
                    with st.expander("Médicaments concernés"):
                        for name in sorted(set(a["medicament"] for a in group)):
                            st.write(name)
            else:
                st.button(
                    "Consulter dans PharmaSentinel",
                    key="ouvrir_alerte_" + alert["id"],
                    on_click=ouvrir_page,
                    args=("PharmaSentinel", code, alert["id"]),
                )
    if not detail and len(ordered) > 4:
        st.caption(
            f"{len(ordered)} fiches associées au total ; toutes sont accessibles dans PharmaSentinel."
        )


def conclusion_classe(code, demande_id, documentaire_id):
    summary = runtime().synthese_classe(code, demande_id, documentaire_id)
    with st.container(border=True):
        st.subheader("Conclusion et recommandations")
        st.markdown("**" + libelle(code) + "**")
        level_message = {
            "élevée": st.error,
            "modérée": st.warning,
            "faible": st.success,
            "indéterminée": st.info,
        }
        level_message[summary["vigilance"]]("Vigilance " + summary["vigilance"])
        st.write(summary["conclusion"])
        if (
            summary.get("synthese_documentaire")
            and not summary["synthese_documentaire"]["abstention_finale"]
        ):
            with st.expander("Synthèse sourcée de PharmaSentinel"):
                st.markdown(summary["synthese_documentaire"]["reponse"])
        st.markdown("**Actions recommandées**")
        for action in summary["recommandations"]:
            st.markdown("- " + action)
        st.caption(summary["limites"])
        with st.expander("Comprendre le niveau de vigilance"):
            st.write(summary["regle_vigilance"])
            st.caption(
                "Rupture documentée ou tension avec hausse prévue : élevée. Autre signal actif : modérée. Données insuffisantes : indéterminée. Périmètre vérifié sans hausse ni signal : faible. Ce classement n'est pas une probabilité de rupture."
            )
    cartes_alertes(code, summary["couverture"])
    documentaire = summary.get("synthese_documentaire")
    with st.container(border=True):
        st.subheader("Éclairage PharmaSentinel")
        if documentaire is None:
            st.info(
                "Le RAG hybride et Gemma recherchent et analysent les documents liés à cette classe."
            )
        elif documentaire["abstention_finale"]:
            st.info(
                "Aucune synthèse suffisamment étayée n'a pu être produite pour cette classe. Les alertes officielles ci-dessus restent consultables."
            )
        else:
            st.markdown(documentaire["reponse"])
            for proof in documentaire["preuves_acceptees"]:
                st.link_button(proof["titre"], proof["url"], key="classe_source_" + proof["source"])
        st.caption(
            "La pertinence documentaire ne prouve pas une rupture : seuls les statuts officiels documentés la qualifient."
        )
        st.button(
            "Explorer cette classe dans PharmaSentinel",
            key="explorer_classe",
            on_click=ouvrir_page,
            args=("PharmaSentinel", code),
        )


def jour(value):
    if value is None or pd.isna(value):
        return "Date non renseignée"
    parsed = pd.Timestamp(value)
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("Europe/Paris")
    return parsed.strftime("%d/%m/%Y")


def heure(value):
    return pd.Timestamp(value).tz_convert("Europe/Paris").strftime("%d/%m/%Y à %H:%M")


def message_indisponible(fonction):
    @wraps(fonction)
    def afficher(*args, **kwargs):
        try:
            return fonction(*args, **kwargs)
        except (ApiError, OSError, ValueError, KeyError, IndexError):
            st.error("Le service est momentanément indisponible. Réessayez dans quelques instants.")
            return None

    return afficher


def liste_publications():
    return pd.DataFrame(runtime().publications()["documents"])


@st.fragment(run_every=10)
@message_indisponible
def veille_sidebar():
    manager = runtime()
    if not st.session_state.get("ouverture_veille"):
        st.session_state.ouverture_veille = manager.submit("veille", {"declencheur": "ouverture"})
    daily = manager.ensure_daily()
    if daily:
        st.session_state.ouverture_veille = daily
    job = manager.read(st.session_state.ouverture_veille)
    st.markdown("**Votre veille sanitaire**")
    running = job["statut"] in {"en_attente", "en_cours"}
    if running:
        st.caption(
            "Actualisation en cours. Les publications déjà disponibles restent consultables."
        )
    elif job["statut"] == "echec":
        st.caption("La dernière actualisation n'a pas abouti. Vous pouvez la relancer.")
    else:
        report = manager.veille()["bilan"]
        if report:
            st.caption("Dernier passage le " + heure(report["date_fin_utc"]))
        if job["statut"] == "partiel":
            st.caption("Certains documents restent à vérifier.")
        if st.session_state.get("veille_affichee") != job["id"]:
            st.session_state.veille_affichee = job["id"]
            st.rerun()
    st.caption("Chaque jour à 7 h 30, heure de Paris, et à l'ouverture.")
    if st.button(
        "Actualiser les publications", key="veille_manuelle", width="stretch", disabled=running
    ):
        st.session_state.ouverture_veille = manager.submit("veille", {"declencheur": "manuel"})
        st.rerun()


def apercu_publication(row, key):
    with st.container(border=True):
        source = SOURCE_LABELS.get(row.organisme_source, row.organisme_source)
        st.markdown('<div class="ps-source">' + escape(source) + "</div>", unsafe_allow_html=True)
        st.markdown("**" + str(row.titre) + "**")
        format_document = "PDF" if getattr(row, "format", "") == "pdf" else "Page officielle"
        st.caption("Publié le " + jour(row.date_publication) + " • " + format_document)
        st.link_button("Lire la publication", row.url_officielle, key=key)


def accueil():
    entete(
        "Prévoir les besoins. Comprendre les signaux.",
        "Vos prévisions de consommation et vos sources sanitaires réunies dans un même espace.",
        "Votre tableau de bord",
    )
    docs = liste_publications()
    limits = catalogue()
    a, b, c = st.columns(3)
    a.metric("Classes de médicaments", len(limits["classes"]))
    b.metric("Horizons disponibles", "1, 3 et 6 mois")
    c.metric("Documents consultables", nombre(len(docs)))
    st.write("")
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        etiquettes("Prévisions nationales")
        st.subheader("PharmaDemand")
        st.write(
            "Visualisez les consommations récentes et les prévisions disponibles, puis préparez vos vérifications de stock."
        )
        st.button(
            "Voir mes prévisions",
            on_click=lambda: st.session_state.update(navigation="PharmaDemand"),
            width="stretch",
            type="primary",
        )
    with right, st.container(border=True):
        etiquettes("Sources officielles")
        st.subheader("PharmaSentinel")
        st.write(
            "Retrouvez les publications utiles et posez une question pour obtenir une réponse accompagnée de ses sources."
        )
        st.button(
            "Explorer la veille",
            on_click=lambda: st.session_state.update(navigation="PharmaSentinel"),
            width="stretch",
        )
    st.write("")
    st.subheader("À la une de la veille")
    recent = docs.loc[docs.date_publication.notna()].head(3)
    for row in recent.itertuples():
        apercu_publication(row, "accueil_" + row.document_id)
    st.caption(
        "Consommations nationales Medic’AM disponibles jusqu'à "
        + mois(limits["dernier_mois_medicam_fichiers"])
        + "."
    )


@st.fragment(run_every=3)
@message_indisponible
def resultats_demand():
    if st.session_state.pop("navigation_requise", False):
        st.rerun(scope="app")
    etat = runtime().actualite()
    chosen = st.session_state.get("classes_selectionnees", ["R06A"])
    signature = (
        tuple(chosen),
        etat["date_reference"],
        etat.get("empreinte_previsions", etat["empreinte_sources"]),
    )
    if chosen and st.session_state.get("selection_prevision") != signature:
        st.session_state.demand_job = prevision_automatique(chosen, etat)
        st.session_state.selection_prevision = signature
    job_id = st.session_state.get("demand_job")
    if not job_id:
        return
    job = runtime().read(job_id)
    if job["statut"] in {"en_attente", "en_cours"}:
        cartes_prevision(
            [
                {
                    "horizon": row["horizon"],
                    "mois": mois(row["mois_cible"]),
                    "volume": "Calcul en cours",
                    "tendance": "Chronos LoRA",
                    "sens": "inconnu",
                }
                for row in etat["echeances"]
            ]
        )
        st.info("Vos dernières prévisions se préparent. Elles s'afficheront automatiquement ici.")
        return
    if job["statut"] == "echec":
        cartes_prevision(
            [
                {
                    "horizon": row["horizon"],
                    "mois": mois(row["mois_cible"]),
                    "volume": "Indisponible",
                    "tendance": "Aucune valeur remplacée",
                    "sens": "inconnu",
                }
                for row in etat["echeances"]
            ]
        )
        st.error("Les prévisions n'ont pas pu être actualisées. Réessayez dans quelques instants.")
        reason = job.get("erreur", "")
        if reason.startswith("DataAvailabilityError:") and not any(
            s in reason for s in ["/", "\\"]
        ):
            st.warning(reason.split(":", 1)[1].strip())
        code = st.session_state.get("classe_active", chosen[0])
        conclusion_classe(code, None, documentaire_automatique(code, etat))
        return
    result = runtime().result(job_id)
    forecasts = pd.DataFrame(result["previsions"])
    forecasts = forecasts.loc[forecasts.atc3.isin(chosen)].copy()
    expected = {x["horizon"]: x["mois_cible"] for x in etat["echeances"]}
    if any(
        row.mois_cible != expected[row.horizon]
        or row.date_reference[:7] != etat["origine"]
        or row.date_reference > etat["date_reference"]
        for row in forecasts.itertuples()
    ):
        st.error(
            "Les mois calculés ne correspondent pas aux échéances actuelles. Actualisez les prévisions."
        )
        return
    history = pd.DataFrame(result["historique"])
    history["periode"] = pd.to_datetime(history["periode"])
    if forecasts.empty:
        st.info("Aucun résultat n'est disponible pour cette sélection.")
        return
    active = st.session_state.get("classe_active", chosen[0])
    if active not in chosen:
        active = chosen[0]
    if st.session_state.get("classe_graphique") != active:
        st.session_state.classe_graphique = active
    selected = st.selectbox(
        "Classe à afficher",
        list(forecasts.atc3.unique()),
        key="classe_graphique",
        format_func=libelle,
        on_change=choisir_classe,
        args=("classe_graphique",),
    )
    st.session_state.classe_active = selected
    predictions = forecasts.loc[forecasts.atc3.eq(selected)].sort_values("horizon")
    cards = []
    readings = []
    for row in predictions.itertuples():
        reading = tendance(row.prevision_boites, history, selected, row.mois_cible)
        readings.append(reading)
        cards.append(
            {
                "horizon": row.horizon,
                "mois": mois(row.mois_cible),
                "volume": nombre(row.prevision_boites),
                "tendance": reading["libelle"],
                "sens": reading["sens"],
            }
        )
    cartes_prevision(cards)
    st.caption(
        "Tendance comparée au même mois de l'année précédente, lorsque l'observation est disponible."
    )
    provenance = result["provenance"]
    with st.container(border=True):
        st.subheader("Consommations et prévisions")
        st.caption(
            "France, en nombre de boîtes. Les trois points correspondent aux horizons 1, 3 et 6 mois."
        )
        st.plotly_chart(
            forecast_figure(forecasts, history, selected),
            width="stretch",
            config={
                "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                "responsive": True,
            },
        )
        st.caption(
            "La zone colorée représente la plage du modèle. Elle ne garantit pas une couverture statistique."
        )
    left, right = st.columns(2, gap="medium")
    rising = any(r["sens"] == "hausse" for r in readings)
    with left, st.container(border=True):
        st.subheader("Tendance & vigilance")
        if job["resultat"]["repli"]:
            st.warning(
                "Certaines prévisions proviennent d'une estimation de secours. À interpréter avec prudence."
            )
        elif all(r["sens"] == "inconnu" for r in readings):
            st.write(
                "La comparaison sur un an n'est pas disponible pour cette sélection. Aucune tendance ne peut en être déduite."
            )
        elif rising:
            st.write(
                "Une hausse est prévue à au moins un horizon par rapport au même mois de l'année précédente."
            )
        elif any(r["sens"] == "baisse" for r in readings):
            st.write(
                "Les points comparables indiquent une baisse ou une stabilité sur un an. Vérifiez leur cohérence avec votre activité."
            )
        else:
            st.write(
                "Aucune hausse n'apparaît sur les points comparables. Une comparaison absente ne permet pas de conclure."
            )
        st.caption("Lecture du signal national, sans score de rupture ni seuil d'alerte local.")
    with right, st.container(border=True):
        st.subheader("Stock à vérifier")
        st.write(
            "Croisez ces tendances avec votre stock, vos ventes récentes, vos commandes en cours et vos délais fournisseurs."
        )
        st.markdown("**Réapprovisionnement à envisager si la couverture locale est insuffisante.**")
        st.caption("Aucune quantité d'achat n'est calculée en l'absence de données locales.")
    st.write("")
    with st.expander("Voir le détail des prévisions"):
        table = forecasts[["atc3", "mois_cible", "horizon", "prevision_boites"]].copy()
        table["atc3"] = table.atc3.map(libelle)
        table["mois_cible"] = table.mois_cible.map(mois)
        table = table.rename(
            columns={
                "atc3": "Classe ATC3",
                "mois_cible": "Mois prévu",
                "horizon": "Horizon (mois)",
                "prevision_boites": "Prévision (boîtes)",
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button(
            "Exporter les prévisions",
            table.to_csv(index=False).encode("utf-8-sig"),
            "previsions_pharmademand.csv",
            "text/csv",
            on_click="ignore",
        )
    st.caption(
        "Prévisions "
        + ("de secours" if job["resultat"]["repli"] else "Chronos LoRA")
        + " établies en "
        + mois(job["parametres"]["origine"])
        + ". Dernières consommations connues à cette date : "
        + mois(forecasts.derniere_consommation_connue.iloc[0])
        + ". Résultat disponible depuis le "
        + jour(provenance["cree_le_utc"])
        + "."
    )
    documentary_id = documentaire_automatique(selected, etat)
    st.session_state.setdefault("documentaires_classes", {})[selected] = documentary_id
    conclusion_classe(selected, job_id, documentary_id)


def demand():
    st.session_state.pop("navigation_requise", False)
    entete(
        "PharmaDemand",
        "Les trois prochaines échéances depuis aujourd'hui, éclairées par la veille officielle.",
        "Anticiper les besoins",
    )
    etiquettes("Consommation nationale", "1, 3 et 6 mois", "Données Medic’AM")
    etat = runtime().actualite()
    options = [c["atc3"] for c in etat["classes"]]
    if "classes_prevision" not in st.session_state:
        st.session_state.classes_prevision = st.session_state.get("classes_selectionnees", ["R06A"])
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        chosen = st.multiselect(
            "Classes de médicaments (ATC3)",
            options,
            key="classes_prevision",
            format_func=libelle,
            on_change=conserver_classes,
        )
        st.session_state.classes_selectionnees = list(chosen)
    with right:
        refresh = st.button("Actualiser les prévisions", key="calculer_demand", width="stretch")
    if not chosen:
        st.info("Choisissez au moins une classe de médicaments pour voir les prévisions.")
        return
    st.caption(
        "Référence : "
        + jour(etat["date_reference"])
        + " · heure de Paris. Échéances actualisées automatiquement."
    )
    signature = (
        tuple(chosen),
        etat["date_reference"],
        etat.get("empreinte_previsions", etat["empreinte_sources"]),
    )
    if refresh or st.session_state.get("selection_prevision") != signature:
        st.session_state.demand_job = prevision_automatique(chosen, etat, actualiser=refresh)
        st.session_state.selection_prevision = signature
    resultats_demand()


@st.fragment(run_every=3)
@message_indisponible
def reponse_sentinel(job_id=None, prefix=""):
    job_id = job_id or st.session_state.get("sentinel_job")
    if not job_id:
        return
    job = runtime().read(job_id)
    if job["statut"] in {"en_attente", "en_cours"}:
        st.info(
            "Recherche dans les publications officielles en cours. Votre réponse s'affichera ici avec ses sources."
        )
        return
    if job["statut"] == "echec":
        st.error(
            "La recherche n'a pas pu aboutir. Réessayez dans quelques instants ou consultez les publications."
        )
        return
    answer = runtime().result(job_id)
    with st.container(border=True):
        st.subheader("Votre éclairage documentaire")
        st.caption(answer["question"])
        if answer["abstention_finale"]:
            st.warning(
                "Les documents consultés ne permettent pas de répondre avec une preuve suffisamment précise."
            )
        else:
            st.markdown(answer["reponse"])
        st.caption("Réponse fondée sur les documents consultés. Aucun conseil de prescription.")
    if not answer["abstention_finale"]:
        st.subheader("Les sources de la réponse")
        for proof in answer["preuves_acceptees"]:
            with st.container(border=True):
                etiquettes("Source " + proof["source"], "Document officiel")
                st.markdown("**" + proof["titre"] + "**")
                st.write(proof["phrase_source"])
                st.caption(
                    "Publication : "
                    + jour(proof.get("date_publication"))
                    + (f" • Page {int(proof['page'])}" if proof.get("page") else "")
                )
                st.link_button(
                    "Vérifier la source", proof["url"], key=prefix + "preuve_" + proof["source"]
                )
    with st.expander("Consulter les extraits retrouvés"):
        for passage in answer["passages_effectifs"]:
            st.markdown(f"**[{passage['citation']}] {passage['titre']}**")
            st.write(passage["texte"])
            st.link_button(
                "Ouvrir le document officiel",
                passage["url_officielle"],
                key=prefix + "extrait_" + passage["citation"],
            )
    source_fields = ["source", "titre", "url", "date_publication", "page", "phrase_source"]
    export = {
        "question": answer["question"],
        "reponse": answer["reponse"]
        if not answer["abstention_finale"]
        else "Les preuves disponibles sont insuffisantes.",
        "sources": [{k: p.get(k) for k in source_fields} for p in answer["preuves_acceptees"]]
        if not answer["abstention_finale"]
        else [],
    }
    st.download_button(
        "Conserver la réponse et ses sources",
        json.dumps(export, ensure_ascii=False, indent=2).encode("utf-8"),
        "reponse_et_sources.json",
        "application/json",
        on_click="ignore",
        key=prefix + "export_reponse",
    )


def sentinel():
    st.session_state.pop("navigation_requise", False)
    entete(
        "PharmaSentinel",
        "L'information sanitaire utile, reliée à des sources que vous pouvez consulter.",
        "Comprendre les signaux",
    )
    etiquettes("ANSM", "Santé publique France", "Réseau Sentinelles")
    active = st.session_state.get("classe_active", "R06A")
    if st.session_state.get("classe_sentinel") != active:
        st.session_state.classe_sentinel = active
    code = st.selectbox(
        "Classe thérapeutique",
        list(NOMS),
        format_func=libelle,
        key="classe_sentinel",
        on_change=choisir_classe,
        args=("classe_sentinel",),
    )
    st.button(
        "Voir les prévisions de cette classe",
        key="retour_previsions",
        on_click=ouvrir_page,
        args=("PharmaDemand", code),
    )
    official = runtime().contexte_classe(code)
    cartes_alertes(code, official, detail=True)
    documentaire_id = documentaire_automatique(code, official)
    st.session_state.setdefault("documentaires_classes", {})[code] = documentaire_id
    st.subheader("Synthèse documentaire de la classe")
    st.session_state.sentinel_classe_job = documentaire_id
    reponse_sentinel(documentaire_id, "classe_")
    documents = liste_publications()
    tab_question, tab_publications = st.tabs(["Poser une question", "Publications récentes"])
    with tab_question:
        with st.form("question_documentaire"):
            st.subheader("Que souhaitez-vous vérifier ?")
            question = st.text_area(
                "Votre question",
                value="",
                placeholder="Ex. : que rapporte le dernier bulletin sur la grippe ?",
                max_chars=600,
                height=110,
                help="Précisez le médicament, le bulletin ou la période recherchée.",
            )
            submit = st.form_submit_button("Rechercher et répondre", type="primary")
        st.caption(
            "La réponse s'appuie sur les publications disponibles. Si la preuve manque, elle le signale."
        )
        if submit:
            if len(question.strip()) >= 3:
                st.session_state.sentinel_job = runtime().submit(
                    "sentinel", {"question": question.strip()}
                )
            else:
                st.warning("Précisez votre question avant de lancer la recherche.")
        reponse_sentinel()
    with tab_publications:
        left, right = st.columns(2)
        source = left.selectbox("Source", ["Toutes", *SOURCE_LABELS.values()])
        window = right.selectbox(
            "Période de publication", ["90 derniers jours", "30 derniers jours", "Tout le corpus"]
        )
        selected = (
            documents
            if source == "Toutes"
            else documents.loc[documents.organisme_source.map(SOURCE_LABELS).eq(source)]
        )
        known = selected.loc[selected.date_publication.notna()].copy()
        if window != "Tout le corpus":
            days = 30 if window.startswith("30") else 90
            cutoff = pd.Timestamp(datetime.now(ZoneInfo("Europe/Paris")).date()) - pd.Timedelta(
                days=days
            )
            known = known.loc[pd.to_datetime(known.date_publication).ge(cutoff)]
        st.caption(f"{len(known)} documents datés correspondent à votre sélection.")
        if known.empty:
            st.info(
                "Aucune publication datée dans cette sélection. Élargissez la période ou changez de source."
            )
        for row in known.head(12).itertuples():
            apercu_publication(row, "pub_" + row.document_id)
        if len(known) > 12:
            st.caption(
                "Les 12 documents les plus récents sont affichés. Affinez les filtres pour préciser la sélection."
            )
        unknown = selected.loc[selected.date_publication.isna()]
        with st.expander(f"Documents sans date de publication vérifiée ({len(unknown)})"):
            st.caption(
                "La date de collecte ne remplace pas la date de publication. Ces documents sont présentés séparément."
            )
            table = unknown[["titre", "organisme_source", "url_officielle"]].rename(
                columns={
                    "titre": "Document",
                    "organisme_source": "Source",
                    "url_officielle": "Lien officiel",
                }
            )
            table["Source"] = table.Source.map(SOURCE_LABELS).fillna(table.Source)
            st.dataframe(table, hide_index=True, width="stretch")
