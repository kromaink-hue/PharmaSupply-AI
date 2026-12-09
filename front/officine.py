"""Stocks fictifs publics ou stocks locaux, uniquement en mémoire de session."""

import hashlib
import os

import pandas as pd
import streamlit as st

from front.client import ApiError
from pharmasupply.smart_reorder.stocks import (
    COLONNES,
    analyser,
    autorise,
    importer,
    oublier_session,
)
from pharmasupply.referentiels.atc3 import NOMS, libelle


@st.cache_data(ttl=300, show_spinner=False)
def _references_publiques():
    # Exclusivement la BDPM publique ; aucun argument ni résultat d'officine.
    from front.ui import runtime

    return runtime().referentiel_cip13()


def _nouveau_fichier():
    for key in ("officine_lignes", "officine_signature"):
        st.session_state.pop(key, None)


def _nombre(value, unite=""):
    return (
        "Non renseigné"
        if value is None
        else f"{value:,.1f}".replace(",", " ").replace(".", ",") + unite
    )


def effacer_donnees():
    """Effacer l'état privé et les uploads de cette seule session Streamlit."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx(suppress_warning=True)
    if ctx is not None:
        ctx.uploaded_file_mgr.remove_session_files(ctx.session_id)
    oublier_session(st.session_state)


def confidentialite():
    st.markdown("### Confidentialité et protection des données — RGPD")
    st.write(
        "Cette fonctionnalité permet d'analyser les stocks d'une officine à partir d'un fichier CSV ou Excel."
    )
    st.write(
        "Les fichiers importés sont transmis aux serveurs hébergeant PharmaSupply AI sur Streamlit Cloud pour un traitement temporaire."
    )
    st.write(
        "N'importez aucune donnée personnelle concernant des patients, salariés ou clients, ni aucune information commerciale confidentielle."
    )
    st.write(
        "Les données importées sont destinées uniquement à l'analyse de votre session. Une commande permet d'effacer les données et fichiers accessibles à l'application."
    )
    st.write(
        "PharmaSupply AI est un outil expérimental d'aide à la décision. Les résultats ne constituent pas des instructions automatiques d'achat et doivent être confrontés aux besoins réels de l'officine et aux informations des fournisseurs."
    )
    with st.expander("Notice de confidentialité"):
        st.markdown("""
**Finalité :** analyser les couvertures et priorités à partir de stocks et ventes fictifs.
**Données attendues :** CIP13, nom facultatif, stock, ventes à 30/90 jours, délai fournisseur et commandes en cours. Aucune donnée personnelle attendue.

**Traitement et destinataires techniques :** le navigateur transmet le fichier à Streamlit Cloud. Les calculs sont effectués dans cette session Streamlit ; les stocks ne sont envoyés ni à FastAPI, ni aux modèles IA, ni au RAG. Le backend fournit uniquement les référentiels publics et le contexte national.

**Conservation et effacement :** cette fonction ne crée ni fichier de stocks persistant ni cache partagé. Les lignes importées restent dans l'état de session et l'upload dans le gestionnaire de fichiers en mémoire de Streamlit. « Effacer mes données » supprime ces éléments accessibles à l'application et réinitialise l'import. La durée de vie d'une session déconnectée et les éventuelles copies techniques ou traces de l'hébergeur ne sont pas garanties par ce bouton. Aucune suppression de ces copies n'est promise.

**Contact de confidentialité : [k.romain@ymail.com](mailto:k.romain@ymail.com).** Pour toute question de confidentialité ou demande d'exercice des droits, écrivez à cette adresse.

**Identité juridique du responsable du traitement : à renseigner par l'éditeur avant mise en production.** La base légale applicable, les conditions de sous-traitance et les éventuels transferts hors UE restent à documenter si des données personnelles sont traitées.

**Droits lorsque le RGPD s'applique :** accès, rectification, effacement, limitation et, selon la situation, opposition et portabilité ; retrait du consentement si le traitement repose sur celui-ci ; réclamation auprès de la CNIL. Les demandes peuvent être adressées au contact de confidentialité ci-dessus.

La confirmation ci-dessous rappelle les consignes ; elle n'est pas une preuve de conformité RGPD.
[Information des personnes — CNIL](https://www.cnil.fr/fr/informer-les-personnes)
""")


def officine():
    if not autorise():
        oublier_session(st.session_state)
        st.info(
            "Mon officine est réservé à l'installation locale. L'import de stocks est désactivé en accès public."
        )
        return
    st.subheader("Mon officine")
    public = os.environ.get("PHARMASUPPLY_DEPLOYMENT", "").lower() == "public"
    if public:
        confidentialite()
    st.caption(
        "Import privé et temporaire dans cette session. Aucun envoi des stocks à l'API, à Gemma ou au RAG ; aucune commande automatique."
    )
    st.button("Effacer mes données", on_click=effacer_donnees)
    confirme = not public or st.checkbox(
        "J'ai pris connaissance des consignes de confidentialité et je confirme utiliser uniquement des données fictives.",
        key="officine_confirmation",
        on_change=_confirmation_modifiee,
    )
    with st.expander("Préparer mon fichier"):
        st.write(
            "Les colonnes supplémentaires sont acceptées et ignorées par l'analyse. Seuls les champs reconnus ci-dessous sont utilisés ; n'ajoutez aucune donnée personnelle ou confidentielle."
        )
        st.write(
            "CSV ou Excel .xlsx, une seule feuille, 5 Mo et 10 000 médicaments maximum. CIP13 et stock obligatoires ; les autres colonnes sont facultatives. Les quantités doivent être exprimées en boîtes de la même présentation. Ne joignez aucune donnée patient."
        )
        st.write(
            "Ventes : 30 jours prioritaires, sinon 90 jours. Le délai fournisseur est exprimé en jours. Laissez les informations inconnues vides, sans les remplacer par zéro."
        )
        st.download_button(
            "Télécharger les en-têtes CSV",
            (";".join(COLONNES) + "\n").encode("utf-8-sig"),
            "modele_stocks.csv",
            "text/csv",
        )
    generation = st.session_state.get("officine_generation", 0)
    upload = st.file_uploader(
        "Importer mes stocks",
        type=["csv", "xlsx"],
        key=f"officine_fichier_{generation}",
        on_change=_nouveau_fichier,
        max_upload_size=5,
        disabled=not confirme,
    )
    if not confirme:
        return
    if upload is None:
        _nouveau_fichier()
        st.info("Importez votre fichier pour calculer les couvertures et les priorités locales.")
        return
    data = upload.getvalue()
    signature = hashlib.sha256(data).hexdigest()
    if st.session_state.get("officine_signature") != signature:
        _nouveau_fichier()
        try:
            st.session_state.officine_lignes = importer(data, upload.name)
            st.session_state.officine_signature = signature
        except (ValueError, UnicodeError):
            # Les erreurs de validation ne reprennent jamais le contenu des cellules.
            st.error(
                "Import refusé. Vérifiez les colonnes, les CIP13, les doublons et les nombres ; utilisez un CSV ou un .xlsx sans formule."
            )
            return
        except Exception:
            st.error("Fichier Excel illisible. Exportez les valeurs dans le modèle CSV proposé.")
            return
    from front.ui import runtime

    reference = {"medicaments": [], "alertes": []}
    national = {"lignes": []}
    try:
        with st.spinner("Chargement du référentiel officiel et du contexte national…"):
            reference = _references_publiques()
            national = runtime().decision()  # Lecture seulement : aucune inférence ni génération.
    except ApiError:
        st.warning(
            "Le contexte officiel ou national est temporairement indisponible. Les calculs locaux restent accessibles ; aucun signal manquant n'est remplacé."
        )
    rows = analyser(st.session_state.officine_lignes, reference, national)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Présentations importées", len(rows))
    c2.metric("Stocks sous le délai", sum(r["stock_insuffisant"] is True for r in rows))
    c3.metric("Associations ATC établies", sum(r["atc3"] is not None for r in rows))
    c4.metric(
        "Avec signal officiel actif",
        sum(
            any(
                a["statut"]
                in {"rupture_confirmee", "tension", "risque_rupture", "arret_commercialisation"}
                for a in r["alertes"]
            )
            for r in rows
        ),
    )
    st.caption(
        "Couverture = stock disponible ÷ ventes quotidiennes locales. Les commandes en cours sans date d'arrivée sont exclues. Les variations nationales ne sont jamais appliquées aux ventes locales."
    )
    left, right = st.columns(2)
    codes = sorted({r["atc3"] for r in rows if r["atc3"]})
    selected = left.multiselect(
        "Classes thérapeutiques",
        codes,
        format_func=lambda c: libelle(c) if c in NOMS else c,
        key="officine_classes",
    )
    levels = right.multiselect(
        "Vigilance locale", ["élevée", "modérée", "faible", "indéterminée"], key="officine_niveaux"
    )
    query = (
        st.text_input("Rechercher un médicament ou un CIP13", key="officine_recherche")
        .strip()
        .casefold()
    )
    insufficient = st.checkbox(
        "Uniquement les stocks insuffisants pour le délai", key="officine_insuffisants"
    )
    filtered = [
        r
        for r in rows
        if (not selected or r["atc3"] in selected)
        and (not levels or r["vigilance"] in levels)
        and (not insufficient or r["stock_insuffisant"] is True)
        and (
            not query
            or query
            in (r["cip13"] + " " + (r["nom_officiel"] or "") + " " + (r["nom"] or "")).casefold()
        )
    ]
    if not filtered:
        st.info("Aucun médicament ne correspond aux filtres.")
        return
    display = [
        {
            "CIP13": r["cip13"],
            "Médicament": r["nom_officiel"] or r["nom"] or "Non identifié",
            "Classe": libelle(r["atc3"]) if r["atc3"] in NOMS else r["atc3"] or "Non établie",
            "Stock (boîtes)": r["stock"],
            "Boîtes / jour": r["consommation_journaliere"],
            "Couverture (jours)": r["couverture_jours"],
            "Délai (jours)": r["delai_fournisseur_j"],
            "Commandes (boîtes)": r["commandes_en_cours"],
            "Situation locale": r["etat_stock"],
            "Vigilance": r["vigilance"],
        }
        for r in filtered
    ]
    st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch")
    by_cip = {r["cip13"]: r for r in filtered}
    if st.session_state.get("officine_detail") not in by_cip:
        st.session_state.officine_detail = next(iter(by_cip))
    cip = st.selectbox("Détails par médicament", list(by_cip), key="officine_detail")
    row = by_cip[cip]
    with st.container(border=True):
        st.subheader("Analyse du stock local")
        st.text(row["nom_officiel"] or row["nom"] or row["cip13"])
        st.write("**Situation :** " + row["etat_stock"] + " · **Vigilance :** " + row["vigilance"])
        st.write(
            "Consommation : "
            + _nombre(row["consommation_journaliere"], " boîte(s)/jour")
            + (f" — ventes sur {row['fenetre_jours']} jours." if row["fenetre_jours"] else ".")
        )
        st.write(
            "Couverture : "
            + _nombre(row["couverture_jours"], " jours")
            + " · Délai : "
            + _nombre(row["delai_fournisseur_j"], " jours")
        )
        for action in row["recommandations"]:
            st.markdown("- " + action)
        st.caption(
            "Vigilance : élevée si stock sous le délai, rupture officielle ou arrêt ; modérée si tension/risque officiel ou couverture égale au délai ; indéterminée si calcul ou association incomplet ; faible sinon. Une hausse nationale ne prouve aucune rupture."
        )
    st.markdown("**Contexte national de la classe — sans conversion en commande locale**")
    if row["previsions_nationales"]:
        evolutions = {r["horizon"]: r for r in row["evolutions_nationales"]}
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Horizon (mois)": p["horizon"],
                        "Mois prévu": p["mois_cible"],
                        "Prévision nationale (boîtes)": p["prevision_boites"],
                        "Évolution nationale (%)": evolutions.get(p["horizon"], {}).get(
                            "variation_pct"
                        ),
                    }
                    for p in row["previsions_nationales"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info(
            "Aucune prévision nationale disponible pour cette présentation dans les résultats actuels."
        )
    st.markdown("**Alertes officielles de cette spécialité / présentation**")
    if not row["alertes"]:
        st.info(
            "Aucune alerte vérifiée n'a été retrouvée pour cette présentation dans les sources disponibles. Cela ne garantit pas sa disponibilité chez les fournisseurs."
        )
    for alert in row["alertes"]:
        with st.container(border=True):
            st.write(alert["organisme"] + " · " + alert["statut_source"])
            st.caption(
                "Mise à jour : "
                + str(alert.get("date_maj") or "non précisée")
                + " · Fichier : "
                + str(alert.get("date_fichier") or "non précisée")
            )
            st.link_button("Consulter la source officielle", alert["url"])
    if row["preuve_atc"]:
        st.link_button("Justificatif de la correspondance ATC", row["preuve_atc"])
    if row["atc3"] in NOMS:
        from front import ui

        a, b = st.columns(2)
        a.button("Voir PharmaDemand", on_click=ui.ouvrir_page, args=("PharmaDemand", row["atc3"]))
        b.button(
            "Voir PharmaSentinel", on_click=ui.ouvrir_page, args=("PharmaSentinel", row["atc3"])
        )
    dates = ", ".join(
        sorted({p["date_source"] for p in reference.get("sources", []) if p.get("date_source")})
    )
    st.caption(
        "Source : Base de données publique des médicaments (BDPM). Dates des fichiers : "
        + (dates or "indisponibles")
        + "."
    )


def _confirmation_modifiee():
    if not st.session_state.get("officine_confirmation"):
        effacer_donnees()
