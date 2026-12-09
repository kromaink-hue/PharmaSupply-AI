"""Tests de navigation Streamlit avec réponses HTTP simulées explicitement synthétiques."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import ui
from pharmasupply.application.api import records
from pharmasupply.application.jobs import ecrire, lire
from pharmasupply.application.services import demand_catalogue, publications
from pharmasupply.pharmademand.actualisation import echeances
from pharmasupply.application.liaison import synthese
from pharmasupply.referentiels.atc3 import NOMS
from app.presentation import mois

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("date_calcul,premier_mois,accepte", [
    ("2026-12-09", "2027-01", True),
    ("2026-11-30", "2027-01", False),
    ("2026-12-11", "2027-01", False),
    ("2026-12-09", "2027-02", False),
])
def test_previsions_changement_de_jour(monkeypatch, date_calcul, premier_mois, accepte):
    from unittest.mock import Mock

    etat = {**echeances("2026-12-10"), "empreinte_sources": "source"}
    previsions = [{
        "atc3": "C09A", "horizon": horizon, "mois_cible": cible,
        "date_reference": date_calcul, "prevision_boites": 1000,
        "p10": 900, "p90": 1100, "derniere_consommation_connue": "2026-07",
    } for horizon, cible in [(1, premier_mois), (3, "2027-03"), (6, "2027-06")]]
    client = Mock(url="fixture")
    client.actualite.return_value = etat
    client.read.return_value = {
        "statut": "termine", "parametres": {"origine": "2026-12"},
        "resultat": {"repli": False},
    }
    client.result.return_value = {
        "previsions": previsions,
        "historique": [{"atc3": "C09A", "periode": "2026-01-01", "nombre_boites": 1000}],
        "provenance": {"cree_le_utc": date_calcul},
    }
    monkeypatch.setattr(ui, "runtime", lambda: client)
    monkeypatch.setattr(ui, "prevision_automatique", lambda *args: "job")
    monkeypatch.setattr(ui, "documentaire_automatique", lambda *args: "documentaire")
    monkeypatch.setattr(ui, "conclusion_classe", lambda *args: None)
    interface = AppTest.from_string(
        "import streamlit as st\nfrom front.ui import resultats_demand\n"
        "st.session_state.classes_selectionnees = ['C09A']\nresultats_demand()"
    ).run()

    assert not interface.exception
    assert bool(interface.error) is not accepte
    assert previsions[0]["date_reference"] == date_calcul
    if accepte:
        assert len(interface.get("plotly_chart")) == 1
        assert any("09/12/2026" in caption.value for caption in interface.caption)


@pytest.mark.parametrize("statut", ["echec", "en_cours", "termine"])
def test_documentaire_cache_relance_uniquement_echec(monkeypatch, statut):
    import threading
    from unittest.mock import Mock

    etat = {"date_reference": "2026-12-09", "empreinte_sources": "source"}
    signature = ("sentinel-classe", "A07D", "2026-12-09", "source")
    cache = {signature: "ancien"}
    client = Mock()
    client.read.return_value = {"statut": statut}
    client.documentaire_classe.return_value = "nouveau"
    monkeypatch.setattr(ui, "runtime", lambda: client)
    monkeypatch.setattr(ui, "affichages_previsions", lambda: (cache, threading.Lock()))

    attendu = "nouveau" if statut == "echec" else "ancien"
    assert ui.documentaire_automatique("A07D", etat) == attendu
    assert cache[signature] == attendu
    assert client.documentaire_classe.call_count == int(statut == "echec")


class ManagerInterface:
    def __init__(self, folder):
        self.calls = []
        self.folder = folder
        # Données synthétiques réservées au test de l'affichage, jamais utilisées par la démonstration.
        table = pd.DataFrame([{"atc3": "R06A", "mois_cible": target, "horizon": h,
            "prevision_boites": 1000 + h, "p10": 900, "p90": 1100, "prevision_naive": 950,
            "modele_utilise": "Chronos-2 Small + LoRA", "statut_inference": "chronos_ok",
            "date_reference": echeances()["date_reference"],
            "derniere_consommation_connue": "2026-03"} for h, target in [(x['horizon'],x['mois_cible']) for x in echeances()['echeances']]])
        table.to_parquet(folder / "previsions.parquet", index=False)
        pd.DataFrame([{"atc3": "R06A", "periode": pd.Timestamp("2026-03-01"), "nombre_boites": 999}]).to_parquet(
            folder / "historique_affichage.parquet", index=False)
        ecrire(folder / "manifest.json", {"configuration": {"model_id": "fixture"}, "adapter_version": "fixture",
            "cree_le_utc": "2026-12-02T12:00:00Z", "erreur_modele": None})
        ecrire(folder / "reponse.json", {"question": "Fixture de test", "reponse": "Abstention : fixture sans preuve.",
            "abstention_finale": True, "generation_executee": False, "secondes": 0,
            "preuves_acceptees": [], "passages_effectifs": [], "index": "fixture"})

    def ensure_daily(self):
        return None

    def catalogue(self, classes=None, horizons=None):
        return demand_catalogue(ROOT, classes, horizons)

    def actualite(self):
        return {**echeances(), 'empreinte_sources':'fixture', 'classes':[{'atc3':c,'nom_fr':n} for c,n in NOMS.items()]}

    def previsions_actuelles(self, classes):
        return self.submit('demand', {'classes':list(classes),'horizons':[1,3,6], 'mode':'actuel', **echeances()})

    def documentaire_classe(self, code):
        self.calls.append(('documentaire_classe', {'atc3':code}))
        return 'fixture_documentaire'

    def contexte_classe(self, code):
        return {**self.actualite(), 'alertes':[], 'couverture_complete':False, 'date_fichier':None}

    def synthese_classe(self, code, prevision_job=None, documentaire_job=None):
        return synthese(code, self.result('fixture_demand'), None, self.contexte_classe(code), echeances()['date_reference'])

    def publications(self):
        return {"documents": records(publications(ROOT))}

    def veille(self):
        return {"bilan": None, "planification": None}

    def result(self, job_id):
        if job_id == "fixture_demand":
            return {"previsions": records(pd.read_parquet(self.folder / "previsions.parquet")),
                    "historique": records(pd.read_parquet(self.folder / "historique_affichage.parquet")),
                    "provenance": lire(self.folder / "manifest.json")}
        return lire(self.folder / "reponse.json")

    def submit(self, kind, params):
        self.calls.append((kind, params))
        return "fixture_" + kind

    def read(self, job_id):
        if job_id == "fixture_veille":
            return {"id": job_id, "statut": "termine", "service": "veille"}
        if job_id == "fixture_demand":
            return {"id": job_id, "statut": "termine", "parametres": {"origine": echeances()['origine']},
                    "resultat": {"dossier": str(self.folder), "repli": False, "secondes": 0}}
        return {"id": job_id, "statut": "termine", "resultat": {"fichier": str(self.folder / "reponse.json")}}


@pytest.fixture
def interface(monkeypatch, tmp_path):
    manager = ManagerInterface(tmp_path)
    ui.affichages_previsions.clear()
    monkeypatch.setattr(ui, "runtime", lambda: manager)
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert len(at.exception) == 0
    return at, manager


def test_accueil_et_veille_ouverture_unique(interface):
    at, manager = interface
    assert at.title[0].value == "Prévoir les besoins. Comprendre les signaux."
    assert len(at.metric) == 3
    at.run()
    assert len([x for x in manager.calls if x[0] == "veille"]) == 1


def test_prevision_formulaire_graphique_et_tableau(interface):
    at, manager = interface
    at.radio[0].set_value("PharmaDemand").run()
    assert len(at.exception) == 0
    # Les trois horizons s'affichent dès l'ouverture, avant toute action manuelle.
    demand_call = [x for x in manager.calls if x[0] == "demand"][-1]
    assert demand_call[1]["horizons"] == [1, 3, 6]
    targets = [mois(x['mois_cible']) for x in echeances()['echeances']]
    assert any(all(t in x.value for t in targets) for x in at.markdown)
    at.button(key="calculer_demand").click().run()
    assert len(at.exception) == 0
    demand_call = [x for x in manager.calls if x[0] == "demand"][-1]
    assert demand_call[1]["horizons"] == [1, 3, 6]
    assert any("Chronos LoRA" in x.value for x in at.caption)
    assert len(at.dataframe) >= 1


def test_selection_vide_expliquee(interface):
    at, _ = interface
    at.radio[0].set_value("PharmaDemand").run()
    at.multiselect(key="classes_prevision").set_value([]).run()
    assert len(at.exception) == 0
    assert any("au moins" in x.value for x in at.info)


def test_pharmasentinel_question_et_publications(interface):
    at, manager = interface
    at.radio[0].set_value("PharmaSentinel").run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 2 and len(at.text_area) == 1
    at.text_area[0].set_value("Que rapporte le bulletin sur la grippe ?")
    buttons = [x for x in at.button if x.label == "Rechercher et répondre"]
    buttons[0].click().run()
    assert len(at.exception) == 0
    assert manager.calls[-1][0] == "sentinel"
    assert any("preuve suffisamment précise" in x.value for x in at.warning)


def test_navigation_ne_redemande_pas_la_meme_prevision(interface):
    at, manager = interface
    for section in ["PharmaDemand", "PharmaSentinel", "Vue d'ensemble", "PharmaDemand"]:
        at.radio[0].set_value(section).run()
        assert len(at.exception) == 0
    assert len([x for x in manager.calls if x[0] == "demand"]) == 1
    assert not [x for x in manager.calls if x[0] == "sentinel"]


def test_navigation_depuis_conclusion_conserve_classe(interface):
    at, _ = interface
    at.radio[0].set_value("PharmaDemand").run()
    at.button(key="explorer_classe").click().run()
    assert not at.exception and at.session_state["navigation"] == "PharmaSentinel"
    assert at.selectbox(key="classe_sentinel").value == "R06A"
    at.button(key="retour_previsions").click().run()
    assert not at.exception and at.selectbox(key="classe_graphique").value == "R06A"


def test_erreur_technique_masquee(interface, monkeypatch):
    at, manager = interface
    original = manager.read

    def fail(job_id):
        if job_id == "fixture_demand":
            return {"statut": "echec", "erreur": "Traceback C:/secret/modele.py token=interne"}
        return original(job_id)
    monkeypatch.setattr(manager, "read", fail)
    at.radio[0].set_value("PharmaDemand").run()
    assert not at.exception
    assert any("n'ont pas pu" in x.value for x in at.error)
    visible = str(at)
    assert "C:/secret" not in visible and "token=interne" not in visible


def test_aucun_chemin_code_ou_parametre_interne_affiche(interface):
    at, _ = interface
    for page in ["PharmaDemand", "PharmaSentinel"]:
        at.radio[0].set_value(page).run()
        assert not at.exception and not at.code
        visible = " ".join(x.value for x in [*at.markdown, *at.caption, *at.info, *at.warning])
        assert "data/processed" not in visible and "adapter_version" not in visible and "index_sha256" not in visible
