"""Parcours Streamlit réellement exécuté avec les moteurs locaux, sans automatisation du navigateur."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest

from pharmasupply.application.client import ApiClient
from pharmasupply.application.jobs import ecrire


def verifier(root=ROOT, rapport_path=None):
    root = Path(root)
    manager = ApiClient(root)
    started = time.perf_counter()
    at = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    veille_id = at.session_state["ouverture_veille"]
    print("Accueil sans erreur ; veille déclenchée :", veille_id, flush=True)
    at.radio[0].set_value("PharmaDemand").run()
    at.multiselect(key="classes_prevision").set_value(["R06A", "J01C"]).run()
    at.button(key="calculer_demand").click().run()
    assert not at.exception
    demand_id = at.session_state["demand_job"]
    demand = manager.wait(demand_id)
    at.run()
    assert not at.exception and demand["statut"] == "termine"
    assert not demand["resultat"]["repli"] and len(at.dataframe) >= 1
    print("Prévisions réelles affichées :", demand_id, flush=True)
    at.radio[0].set_value("PharmaSentinel").run()
    at.text_area[0].set_value("Que dit le bulletin du 2 décembre 2026 sur la grippe ?")
    next(button for button in at.button if button.label == "Rechercher et répondre").click().run()
    assert not at.exception
    sentinel_id = at.session_state["sentinel_job"]
    sentinel = manager.wait(sentinel_id)
    at.run()
    assert not at.exception and sentinel["statut"] == "termine"
    response = manager.result(sentinel_id)
    assert response["generation_executee"] and not response["abstention_finale"] and response["preuves_acceptees"]
    assert any("[S" in item.value for item in at.markdown)
    print("Réponse Gemma et citation affichées :", sentinel_id, flush=True)
    veille = manager.wait(veille_id)
    at.radio[0].set_value("Vue d'ensemble").run()
    assert not at.exception
    report = {"accueil_sans_erreur": True, "previsions_affichees": True, "reponse_sourcee_affichee": True,
        "publication_consultable": len(at.get("link_button")) > 0, "veille_ouverture": veille_id,
        "statut_veille": veille["statut"], "demand_job": demand_id, "sentinel_job": sentinel_id,
        "erreurs_streamlit": 0, "secondes": time.perf_counter() - started,
        "methode": "Streamlit AppTest, appels HTTP FastAPI et modèles réels ; sans navigateur simulé en image."}
    ecrire(rapport_path or root / "reports/application24/parcours_reel.json", report)
    return report


if __name__ == "__main__":
    print(verifier(), flush=True)
