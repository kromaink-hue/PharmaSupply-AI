"""Parcours de l'application réelle dans Docker, sans réponses synthétiques."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PHARMASUPPLY_ROOT", Path.cwd()))
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from streamlit.testing.v1 import AppTest

from pharmasupply.application.client import ApiClient
from pharmasupply.referentiels.atc3 import NOMS

PREVIOUS_VEILLE = None


def verifier():
    client = ApiClient(ROOT)
    state = client.actualite()
    assert len(state["classes"]) == 16
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60)
    if PREVIOUS_VEILLE:
        assert client.read(PREVIOUS_VEILLE)["statut"] in {"termine", "partiel"}
        app.session_state["ouverture_veille"] = PREVIOUS_VEILLE
    app.run()
    assert not app.exception
    veille_id = app.session_state["ouverture_veille"]
    client.wait(veille_id)
    app.run()
    app.radio(key="navigation").set_value("PharmaDemand").run()
    assert not app.exception
    app.multiselect(key="classes_prevision").set_value(["R06A", "J01C"]).run()
    demand_id = app.session_state["demand_job"]
    task = client.wait(demand_id)
    assert task["statut"] == "termine", task
    result = client.result(demand_id)
    rows = result["previsions"]
    targets = {x["horizon"]: x["mois_cible"] for x in state["echeances"]}
    assert len(rows) == 6 and all(r["mois_cible"] == targets[r["horizon"]] for r in rows)
    assert all(r["date_reference"] == state["date_reference"] and r["statut_inference"] == "chronos_ok" for r in rows)
    app.run()
    assert not app.exception
    app.selectbox(key="classe_graphique").set_value("J01C").run()
    assert not app.exception
    assert any("Conclusion et recommandations" == x.value for x in app.subheader)
    class_job = app.session_state["documentaires_classes"]["J01C"]
    class_task = client.wait(class_job)
    assert class_task["statut"] == "termine", class_task
    class_answer = client.result(class_job)
    assert all(p["methode"] == "hybride" for p in class_answer["passages_effectifs"])
    # L'abstention est un résultat valide lorsqu'aucune preuve précise n'est disponible.
    assert class_answer["generation_executee"] or class_answer["abstention_finale"]
    summary = client.synthese_classe("J01C", demand_id, class_job)
    assert summary["previsions"] and summary["vigilance"] in {"faible", "modérée", "élevée", "indéterminée"}
    assert all(a["url"].startswith("https://ansm.sante.fr/") and a["preuve_atc"] for a in summary["alertes"])
    buttons = [b for b in app.button if str(b.key).startswith("ouvrir_alerte_")]
    if buttons:
        buttons[0].click().run()
    else:
        app.button(key="explorer_classe").click().run()
    assert not app.exception and app.session_state["navigation"] == "PharmaSentinel"
    assert app.selectbox(key="classe_sentinel").value == "J01C"
    assert any("ANSM" in x.value for x in app.markdown)
    app.button(key="retour_previsions").click().run()
    assert not app.exception and app.session_state["navigation"] == "PharmaDemand"
    assert app.selectbox(key="classe_graphique").value == "J01C"
    assert not app.code
    contexts = {code: client.contexte_classe(code) for code in NOMS}
    empty = [code for code, data in contexts.items() if not data["alertes"]]
    no_alert = None
    if empty:
        code = empty[0]
        no_alert = client.synthese_classe(code)
        assert no_alert["vigilance"] == "indéterminée" and not no_alert["alertes"]
    # Laisser la veille existante terminer avant tout contrôle de redémarrage.
    veille = client.wait(veille_id)
    assert veille["statut"] in {"termine", "partiel"}, veille
    return {"reussi": True, "date_reference": state["date_reference"], "echeances": state["echeances"],
        "classes_verifiees": state["classes"], "previsions": rows, "demand_job": demand_id,
        "synthese_classe": summary, "class_job": class_job, "generation_gemma_classe": class_answer["generation_executee"],
        "citations_verifiees": len(class_answer["preuves_acceptees"]), "navigation_classe_conservee": True,
        "cas_sans_alerte": no_alert, "veille_job": veille_id, "veille_statut": veille["statut"],
        "erreurs_streamlit": 0, "methode": "Streamlit AppTest dans le conteneur interface, API et moteurs réels."}


if __name__ == "__main__":
    print(json.dumps(verifier(), ensure_ascii=False))
