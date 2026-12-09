"""Contrôle de la nouvelle présentation avec les sorties réelles du parcours d'inférence."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.charts import forecast_figure
from app.presentation import mois, nombre
from pharmasupply.application.client import ApiClient
from pharmasupply.application.jobs import ecrire, lire


def verifier(parcours=None):
    folder = ROOT / "reports/interface26"
    parcours = parcours or lire(folder / "parcours_reel.json")
    client = ApiClient(ROOT)
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60)
    at.session_state["navigation"] = "PharmaDemand"
    at.session_state["ouverture_veille"] = parcours["veille_ouverture"]
    at.run()
    assert not at.exception and not at.error
    automatic_id = at.session_state["demand_job"]
    job = client.wait(automatic_id)
    at.run()
    assert not at.exception and not at.error and not job["resultat"]["repli"]
    result = client.result(automatic_id)
    table = pd.DataFrame(result["previsions"])
    selected = at.session_state["classe_graphique"]
    rows = table.loc[table.atc3.eq(selected)].sort_values("horizon")
    assert rows.horizon.tolist() == [1, 3, 6]
    html = " ".join(item.value for item in at.markdown)
    assert all(mois(row.mois_cible) in html and nombre(row.prevision_boites) in html for row in rows.itertuples())
    assert len(at.get("plotly_chart")) == 1
    figure = forecast_figure(table, pd.DataFrame(result["historique"]), selected)
    assert list(figure.data[-1].y) == rows.prevision_boites.tolist()
    assert not at.code
    visible = " ".join(x.value for x in [*at.markdown, *at.caption, *at.info, *at.warning])
    assert not any(word in visible for word in ["data/processed", "adapter_version", "statut_inference", "Traceback"])
    at.radio[0].set_value("PharmaSentinel").run()
    at.session_state["sentinel_job"] = parcours["sentinel_job"]
    at.run()
    assert not at.exception and not at.error and not at.code
    answer = client.result(parcours["sentinel_job"])
    assert answer["generation_executee"] and answer["preuves_acceptees"] and not answer["abstention_finale"]
    assert any(answer["reponse"] == item.value for item in at.markdown)
    assert len(at.get("link_button")) > 0
    visible = " ".join(x.value for x in [*at.markdown, *at.caption])
    assert answer["index"] not in visible
    before = lire(folder / "fichiers_avant.json")
    changed = [p for p, digest in before.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest]
    assert not changed, "Un fichier protégé a changé : " + str(changed)
    report = {"previsions_automatiques": True, "job_automatique": automatic_id, "modele": "Chronos-2 Small + LoRA V1",
        "repli": False, "horizons": rows.horizon.tolist(), "mois_affiches": [mois(x) for x in rows.mois_cible],
        "valeurs_cartes_identiques_api": True, "valeurs_graphique_identiques_api": True,
        "gemma_execute": True, "reponse_affichee_identique_api": True,
        "citations": len(answer["preuves_acceptees"]), "index_non_affiche": True,
        "question_job": parcours["sentinel_job"], "veille_job": parcours["veille_ouverture"],
        "aucun_code_affiche": True, "fichiers_proteges_inchanges": len(before),
        "notebooks_inchanges": sum(p.endswith('.ipynb') for p in before),
        "responsive": "Grille à une colonne sous 760 px ; contrôle CSS, sans inspection réelle par navigateur",
        "controle_visuel_navigateur": False, "raison": "Hôte d'accès au navigateur indisponible"}
    ecrire(folder / "affichage_reel.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    verifier()
