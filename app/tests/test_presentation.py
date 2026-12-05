"""Contrôles de lecture des données d'affichage ; aucun modèle simulé."""

import json

import pandas as pd

from app.presentation import dernier_job_enregistre, mois, nombre, tendance


def test_comparaison_annuelle_ne_confond_pas_derniere_observation_et_mois_comparable():
    history = pd.DataFrame({"atc3": ["R06A", "R06A"], "periode": ["2025-07-01", "2026-03-01"], "nombre_boites": [100, 500]})
    result = tendance(120, history, "R06A", "2026-07")
    assert result["sens"] == "hausse"
    assert round(result["variation"]) == 20
    assert result["reference"] == "2025-07"
    assert tendance(120, history, "R06A", "2026-09")["variation"] is None


def test_pas_de_tendance_inventee_si_zero_ou_absence():
    history = pd.DataFrame({"atc3": ["R06A"], "periode": ["2025-07-01"], "nombre_boites": [0]})
    assert tendance(50, history, "R06A", "2026-07")["sens"] == "inconnu"
    history.loc[0, "nombre_boites"] = float("nan")
    assert tendance(50, history, "R06A", "2026-07")["variation"] is None


def test_formats_francais_sans_imputer_absence():
    assert mois("2026-12") == "décembre 2026"
    assert nombre(1234567) == "1\u202f234\u202f567"
    assert nombre(None) == "Non disponible"


def test_dernier_resultat_existant_compatible_avec_les_trois_horizons(tmp_path):
    def save(job_id, creation, classes, horizons):
        path = tmp_path / "data/processed/application24/jobs" / job_id
        path.mkdir(parents=True)
        (path / "job.json").write_text(json.dumps({"id": job_id, "creation": creation, "service": "demand",
            "statut": "termine", "resultat": {"repli": False},
            "parametres": {"origine": "2026-06", "classes": classes, "horizons": horizons}}))
    save("ancien", "2026-12-01", ["R06A"], [1, 3, 6])
    save("recent", "2026-12-03", ["R06A", "J01C"], [1, 3, 6])
    save("incomplet", "2026-12-04", ["R06A"], [1])
    assert dernier_job_enregistre(tmp_path, ["R06A"], "2026-06") == "recent"
    assert dernier_job_enregistre(tmp_path, ["A02B"], "2026-06") is None
