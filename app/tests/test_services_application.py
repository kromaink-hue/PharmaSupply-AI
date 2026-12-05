"""Tests ciblés d'intégration locale ; les exemples synthétiques restent hors des résultats réels."""

import json
import os
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pandas as pd
import psutil
import pytest

from pharmasupply.application import jobs, services, worker
from pharmasupply.application.jobs import JobManager, ecrire, lire, verrou_processus

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def manager(tmp_path, monkeypatch):
    config = lire(ROOT / "app/config.json")
    config.update(python_demand="python.exe", python_sentinel="python.exe")
    ecrire(tmp_path / "app/config.json", config)
    (tmp_path / "python.exe").write_bytes(b"fixture uniquement")
    monkeypatch.setattr(jobs.subprocess, "Popen", Mock(return_value=Mock(pid=os.getpid())))
    return JobManager(tmp_path)


def test_soumissions_dedoublonnees_pendant_execution(manager):
    a = manager.submit("demand", {"classes": ["R06A"]})
    assert manager.submit("demand", {"classes": ["R06A"]}) == a
    assert manager.submit("demand", {"classes": ["J01C"]}) != a
    v = manager.submit("veille", {"declencheur": "ouverture"})
    assert manager.submit("veille", {"declencheur": "quotidien"}) == v


def test_environnement_absent_erreur_visible(manager):
    (manager.root / "python.exe").unlink()
    job = manager.read(manager.submit("demand", {}))
    assert job["statut"] == "echec" and "absent" in job["erreur"]


def test_processus_interrompu_ne_reste_pas_en_cours(manager):
    job_id = manager.submit("demand", {})
    ecrire(manager._path(job_id) / "processus.json", {"pid": 999999999, "creation_processus": 0})
    assert manager.read(job_id)["statut"] == "echec"


@pytest.mark.parametrize("job_id", ["../secret", "x" * 32, "a" * 31])
def test_chemin_tache_refuse(manager, job_id):
    with pytest.raises(ValueError, match="invalide"):
        manager.read(job_id)


def test_horaire_730_et_une_seule_fois_par_jour(manager, monkeypatch):
    submit = Mock(return_value="a" * 32)
    monkeypatch.setattr(manager, "submit", submit)
    tz = ZoneInfo("Europe/Paris")
    assert manager.ensure_daily(datetime(2026, 12, 2, 7, 29, tzinfo=tz)) is None
    assert manager.ensure_daily(datetime(2026, 12, 2, 7, 30, tzinfo=tz)) == "a" * 32
    assert manager.ensure_daily(datetime(2026, 12, 2, 12, 0, tzinfo=tz)) is None
    assert manager.ensure_daily(datetime(2026, 12, 3, 7, 30, tzinfo=tz)) == "a" * 32
    assert submit.call_count == 2


def test_verrou_calcul_exclusif_et_liberation(tmp_path):
    path = tmp_path / "calcul.lock"
    with verrou_processus(path):
        with pytest.raises(TimeoutError):
            with verrou_processus(path, timeout=.01):
                pass
    with verrou_processus(path, timeout=.01):
        assert path.is_file()


def test_erreur_worker_est_persistante(manager, monkeypatch):
    def failure(*args):
        raise RuntimeError("Panne synthétique de test")
    monkeypatch.setattr(services, "prevoir", failure)
    job_id = manager.submit("demand", {})
    result = worker.executer(manager.root, job_id)
    assert result["statut"] == "echec" and "Panne synthétique" in result["erreur"]
    assert (manager._path(job_id) / "erreur.log").is_file()


def test_catalogue_reutilise_les_limites_du_moteur():
    all_h = services.demand_catalogue(ROOT, ["R06A"], [1, 3, 6])
    h1 = services.demand_catalogue(ROOT, ["R06A"], [1])
    assert all_h["origine_max"] == "2026-06"
    assert h1["origine_max"] == "2026-10"
    assert "LoRA" in all_h["modele"]


def test_publication_inconnue_ne_devient_pas_date_de_collecte(tmp_path):
    cols = ["document_id", "organisme_source", "titre", "date_publication", "date_modification",
            "date_collecte", "periode_reference", "url_officielle", "chemin_original", "format"]
    row = dict.fromkeys(cols)
    row.update(document_id="test", titre="Fixture", organisme_source="sentinelles", date_collecte="2026-12-02")
    pd.DataFrame([row]).to_parquet(tmp_path / "corpus.parquet", index=False)
    result = services.publications(tmp_path, "corpus.parquet")
    assert result.date_publication.isna().all()
    assert result.date_collecte.item() == "2026-12-02"


def test_lecture_json_windows_bom(tmp_path):
    path = tmp_path / "windows.json"
    path.write_text(json.dumps({"statut": "actif"}), encoding="utf-8-sig")
    assert lire(path)["statut"] == "actif"


def test_demande_invalide_sans_lancement_modele(manager):
    with pytest.raises(ValueError, match="Service"):
        manager.submit("entrainement", {})


def test_question_vide_refusee_avant_recherche(tmp_path):
    with pytest.raises(ValueError, match="600"):
        services.repondre(ROOT, {"question": " "}, tmp_path)


def test_corpus_veille_utilise_et_sources_officielles():
    pointer = services.corpus_courant(ROOT)
    assert "veille23" in pointer["corpus"] and "veille23" in pointer["index"]
    table = services.publications(ROOT)
    assert table.document_id.is_unique
    assert set(table.organisme_source) == {"ansm", "sante_publique_france", "sentinelles"}
