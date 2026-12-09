"""Tests ciblés ; les stocks ci-dessous sont des fixtures, jamais des sorties modèle."""

import copy
import io
from unittest.mock import Mock, patch

import pytest

from pharmasupply.application.stocks_locaux import COLONNES, analyser, autorise, importer, oublier_session

CIP = "3400949497294"
CIP2 = "3400930000014"


def csv_stock(line=None):
    return ("cip13;nom;stock;ventes_30j;ventes_90j;delai_fournisseur_j;commandes_en_cours\n"
            + (line or f"{CIP};Fixture;10;60;90;7;100") + "\n").encode("utf-8-sig")


def reference():
    return {"medicaments": [{"cip13": CIP, "cis": "60002283", "atc3": "N02B", "nom": "Nom BDPM",
                               "preuve_atc": "https://base-donnees-publique.medicaments.gouv.fr/download/file/CIS_MITM.txt"}],
            "alertes": [{"cis": "60002283", "cip13": None, "statut": "tension", "url": "https://ansm.sante.fr/fixture"},
                        {"cis": "autre-cis", "cip13": None, "atc3": "N02B", "statut": "rupture_confirmee", "url": "https://ansm.sante.fr/autre"},
                        {"cis": "60002283", "cip13": CIP2, "statut": "rupture_confirmee", "url": "https://ansm.sante.fr/autre-presentation"},
                        {"cis": "60002283", "cip13": None, "statut": "rupture_confirmee", "url": "https://site-inconnu.example/"}]}


def test_csv_calculs_locaux_sans_ajustement_national_ni_commandes_anticipees():
    national = {"lignes": [{"atc3": "N02B", "evolutions": [{"horizon": 3, "variation_pct": 500}],
                             "previsions": [{"horizon": 3, "prevision_boites": 123}]}]}
    row = analyser(importer(csv_stock(), "stock.csv"), reference(), national)[0]
    assert row["consommation_journaliere"] == 2
    assert row["couverture_jours"] == 5  # ni commandes de 100, ni hausse nationale de 500 %
    assert row["stock_insuffisant"] is True and row["vigilance"] == "élevée"
    assert row["evolutions_nationales"][0]["variation_pct"] == 500
    assert len(row["alertes"]) == 1 and row["alertes"][0]["statut"] == "tension"
    assert row["nom_officiel"] == "Nom BDPM"


@pytest.mark.parametrize("sales30,sales90,lead,rate,coverage,insufficient", [
    ("", "90", "7", 1, 10, False), ("0", "90", "7", 0, None, None),
    ("", "", "7", None, None, None), ("60", "90", "", 2, 5, None),
    ("60", "90", "0", 2, 5, False), ("60", "90", "5", 2, 5, False),
])
def test_donnees_facultatives_et_zero(sales30, sales90, lead, rate, coverage, insufficient):
    imported = importer(csv_stock(f"{CIP};;10;{sales30};{sales90};{lead};"), "stock.csv")
    row = analyser(imported, {"medicaments": reference()["medicaments"]}, {})[0]
    assert row["consommation_journaliere"] == rate
    assert row["couverture_jours"] == coverage
    assert row["stock_insuffisant"] is insufficient
    assert row["commandes_en_cours"] is None and row["nom"] is None


@pytest.mark.parametrize("line", [
    "123;Fixture;10;60;90;7;", f"{CIP[:-1]}0;Fixture;10;60;90;7;",
    f"{CIP};Fixture;-1;60;90;7;", f"{CIP};Fixture;NaN;60;90;7;",
    f"{CIP};Fixture;10;inf;90;7;", f"{CIP};Fixture;;60;90;7;",
    f"{CIP};Fixture;10;60;90;-7;", f"{CIP};Fixture;10;60;90;7;-2",
    f"{CIP};Fixture;10;60;90;7;\n{CIP};Doublon;2;1;1;7;",
])
def test_rejets_atomiques(line):
    with pytest.raises(ValueError):
        importer(csv_stock(line), "stock.csv")


def test_entetes_francais_et_decimales():
    data = f"CIP13;Nom du médicament;Stock;Ventes sur 30 jours;Délai fournisseur\n{CIP};Fixture;10;15,0;2,5\n"
    row = importer(data.encode("cp1252"), "stock.csv")[0]
    assert row["ventes_30j"] == 15 and row["delai_fournisseur_j"] == 2.5


def test_identite_non_retrouvee_jamais_classee_par_nom():
    row = analyser(importer(csv_stock(), "stock.csv"), {}, {"lignes": [{"atc3": "N02B"}]})[0]
    assert row["atc3"] is None and row["vigilance"] == "élevée"  # stock local insuffisant seul
    assert row["alertes"] == [] and row["previsions_nationales"] == []


def test_import_excel_en_memoire_et_formules_refusees():
    from openpyxl import Workbook
    workbook = Workbook()
    workbook.active.append(["cip13", "stock", "ventes_30j"])
    workbook.active.append([int(CIP), 10, 60])
    stream = io.BytesIO()
    workbook.save(stream)
    assert importer(stream.getvalue(), "stock.xlsx")[0]["cip13"] == CIP
    workbook.active["B2"] = "=1+1"
    stream = io.BytesIO()
    workbook.save(stream)
    with pytest.raises(ValueError, match="formules"):
        importer(stream.getvalue(), "stock.xlsx")


def test_fichiers_inattendus_ou_excessifs_refuses():
    for content, name in [(b"bad", "stock.xlsm"), (b"bad", "stock.xlsx"),
                          (b"x" * (5 * 1024 * 1024 + 1), "stock.csv"),
                          (f"cip13;stock;stock\n{CIP};1;2\n".encode(), "stock.csv")]:
        with pytest.raises(ValueError):
            importer(content, name)


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
def test_colonnes_libres_ignorees_sans_changer_les_calculs(extension):
    headers = ["libre", "CIP13", "date_export", "stock", "ventes_30j",
               "delai_fournisseur_jours", "fournisseur", "notes", "libre", ""]
    values = ["fictif", CIP, "2026-12-05", 10, 60, 7, "fictif", "fictif", "autre", ""]
    if extension == "csv":
        data = (";".join(headers) + "\n" + ";".join(map(str, values)) + "\n").encode()
    else:
        from openpyxl import Workbook
        book = Workbook(); book.active.append(headers); book.active.append(values)
        buffer = io.BytesIO(); book.save(buffer); data = buffer.getvalue()
    imported = importer(data, "fictif." + extension)
    assert set(imported[0]) == set(COLONNES)
    assert not {"libre", "date_export", "fournisseur", "notes"} & set(imported[0])
    row = analyser(imported, reference(), {})[0]
    assert row["couverture_jours"] == 5 and row["stock_insuffisant"] is True
    assert "réapprovisionnement" in row["recommandations"][0]


def test_aucun_reseau_ni_disque_et_entrees_non_modifiees():
    ref = reference()
    snapshot = copy.deepcopy(ref)
    with patch("requests.request", side_effect=AssertionError("Réseau interdit")), \
         patch("builtins.open", side_effect=AssertionError("Disque interdit")):
        rows = importer(csv_stock(), "stock.csv")
        original = copy.deepcopy(rows)
        analyser(rows, ref, {})
    assert rows == original and ref == snapshot


def test_isolation_deux_sessions_et_effacement():
    first = {"officine_lignes": importer(csv_stock(), "stock.csv"), "officine_fichier_0": b"private", "navigation": "Smart Reorder"}
    second = {"officine_lignes": importer(csv_stock(f"{CIP};;200;60;;7;"), "stock.csv")}
    second_before = copy.deepcopy(second)
    first["officine_lignes"][0]["stock"] = 999
    oublier_session(first)
    assert second == second_before
    assert first == {"navigation": "Smart Reorder", "officine_generation": 1}


@pytest.mark.parametrize("deployment,url,optin,allowed", [
    ("", "http://api:8000", "1", True), ("", "http://localhost:8005", "1", True),
    ("public", "http://api:8000", "1", True), ("PUBLIC", "http://localhost", "1", True),
    ("", "https://api.example.org", "1", False), ("", "http://api:8000", "0", False),
])
def test_verrouillage_public_et_distant(monkeypatch, deployment, url, optin, allowed):
    monkeypatch.setenv("PHARMASUPPLY_DEPLOYMENT", deployment)
    monkeypatch.setenv("PHARMASUPPLY_API_URL", url)
    monkeypatch.setenv("PHARMASUPPLY_OFFICINE_LOCAL", optin)
    assert autorise() is allowed


def test_interface_publique_import_bloque_sans_confirmation(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PHARMASUPPLY_DEPLOYMENT", "public")
    monkeypatch.setenv("PHARMASUPPLY_OFFICINE_LOCAL", "1")
    page = AppTest.from_string("from app.officine import officine\nofficine()")
    page.run()
    assert not page.exception and len(page.get("file_uploader")) == 1
    assert page.get("file_uploader")[0].proto.disabled
    assert not page.dataframe
    assert page.checkbox(key="officine_confirmation").value is False


def test_vue_locale_deux_sessions_sans_envoi_inventaire(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.officine import _references_publiques
    monkeypatch.setenv("PHARMASUPPLY_OFFICINE_LOCAL", "1")
    monkeypatch.setenv("PHARMASUPPLY_API_URL", "http://api:8000")
    monkeypatch.delenv("PHARMASUPPLY_DEPLOYMENT", raising=False)
    _references_publiques.clear()
    script = '''
import streamlit as st
from io import BytesIO
from unittest.mock import patch, Mock
from app.officine import officine
from pharmasupply.application.stocks_locaux import COLONNES
quantity = st.session_state.get("fixture_stock", 10)
upload = BytesIO((";".join(COLONNES) + "\\n3400949497294;Fixture;" + str(quantity) + ";60;90;7;100\\n").encode())
upload.name = "fixture.csv"
api = Mock()
api.decision.return_value = {"lignes": []}
with patch("app.officine._references_publiques", return_value={"medicaments": [], "alertes": []}), patch("app.ui.runtime", return_value=api), patch("streamlit.file_uploader", return_value=None if st.session_state.get("officine_generation", 0) else upload):
    officine()
    st.session_state["fixture_api_calls"] = [str(c) for c in api.mock_calls]
'''
    first, second = AppTest.from_string(script), AppTest.from_string(script)
    second.session_state["fixture_stock"] = 200
    first.run()
    second.run()
    assert not first.exception and not second.exception
    assert first.session_state["officine_lignes"][0]["stock"] == 10
    assert second.session_state["officine_lignes"][0]["stock"] == 200
    assert first.session_state["fixture_api_calls"] == ["call.decision()"]
    first.button[0].click().run()
    assert "officine_lignes" not in first.session_state
    assert second.session_state["officine_lignes"][0]["stock"] == 200


def test_stockage_upload_streamlit_isole_par_session_et_nettoyable():
    from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
    from streamlit.runtime.uploaded_file_manager import UploadedFileRec
    manager = MemoryUploadedFileManager("/upload")
    manager.add_file("session-a", UploadedFileRec("id-a", "a.csv", "text/csv", b"stock prive a"))
    manager.add_file("session-b", UploadedFileRec("id-b", "b.csv", "text/csv", b"stock prive b"))
    assert manager.get_files("session-b", ["id-a"]) == []
    assert manager.get_files("session-a", ["id-b"]) == []
    manager.remove_session_files("session-a")
    assert manager.get_files("session-a", ["id-a"]) == []
    assert manager.get_files("session-b", ["id-b"])[0].data == b"stock prive b"


def test_excel_sans_ecriture_ni_reseau():
    from openpyxl import Workbook
    workbook = Workbook()
    workbook.active.append(["cip13", "stock"])
    workbook.active.append([CIP, 10])
    stream = io.BytesIO()
    workbook.save(stream)
    with patch("requests.request", side_effect=AssertionError("Réseau interdit")), \
         patch("builtins.open", side_effect=AssertionError("Disque interdit")):
        assert importer(stream.getvalue(), "stock.xlsx")[0]["stock"] == 10


def test_reference_export_et_api_lecture_seule(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from pharmasupply.application.api import create_app
    from pharmasupply.referentiels.cip13 import exporter
    folder = tmp_path / "source"
    folder.mkdir()
    (folder / "CIS_CIP_bdpm.txt").write_text("\t".join(["60002283", "4949729", "Boite", "Active", "Oui", "01/01/2026", CIP, "oui", "", "", "", "", ""]) + "\n", encoding="cp1252")
    exporter(tmp_path, folder, {"60002283": {"atc": "N02BE01", "preuve_atc": "https://base-donnees-publique.medicaments.gouv.fr/"}}, {"60002283": "Fixture officielle de test"}, [])
    monkeypatch.setenv("PHARMASUPPLY_API_KEY", "test-officine-cle")
    with TestClient(create_app(tmp_path, manager=Mock())) as client:
        assert client.get("/v1/referentiels/cip13").status_code == 401
        response = client.get("/v1/referentiels/cip13", headers={"X-API-Key": "test-officine-cle"})
        assert response.status_code == 200
        assert response.json()["medicaments"][0]["atc3"] == "N02B"
        assert client.post("/v1/referentiels/cip13", json={"stock": 123}).status_code == 405
