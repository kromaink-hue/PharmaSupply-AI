"""Tests hors ligne : fixtures artificielles exclusivement dans les tests."""

import shutil
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from pharmasupply.ingestion.medicam import CLASSES, consolidate, parse_workbook, sha256


def workbook(path, value=12, month="2020-01", offset=3, sheet="2020_atc3_total"):
    book = Workbook()
    ws = book.active
    ws.title = sheet
    for _ in range(offset):
        ws.append(["Titre"])
    ws.append(
        [
            "Code ATC3",
            "Libelle ATC3",
            "Nombre de boites remboursees " + month,
            "Montant rembourse " + month,
        ]
    )
    for code in CLASSES:
        ws.append([code, code, value, 999999])
    ws.append(["R06AA", "autre niveau", 12345, 999999])
    extra = book.create_sheet("2020_atc3_100%")
    extra.append(["ne pas lire"])
    book.save(path)
    return path


def test_header_and_measure(tmp_path):
    path = workbook(tmp_path / "test.xlsx", offset=9)
    frame, info = parse_workbook(path)
    assert len(frame) == 16
    assert set(frame.nombre_boites) == {12}
    assert info["header_row"] == 10
    assert set(frame.atc3) == set(CLASSES)


@pytest.mark.parametrize("value", [None, -1, 1.5, "secret", True])
def test_invalid_volume(tmp_path, value):
    with pytest.raises(ValueError, match="Volume invalide"):
        parse_workbook(workbook(tmp_path / "bad.xlsx", value=value))


def test_wrong_level(tmp_path):
    with pytest.raises(ValueError, match="Feuille ATC3"):
        parse_workbook(workbook(tmp_path / "bad.xlsx", sheet="2020_atc4_total"))


def test_invalid_month(tmp_path):
    with pytest.raises(ValueError, match="Mesure mensuelle"):
        parse_workbook(workbook(tmp_path / "bad.xlsx", month="2020-13"))


def test_recursive_duplicates_and_integrity(tmp_path):
    folder = tmp_path / "nested"
    folder.mkdir()
    a = workbook(folder / "a.xlsx")
    shutil.copyfile(a, tmp_path / "copy.xlsx")
    before = sha256(a)
    frame, evidence, report = consolidate(tmp_path)
    assert len(frame) == 16 and len(evidence) == 32
    assert report["unique_hashes"] == 1
    assert len(report["duplicate_decisions"]) == 16
    assert frame.available_at.isna().all()
    assert set(frame.available_at_quality) == {"unknown"}
    assert sha256(a) == before


def test_conflicting_revision(tmp_path):
    workbook(tmp_path / "a.xlsx", value=12)
    workbook(tmp_path / "b.xlsx", value=13)
    with pytest.raises(ValueError, match="contradictoire"):
        consolidate(tmp_path)


def test_missing_month_report_without_imputation(tmp_path):
    workbook(tmp_path / "a.xlsx", month="2020-01")
    workbook(tmp_path / "b.xlsx", month="2020-03")
    frame, _, report = consolidate(tmp_path)
    assert len(frame) == 32
    assert all(c["missing_months"] == ["2020-02"] for c in report["coverage"])


def test_real_sources_reproducible():
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/raw/medicam"
    if not raw.exists():
        pytest.skip("Sources locales non distribuees")
    protected = [root / "Projet.ipynb", *root.glob("notebooks/*.ipynb")]
    before = {p: sha256(p) for p in protected}
    one, _, report = consolidate(raw)
    two, _, _ = consolidate(raw)
    pd.testing.assert_frame_equal(
        one.drop(columns="retrieved_at"), two.drop(columns="retrieved_at")
    )
    assert len(one) == 2800
    assert report["months"] == 175 and report["files"] == 30
    assert all(c["months"] == 175 and not c["missing_months"] for c in report["coverage"])
    assert not one.duplicated(["mois", "atc3"]).any()
    assert (
        one.loc[(one.atc3 == "A02B") & (one.mois == "2012-01"), "nombre_boites"].item() == 6993211
    )
    assert {p: sha256(p) for p in protected} == before


def test_export_roundtrip_and_non_overwrite(tmp_path):
    import sqlite3

    from pharmasupply.ingestion.medicam import run

    raw = tmp_path / "data/raw/medicam"
    raw.mkdir(parents=True)
    source = workbook(raw / "source.xlsx")
    before = sha256(source)
    first = Path(run(tmp_path)["output"])
    second = Path(run(tmp_path)["output"])
    assert first != second and first.exists() and second.exists()
    one = pd.read_parquet(first / "medicam_atc3.parquet")
    two = pd.read_parquet(second / "medicam_atc3.parquet")
    pd.testing.assert_frame_equal(
        one.drop(columns="retrieved_at"), two.drop(columns="retrieved_at")
    )
    assert len(pd.read_csv(first / "medicam_atc3.csv")) == 16
    assert len(pd.read_parquet(first / "source_observations.parquet")) == 16
    assert (first / "quality.json").exists()
    assert sha256(source) == before
    with sqlite3.connect(tmp_path / "data/metadata/pharmasupply.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM medicam_runs").fetchone()[0] == 2


def test_repeated_class_is_rejected(tmp_path):
    from openpyxl import load_workbook

    path = workbook(tmp_path / "repeat.xlsx")
    book = load_workbook(path)
    book.worksheets[0].append([CLASSES[0], "double", 12, 50])
    book.save(path)
    book.close()
    with pytest.raises(ValueError, match="couples"):
        parse_workbook(path)


def test_unsupported_xls_is_explicit(tmp_path):
    path = tmp_path / "legacy.xls"
    path.write_bytes(b"unsupported test fixture")
    with pytest.raises(ValueError, match="adaptateur requis"):
        consolidate(tmp_path)
