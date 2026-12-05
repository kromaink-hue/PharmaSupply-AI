"""Passages, index persistant et métriques ; exemples artificiels limités aux tests."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from pharmasupply.pharmasentinel.evaluation_recherche import charger_annotations, evaluer_recherche
from pharmasupply.pharmasentinel.recherche import (
    CHAMPS_SOURCE,
    IndexRecherche,
    decouper_documents,
    ecrire_json,
    empreinte,
    tokenizer_bm25,
)
from pharmasupply.pharmasentinel.recherche_hybride import rechercher_hybride


class TokenizerTest:
    is_fast = True

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


def document_test():
    record = dict.fromkeys(CHAMPS_SOURCE)
    record.update(document_id="doc_fixture", format="pdf", titre="Document de test", organisme_source="ansm")
    record["pages_json"] = json.dumps([{"page": 1, "texte": "Un deux trois quatre cinq six sept huit neuf dix onze douze."},
                                      {"page": 2, "texte": "Treize quatorze quinze seize dix-sept."}])
    return pd.DataFrame([record])


def test_passages_stables_et_pages_sans_melange():
    corpus = document_test()
    a = decouper_documents(corpus, TokenizerTest(), 6, 2)
    b = decouper_documents(corpus, TokenizerTest(), 6, 2)
    pd.testing.assert_frame_equal(a, b)
    assert a.passage_id.is_unique and a.nombre_tokens.le(6).all()
    pages = {p["page"]: p["texte"] for p in json.loads(corpus.iloc[0].pages_json)}
    for row in a.itertuples():
        assert pages[row.page][row.char_start:row.char_end] == row.texte
        assert row.date_publication is None
    assert set(a.page) == {1, 2}
    assert a.loc[a.page.eq(1)].iloc[1].char_start < a.loc[a.page.eq(1)].iloc[0].char_end


def test_html_page_inconnue_et_paragraphes_preserves():
    record = document_test().iloc[0].to_dict()
    record.update(format="html", texte="Un deux trois quatre.\n\nCinq six sept huit neuf dix onze douze.")
    result = decouper_documents(pd.DataFrame([record]), TokenizerTest(), 8, 2)
    assert result.page.isna().all() and result.iloc[0].texte == "Un deux trois quatre."
    assert result.iloc[-1].texte.endswith("douze.")


@pytest.mark.parametrize('size,overlap', [(0, 0), (6, 6), (8, -1)])
def test_tailles_invalides(size, overlap):
    with pytest.raises(ValueError):
        decouper_documents(document_test(), TokenizerTest(), size, overlap)


def test_bm25_accents_elisions_et_dosages():
    assert tokenizer_bm25("L’amikacine, QUÉTIAPINE LP 50 mg et Covid-19") == [
        "amikacine", "quetiapine", "lp", "50", "mg", "et", "covid-19"]


class EncodeurTest:
    def encoder(self, texts, role):
        # Le passage attendu est volontairement au sixième rang dense.
        return np.tile(np.array([6., 5., 4., 3., 2., 1.]), (len(texts), 1))


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "index"
    path.mkdir()
    passages = pd.DataFrame({"passage_id": [f"p{i}" for i in range(6)],
        "document_id": [f"d{i}" for i in range(6)], "page": pd.array([None] * 6, dtype="Int64"),
        "char_start": [0] * 6, "char_end": [10] * 6,
        "texte": ["virus", "grippe", "meteo", "pollen", "bronchiolite", "amikacine"]})
    passages.to_parquet(path / "passages.parquet", index=False)
    np.save(path / "embeddings.npy", np.eye(6, dtype=np.float32), allow_pickle=False)
    ecrire_json(path / "bm25_tokens.json", [[t] for t in passages.texte])
    ecrire_json(path / "manifest.json", {"configuration": {"embedding_dimension": 6, "bm25_k1": 1.5, "bm25_b": .75},
        "contrat": {"corpus_sha256": "fixture"},
        "fichiers": {p.name: empreinte(p) for p in path.iterdir()}})
    return IndexRecherche(tmp_path, path, EncodeurTest())


def test_persistance_et_bm25_medicament(index):
    assert index.rechercher("amikacine", "bm25").iloc[0].passage_id == "p5"
    assert index.rechercher("motabsentduvocabulaire", "bm25").empty
    reloaded = IndexRecherche(index.root, index.dossier, EncodeurTest())
    pd.testing.assert_frame_equal(index.rechercher("amikacine"), reloaded.rechercher("amikacine"))


def test_index_corrompu_refuse(index):
    (index.dossier / "bm25_tokens.json").write_text('[]')
    with pytest.raises(ValueError, match="Index altéré"):
        IndexRecherche(index.root, index.dossier)


@pytest.mark.parametrize('query,method,k', [('', 'dense', 5), ('x', 'autre', 5), ('x', 'bm25', 0)])
def test_requetes_invalides(index, query, method, k):
    with pytest.raises(ValueError):
        index.rechercher(query, method, k)


def test_recall5_et_mrr_sur_classement_complet(index):
    questions = pd.DataFrame([{"question_id": "q1", "question": "amikacine", "categorie": "test"}])
    qrels = pd.DataFrame([{"question_id": "q1", "passage_id": "p5"}])
    metrics, details, top = evaluer_recherche(index, questions, qrels)
    dense = metrics.set_index('methode').loc['dense']
    assert dense['Recall@5'] == 0 and dense['Hit@5'] == 0
    assert dense['MRR'] == pytest.approx(1 / 6)
    assert metrics.set_index('methode').loc['bm25', 'MRR'] == 1
    assert len(details) == 3 and len(top.loc[top.methode.eq('dense')]) == 5
    assert metrics.set_index('methode').loc['hybride', 'MRR'] == 1
    assert metrics['Temps médian (ms)'].gt(0).all()


def test_rrf_rangs_et_non_scores_incomparables(index):
    fused = rechercher_hybride(index, 'amikacine', k=1, constante=60)
    assert fused.iloc[0].passage_id == 'p5'
    assert fused.iloc[0].score == pytest.approx(1 / 61 + 1 / 66)
    assert fused.iloc[0].methode == 'hybride'


def test_rrf_parametres_invalides(index):
    with pytest.raises(ValueError):
        rechercher_hybride(index, 'amikacine', constante=0)


def test_preuves_exactes_et_contrat_du_corpus(index, tmp_path):
    path = tmp_path / 'annotations.json'
    record = {"question_id": "q1", "question": "amikacine", "categorie": "test",
        "preuves": [{"document_id": "d5", "page": None, "start": 0, "end": 9, "quote": "amikacine"}]}
    ecrire_json(path, {"corpus_sha256": "fixture", "questions": [record]})
    _, qrels, _ = charger_annotations(tmp_path, index, path)
    assert qrels.passage_id.to_list() == ['p5']
    record['preuves'][0]['quote'] = 'texte inventé'
    ecrire_json(path, {"corpus_sha256": "fixture", "questions": [record]})
    with pytest.raises(ValueError, match="Extrait annoté différent"):
        charger_annotations(tmp_path, index, path)
