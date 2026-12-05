"""Scénarios synthétiques hors réseau ; aucune fixture ne vaut publication réelle."""

import hashlib
import re
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pharmasupply.pharmasentinel.collecteurs_publications import Candidat, normalize_url
from pharmasupply.pharmasentinel.veille import (
    CollecteurVeille,
    atomique,
    ecrire,
    extraire_document,
    lire,
    signature_contenu,
    synchroniser,
    verrou,
)


def html(texte="version initiale", navigation=""):
    return ("<html><head><title>Fixture de test</title></head><body><nav>" + navigation
            + "</nav><main><h1>Document de test</h1><p>Publié le 1 décembre 2026</p><p>"
            + ("Une information synthétique destinée uniquement aux tests de synchronisation. " * 9)
            + texte + "</p></main></body></html>").encode()


def candidat(suffix="initial"):
    return Candidat("ansm", "https://ansm.sante.fr/actualites/" + suffix, "html", "Test",
                    decouvert_depuis="https://ansm.sante.fr/actualites")


def meta(c, status=200):
    return {"url": c.url, "statut_http": status, "date_collecte": "2026-12-02T10:00:00+00:00",
            "etag": '"fixture"', "last_modified_http": "Wed, 02 Dec 2026 08:00:00 GMT"}


class CollecteurFictif:
    def __init__(self, documents, erreurs=None):
        self.documents = documents
        self.erreurs_decouverte = erreurs or []
        self.http = []
        self.doublons_liens = 0
        self.headers = []

    def decouvrir(self):
        return [c for c, _, _ in self.documents]

    def telecharger(self, url, taille, headers):
        self.headers.append(headers)
        for c, body, status in self.documents:
            if c.url == url:
                if isinstance(body, Exception):
                    raise body
                return body, meta(c, status)
        raise AssertionError(url)


def faux_index(root, precedent, corpus, destination, corpus_path):
    destination.mkdir()
    ecrire(destination / "fixture.json", {"documents": list(corpus.document_id)})
    return {"passages_ajoutes": len(corpus), "textes_encodes": len(corpus)}


@pytest.fixture
def projet(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    c = candidat()
    path = base / "initial.html"
    path.write_bytes(html())
    row = extraire_document(tmp_path, path, c, meta(c), hashlib.sha256(path.read_bytes()).hexdigest())
    assert row["statut_corpus"] == "exploitable"
    pd.DataFrame([row]).to_parquet(base / "inventaire_documents.parquet", index=False)
    pd.DataFrame([row]).to_parquet(base / "corpus_exploitable.parquet", index=False)
    ecrire(tmp_path / "base.json", {"dossier": "base"})
    ecrire(tmp_path / "config.json", {"base_corpus_pointer": "base.json", "base_index_path": "base_index",
        "pointer_path": "courant.json", "output_path": "runs", "raw_path": "raw"})
    return tmp_path


def sync(root, documents, **kwargs):
    return synchroniser(root, "config.json", collecteur=CollecteurFictif(documents),
                        index_builder=kwargs.get("index_builder", faux_index))


def test_premiere_collecte_doublons_et_seconde_idempotente(projet):
    a, b = candidat("nouveau"), candidat("alias")
    docs = [(a, html("nouvelle version"), 200), (b, html("nouvelle version"), 200),
            (candidat(), html(), 200), (candidat("erreur"), OSError("réseau indisponible"), 500)]
    first = sync(projet, docs)
    assert first["documents_ajoutes"] == 1 and first["doublons_evites"] == 2
    assert first["erreurs_documents"] == 1 and first["documents_actifs_apres"] == 2
    files = list((projet / "raw").rglob("*.html"))
    second = sync(projet, docs[:3])
    assert second["documents_ajoutes"] == second["documents_mis_a_jour"] == 0
    assert second["index"]["textes_encodes"] == 0
    assert second["doublons_evites"] == 3
    assert list((projet / "raw").rglob("*.html")) == files
    pointer = lire(projet / "courant.json")
    inventory = pd.read_parquet(projet / pointer["inventaire"])
    assert inventory.document_id.is_unique and len(inventory) == 2


def test_mise_a_jour_garde_les_versions_et_remplace_le_document_actif(projet):
    first = sync(projet, [(candidat(), html("texte corrigé"), 200)])
    pointer = lire(projet / "courant.json")
    all_docs = pd.read_parquet(projet / pointer["inventaire"])
    active = pd.read_parquet(projet / pointer["corpus"])
    assert first["documents_mis_a_jour"] == 1
    assert len(all_docs) == 2 and len(active) == 1
    assert all((projet / p).is_file() for p in all_docs.chemin_original)
    assert "texte corrigé" in active.iloc[0].texte
    assert sync(projet, [(candidat(), html("texte corrigé"), 200)])["documents_mis_a_jour"] == 0


def test_changement_navigation_html_ne_cree_pas_de_version_documentaire(projet):
    result = sync(projet, [(candidat(), html(navigation="Nouvelle navigation"), 200)])
    assert result["documents_mis_a_jour"] == result["documents_ajoutes"] == 0
    assert result["statuts"] == {"inchange_contenu": 1}


def test_304_utilise_les_validateurs_http_et_conserve_la_date(projet):
    sync(projet, [(candidat(), html(), 200)])
    collector = CollecteurFictif([(candidat(), b"", 304)])
    result = synchroniser(projet, "config.json", collecteur=collector, index_builder=faux_index)
    assert result["statuts"] == {"inchange_http": 1}
    assert collector.headers[0]["If-None-Match"] == '"fixture"'
    assert collector.headers[0]["If-Modified-Since"].startswith("Wed")
    pointer = lire(projet / "courant.json")
    assert pd.read_parquet(projet / pointer["inventaire"]).date_publication.item() == "2026-12-01"


def test_erreur_temporaire_retentee_et_pas_de_fausse_mise_a_jour(projet):
    c = candidat("temporaire")
    assert sync(projet, [(c, OSError("temporaire"), 500)])["erreurs_documents"] == 1
    assert sync(projet, [(c, html("nouveau contenu"), 200)])["documents_ajoutes"] == 1


def test_mise_a_jour_vers_un_contenu_deja_connu_n_est_pas_un_ajout(projet):
    sync(projet, [(candidat("autre"), html("contenu déjà connu"), 200)])
    result = sync(projet, [(candidat(), html("contenu déjà connu"), 200)])
    assert result["documents_mis_a_jour"] == 1 and result["documents_ajoutes"] == 0
    assert result["documents_actifs_apres"] == 1


def test_page_erreur_ou_texte_trop_court_ne_remplace_pas_une_version_valide(projet):
    short = ("<html><body><main><h1>Service unavailable</h1><p>" + "vide " * 90 + "</p></main></body></html>").encode()
    result = sync(projet, [(candidat(), short, 200)])
    assert result["extractions_a_verifier"] == 1
    assert result["documents_actifs_apres"] == 1 and result["documents_mis_a_jour"] == 0


def test_echec_index_ne_publie_pas_un_corpus_incomplet_et_reprise_possible(projet):
    sync(projet, [(candidat(), html(), 200)])
    previous = (projet / "courant.json").read_bytes()
    def fail(*args):
        raise RuntimeError("index interrompu")
    with pytest.raises(RuntimeError, match="interrompu"):
        sync(projet, [(candidat("nouveau"), html("nouveauté"), 200)], index_builder=fail)
    assert (projet / "courant.json").read_bytes() == previous
    assert not (projet / "courant.lock").exists()
    assert sync(projet, [(candidat("nouveau"), html("nouveauté"), 200)])["documents_ajoutes"] == 1


def test_verrou_et_publication_atomique(tmp_path):
    path = tmp_path / "veille.lock"
    with verrou(path), pytest.raises(RuntimeError, match="active"), verrou(path):
        pass
    assert not path.exists()
    atomique(tmp_path / "p.json", {"version": 1})
    atomique(tmp_path / "p.json", {"version": 2})
    assert lire(tmp_path / "p.json") == {"version": 2}


def test_signatures_dates_inconnues_et_url():
    assert signature_contenu({"texte": "Test", "date_publication": np.nan}) == signature_contenu({"texte": "Test"})
    assert normalize_url("https://ansm.sante.fr/actualites/test/?utm_source=x#titre") == "https://ansm.sante.fr/actualites/test"
    assert normalize_url("https://ansm.sante.fr.evil.test/a") == ""


def test_journal_dates_absentes_json_null(tmp_path):
    path = tmp_path / "journal.json"
    ecrire(path, [{"date_publication": np.nan, "date_collecte": "2026-12-02"}])
    assert lire(path)[0]["date_publication"] is None
    assert "NaN" not in path.read_text(encoding="utf-8")


def test_format_pdf_invalide_isole(projet):
    c = Candidat("sentinelles", "https://www.sentiweb.fr/document/1", "pdf", "Fixture invalide")
    result = sync(projet, [(c, b"<html>erreur</html>", 200)])
    assert result["erreurs_documents"] == 1 and result["documents_ajoutes"] == 0


def collecteur_http(tmp_path):
    return CollecteurVeille(tmp_path, {"pages_ansm": 1, "pages_spf": 1, "pause_seconds": 0,
                                      "timeout_seconds": 1, "retries": 0}, tmp_path)


def test_redirect_hors_domaine_refuse_avant_tout_second_appel(tmp_path):
    collector = collecteur_http(tmp_path)
    response = MagicMock()
    response.is_redirect = True
    response.headers = {"Location": "https://example.test/document"}
    response.__enter__.return_value = response
    collector.session = MagicMock()
    collector.session.get.return_value = response
    with pytest.raises(ValueError, match="Redirection"):
        collector._request("https://ansm.sante.fr/actualites/test", 1000)
    assert collector.session.get.call_count == 1


def test_liens_repetes_et_domaines_non_officiels_ecartes(tmp_path):
    collector = collecteur_http(tmp_path)
    collector.add("ansm", "https://ansm.sante.fr/actualites/test?utm_source=x", "html", "Test")
    collector.add("ansm", "https://ansm.sante.fr/actualites/test#titre", "html", "Test")
    collector.add("ansm", "https://example.test/document", "html", "Refus")
    assert len(collector.candidates["ansm"]) == 1 and collector.doublons_liens == 1


def test_aucun_lien_ne_signifie_pas_veille_reussie(tmp_path, monkeypatch):
    collector = collecteur_http(tmp_path)
    for name in ["discover_ansm", "discover_spf", "discover_sentinelles"]:
        monkeypatch.setattr(collector, name, lambda: None)
    assert collector.decouvrir() == []
    assert len(collector.erreurs_decouverte) == 3


def test_index_incremental_reutilise_vecteurs_et_tokens_et_garde_les_offsets(projet, monkeypatch):
    from pharmasupply.pharmasentinel import veille_index
    from pharmasupply.pharmasentinel.recherche import (
        IndexRecherche,
        decouper_documents,
        empreinte,
        texte_indexe,
        tokenizer_bm25,
    )

    class Tokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}

    class Encoder:
        calls: ClassVar[list] = []

        def __init__(self, *args):
            pass

        def charger_tokenizer(self):
            return Tokenizer()

        def encoder(self, texts, role):
            self.calls.extend(texts)
            return np.tile(np.array([0, 1, 0, 0], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(veille_index, "EncodeurCPU", Encoder)
    corpus = pd.read_parquet(projet / "base/corpus_exploitable.parquet")
    base = projet / "base_index"
    base.mkdir()
    config = {"corpus_path": "base/corpus_exploitable.parquet", "chunk_tokens": 256,
              "overlap_tokens": 48, "embedding_dimension": 4, "bm25_k1": 1.5, "bm25_b": .75}
    passages = decouper_documents(corpus, Tokenizer())
    passages.to_parquet(base / "passages.parquet", index=False)
    original = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (len(passages), 1))
    np.save(base / "embeddings.npy", original)
    tokens = [tokenizer_bm25(texte_indexe(r)) for r in passages.to_dict("records")]
    ecrire(base / "bm25_tokens.json", tokens)
    ecrire(base / "manifest.json", {"configuration": config,
           "fichiers": {p.name: empreinte(p) for p in base.iterdir()}})
    before_hash = empreinte(base / "embeddings.npy")
    result = sync(projet, [(candidat("nouveau"), html("nouveauté indexée"), 200)],
                  index_builder=veille_index.actualiser_index)
    pointer = lire(projet / "courant.json")
    index = IndexRecherche(projet, projet / pointer["index"], encoder=Encoder())
    assert result["index"]["embeddings_reutilises"] == len(passages)
    assert result["index"]["passages_ajoutes"] > 0
    assert result["index"]["textes_encodes"] == len(Encoder.calls)
    assert np.array_equal(index.vecteurs[:len(original)], original)
    assert lire(index.dossier / "bm25_tokens.json")[:len(tokens)] == tokens
    assert empreinte(base / "embeddings.npy") == before_hash
    assert index.passages.passage_id.is_unique
    ranking = index.rechercher("document", "dense", vecteur_question=np.array([0, 1, 0, 0]))
    assert ranking.iloc[0].document_id not in set(passages.document_id)
    current = pd.read_parquet(projet / pointer["corpus"]).set_index("document_id")
    for row in index.passages.itertuples():
        assert current.loc[row.document_id].texte[row.char_start:row.char_end] == row.texte
