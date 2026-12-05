"""Vérifications hors ligne de l'extraction et de la provenance documentaire."""

import json
from pathlib import Path

import pandas as pd
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from pharmasupply.pharmasentinel.corpus import (
    empreinte,
    exporter_corpus,
    extraire_corpus,
    extraire_html,
    extraire_pdf,
    inventorier_corpus,
    lire_date,
    nettoyer_texte,
)


def pdf_texte(path, text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'):
        DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(('BT /F1 12 Tf 30 700 Td (' + text + ') Tj ET').encode('ascii'))
    page[NameObject('/Contents')] = writer._add_object(stream)
    with path.open('wb') as output:
        writer.write(output)


@pytest.mark.parametrize('raw,expected', [('Publié le 5 août 2025', '2025-08-05'),
    ('21.10.2026', '2026-10-21'), ('2026-11-04T12:00:00+0100', '2026-11-04'),
    ('05/08/2025 – mise à jour 2026-07-20', '2025-08-05'),
    ('31/02/2026', None), ('fichier_2026_11.pdf', None)])
def test_dates_explicites_uniquement(raw, expected):
    assert lire_date(raw) == expected


def test_nettoyage_preserve_chiffres_et_paragraphes():
    text = nettoyer_texte('Taux\xa0: 3,5 %\n\nActivit´e de la grippe ; 100 000 hab.\nﬁn\x00')
    assert text == 'Taux : 3,5 %\n\nActivité de la grippe ; 100 000 hab.\nfin'


def test_html_ansm_dates_de_la_page_et_pas_des_liens(tmp_path):
    path = tmp_path / 'a.html'
    path.write_text('''<html><title>Document</title><nav>MENU</nav>
        <div class="news-card-excerpt"><div class="nce-date">PUBLIÉ LE 05/08/2025 - MIS À JOUR LE 20/07/2026</div>
        <h1>Document sanitaire</h1></div><div class="wysiwyg-content"><p>Une <strong>information</strong> vérifiable.</p>
        <p>Taux : 3,5 %.</p></div><div class="article-relation">PUBLIÉ LE 01/01/2020</div>
        <footer>PIED DE PAGE</footer></html>''', encoding='utf-8')
    result = extraire_html(path)
    assert result['dates']['publication']['date'] == '2025-08-05'
    assert result['dates']['modification']['date'] == '2026-07-20'
    assert 'Une information vérifiable.' in result['texte'] and 'Taux : 3,5 %.' in result['texte']
    assert all(w not in result['texte'] for w in ['MENU', 'PIED DE PAGE', '01/01/2020'])


def test_html_spf_exclut_navigation_et_actualites_associees(tmp_path):
    path = tmp_path / 'a.html'
    path.write_text('''<h1>Bulletin</h1><div class="node-full__header__content">
        <time datetime="2026-10-21">Publié le 21 octobre 2026</time></div>
        <div class="node-full__content"><p>Points clés : information sanitaire.</p>
        <div class="article__last-news">PUBLICITE</div></div>''', encoding='utf-8')
    result = extraire_html(path)
    assert result['dates']['publication']['date'] == '2026-10-21'
    assert 'PUBLICITE' not in result['texte']


def test_html_erreur_rejetee(tmp_path):
    path = tmp_path / 'a.html'
    path.write_text('<h1>404 Not Found</h1><p>Erreur</p>')
    with pytest.raises(ValueError, match="Page d'erreur"):
        extraire_html(path)


def test_html_index_reste_hors_du_corpus_principal(tmp_path):
    path = tmp_path / 'index.html'
    path.write_text('<main><h1>Bulletins hebdomadaires du réseau Sentinelles</h1>'
                    '<p>Rechercher un bulletin plus ancien</p></main>', encoding='utf-8')
    assert 'page_index_documentaire' in extraire_html(path)['flags']


def test_pdf_numerique_et_date_explicitement_libellee(tmp_path):
    path = tmp_path / 'document_2010_01_01.pdf'
    pdf_texte(path, 'Date de publication : 21.10.2026. Bulletin de surveillance sanitaire national.')
    before = empreinte(path)
    result = extraire_pdf(path)
    assert result['dates']['publication']['date'] == '2026-10-21'
    assert result['nb_pages'] == 1 and result['pages_sans_texte'] == []
    assert empreinte(path) == before


def test_pdf_vide_signale_sans_ocr_et_faux_pdf_rejete(tmp_path):
    path = tmp_path / 'vide.pdf'
    writer = PdfWriter()
    writer.add_blank_page(width=600, height=800)
    with path.open('wb') as stream:
        writer.write(stream)
    result = extraire_pdf(path)
    assert result['texte'] == '' and result['pages_sans_texte'] == [1]
    fake = tmp_path / 'faux.pdf'
    fake.write_text('<html><h1>Erreur</h1></html>')
    with pytest.raises(ValueError, match="n'est pas un PDF"):
        extraire_pdf(fake)


def test_pdf_date_du_cartouche_et_pas_date_bibliographique(tmp_path):
    path = tmp_path / 'bulletin.pdf'
    pdf_texte(path, 'Bibliographie : Date de publication : 16 avril 2025. '
              'Pour nous citer : Bulletin actuel. Date de publication : 15 avril 2026.')
    result = extraire_pdf(path)
    assert result['dates']['publication']['date'] == '2026-04-15'
    assert 'cartouche de citation' in result['dates']['publication']['preuve']


def test_corpus_doublons_erreurs_dates_et_exports(tmp_path):
    raw = tmp_path / 'data/raw/pharmasentinel/ansm'
    raw.mkdir(parents=True)
    meta = tmp_path / 'data/metadata'
    meta.mkdir()
    text = 'Une information sanitaire vérifiable avec des chiffres inchangés et une source officielle. ' * 8
    a = raw / 'document_2026_11_01.html'
    a.write_text('<main><h1>Information</h1><p>' + text + '</p></main>', encoding='utf-8')
    b = raw / 'copie.html'
    b.write_bytes(a.read_bytes())
    error = raw / 'erreur.pdf'
    error.write_bytes(b'pas un PDF')
    rows = [{'organisme': 'ansm', 'chemin_local': p.relative_to(tmp_path).as_posix(), 'sha256': empreinte(p),
        'titre': 'Information', 'url': 'https://ansm.sante.fr/actualites/information',
        'date_publication': '2026-11-01', 'periode_reference': '', 'statut': 'telecharge',
        'date_collecte_utc': '2026-11-08T12:00:00Z'} for p in [a, b, error]]
    pd.DataFrame(rows).to_csv(meta / 'pharmasentinel_collecte_v2.csv', index=False)
    inventory = inventorier_corpus(tmp_path)
    documents = extraire_corpus(tmp_path, inventory)
    assert len(documents) == 3 and documents.doublon_exact.sum() == 1
    assert documents.date_publication.isna().all()  # Le nom et la collecte ne prouvent rien.
    assert documents.statut_corpus.value_counts().to_dict() == {'exploitable': 2, 'non_extractible': 1}
    destination, manifest_path = exporter_corpus(tmp_path, inventory, documents)
    corpus = pd.read_parquet(destination / 'corpus_exploitable.parquet')
    assert len(corpus) == 1 and corpus.date_collecte.notna().all()
    assert Path(tmp_path / corpus.iloc[0].chemin_original).is_file()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert all(empreinte(destination / p) == h for p, h in manifest['fichiers'].items())
    assert not manifest['regles']['ocr_execute'] and not manifest['regles']['telechargement_execute']
    assert len(list(raw.iterdir())) == 3
    pointer = json.loads((meta / 'pharmasentinel_corpus19_export_courant.json').read_text(encoding='utf-8'))
    assert (tmp_path / pointer['dossier']).resolve() == destination.resolve()
    assert inventorier_corpus(tmp_path).empreintes_sources == inventory.empreintes_sources
