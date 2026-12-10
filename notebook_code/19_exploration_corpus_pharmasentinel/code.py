

# Corpus documentaire
## Objectif de PharmaSentinel AI

# Cellule 1
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(RACINE / "src"))
from pharmasupply.pharmasentinel.corpus import (
    inventorier_corpus, extraire_pdf, extraire_html, extraire_corpus, exporter_corpus,
)

# Lire les fichiers présents et rapprocher leurs empreintes des journaux existants.
inventaire = inventorier_corpus(RACINE)
sources = {"ansm": "ANSM", "sante_publique_france": "Santé publique France", "sentinelles": "Sentinelles"}

## Inventaire des sources

# Cellule 2
# Comparer les organismes et les formats réellement présents.
fichiers = inventaire.documents
repartition = pd.crosstab(fichiers.organisme_source, fichiers["format"]).reindex(columns=["pdf", "html"], fill_value=0)
repartition["Total"] = repartition.sum(axis=1)
display(repartition.rename(index=sources, columns={"pdf": "PDF", "html": "HTML"}).rename_axis("Organisme diffuseur"))

journal = inventaire.collecte
echecs_collecte = int(journal.statut.eq("echec").sum())
doublons_collecte = int(journal.statut.eq("doublon_sha256").sum())
absents_annonces = int((journal.statut.eq("telecharge") & ~journal.fichier_present).sum())
display(Markdown(
    f'**{len(fichiers)} fichiers présents** ; {echecs_collecte} échecs de téléchargement dans les journaux, '
    f'{doublons_collecte} doublon écarté lors de la collecte et {absents_annonces} fichier annoncé téléchargé mais absent. '
    f'Les {len(inventaire.candidats)} liens candidats ne sont pas comptés comme des documents manquants.'
))

## Extraction du contenu

# Cellule 3
# Extraire un PDF réel de Santé publique France.
choix_pdf = fichiers.loc[fichiers["format"].eq("pdf") & fichiers.organisme_source.eq("sante_publique_france")].iloc[0]
exemple_pdf = extraire_pdf(RACINE / choix_pdf.chemin_original)
extrait_pdf = exemple_pdf["texte"][:480].rsplit(" ", 1)[0]
display(Markdown(f'**PDF — {choix_pdf.titre_collecte}**\n\n> ' + extrait_pdf.replace("\n", "\n> ")))

# Extraire une actualité HTML réelle de l'ANSM.
choix_html = fichiers.loc[fichiers["format"].eq("html") & fichiers.organisme_source.eq("ansm")
    & fichiers.titre_collecte.fillna("").str.contains("quétiapine", case=False)].iloc[0]
exemple_html = extraire_html(RACINE / choix_html.chemin_original)
extrait_html = exemple_html["texte"][:480].rsplit(" ", 1)[0]
display(Markdown(f'**HTML — {exemple_html["titre_extrait"]}**\n\n> ' + extrait_html.replace("\n", "\n> ")))

# Cellule 4
# Appliquer l'extraction à tous les fichiers, en conservant les erreurs par document.
documents = extraire_corpus(RACINE, inventaire)

## Qualité et constitution du corpus

# Cellule 5
# Résumer la qualité sans afficher les longs journaux d'extraction.
qualite = pd.crosstab(documents.organisme_source, documents.statut_corpus).reindex(
    columns=["exploitable", "a_verifier", "non_extractible"], fill_value=0)
display(qualite.rename(index=sources, columns={"exploitable": "Exploitables", "a_verifier": "À vérifier", "non_extractible": "Non extractibles"})
    .rename_axis("Organisme diffuseur"))

nb_doublons = int(documents.doublon_exact.sum())
nb_dates = int(documents.date_publication.notna().sum())
display(Markdown(
    f'**{nb_doublons} doublon exact parmi les fichiers présents**. '
    f'**{nb_dates} dates de publication vérifiées** ; {len(documents) - nb_dates} restent inconnues. '
    'Ces absences sont conservées et ne sont pas déduites des noms de fichiers, des URL ou des dates de collecte.'
))

# Cellule 6
# Montrer une entrée exploitable par organisme, sans afficher les textes complets.
corpus = documents.loc[documents.statut_corpus.eq("exploitable") & ~documents.doublon_exact]
apercu = corpus.groupby("organisme_source", sort=False).head(1)[
    ["organisme_source", "titre", "date_publication", "nombre_mots", "document_id"]].copy()
apercu["organisme_source"] = apercu.organisme_source.map(sources)
apercu["titre"] = apercu.titre.str.slice(0, 75)
apercu["document_id"] = apercu.document_id.str.slice(0, 16)
display(apercu.rename(columns={"organisme_source": "Source", "titre": "Titre (extrait)",
    "date_publication": "Publication vérifiée", "nombre_mots": "Mots", "document_id": "ID (début)"})
    .reset_index(drop=True).fillna("Non vérifiée"))

# Cellule 7
# Séparer les textes exploitables, les documents à vérifier et les extractions échouées.
DOSSIER_SORTIE, MANIFESTE = exporter_corpus(RACINE, inventaire, documents)
display(Markdown(
    f'**Corpus Parquet/JSONL :** `{DOSSIER_SORTIE.relative_to(RACINE).as_posix()}`\n\n'
    f'**Manifeste :** `{MANIFESTE.relative_to(RACINE).as_posix()}`'
))

## Le corpus exploitable

# Cellule 8
# Visualiser les années de publication réellement vérifiées.
dates = documents.loc[documents.date_publication.notna()].copy()
dates["Année"] = pd.to_datetime(dates.date_publication).dt.year
couverture = pd.crosstab(dates["Année"], dates.organisme_source).rename(columns=sources)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
couverture.plot.bar(stacked=True, ax=ax, color=["#315A7D", "#4F846B", "#BA874D"], rot=0)
ax.set(title="Publications datées vérifiées dans le corpus local", xlabel="Année de publication", ylabel="Nombre de fichiers")
ax.grid(axis="y", alpha=.2)
ax.set_axisbelow(True)
ax.legend(title="Diffuseur", frameon=False)
plt.tight_layout()
plt.show()

# Cellule 9
# Résumer les résultats réellement obtenus et les limites de leur utilisation.
repartition_corpus = corpus.organisme_source.value_counts()
debut = dates.date_publication.min()
fin = dates.date_publication.max()
nb_verifier = int(documents.statut_corpus.eq("a_verifier").sum())
nb_non_extractibles = int(documents.statut_corpus.eq("non_extractible").sum())
display(Markdown(
    f'**{len(corpus)} textes uniques sont exploitables techniquement sur {len(documents)} fichiers** : '
    + ", ".join(f'{sources[source]} : {effectif}' for source, effectif in repartition_corpus.items()) + '. '
    f'Il reste **{nb_verifier} documents à vérifier** et **{nb_non_extractibles} extraction échouée**.\n\n'
    f'Les publications vérifiées vont du **{debut} au {fin}**, pour **{nb_dates} fichiers datés**. '
    'Les semaines sanitaires et les dates déclarées peuvent couvrir d’autres périodes ; elles restent distinctes des publications. '
    'Les documents ANSM incluent aussi des communications de fabricants hébergées par cet organisme : diffuseur et auteur ne sont pas synonymes.'
))
