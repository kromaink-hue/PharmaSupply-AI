

# Veille sanitaire

# Cellule 1
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(RACINE / "src"))

from pharmasupply.pharmasentinel.veille import ecrire, lire, synchroniser
from pharmasupply.pharmasentinel.recherche import IndexRecherche
from pharmasupply.pharmasentinel.recherche_v2 import rechercher_v2

configuration = lire(RACINE / "config/pharmasentinel/veille23.json")
pd.set_option("display.max_colwidth", 100)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

## Corpus et index existants

# Cellule 2
base_corpus = lire(RACINE / configuration["base_corpus_pointer"])
corpus_initial = pd.read_parquet(RACINE / base_corpus["dossier"] / "corpus_exploitable.parquet")
sources = pd.DataFrame([
    {"Source": "ANSM", "Entrée officielle": "https://ansm.sante.fr/actualites/",
     "Périmètre": f'{configuration["pages_ansm"]} pages, disponibilité des produits de santé'},
    {"Source": "Santé publique France", "Entrée officielle": "https://www.santepubliquefrance.fr/recherche",
     "Périmètre": ", ".join(configuration["spf_queries"])},
    {"Source": "Réseau Sentinelles", "Entrée officielle": "https://www.sentiweb.fr/france/fr/?page=bulletin",
     "Périmètre": "Bulletin courant et calendrier de l'année"},
])
display(sources)
display(corpus_initial.groupby("organisme_source").size().rename("Documents au départ").to_frame())

## Découverte des publications

# Cellule 3
repere = RACINE / "reports/veille23/demonstration.json"
if repere.exists():
    demonstration = lire(repere)
    premiere = lire(RACINE / demonstration["premier_dossier"] / "bilan.json")
else:
    premiere = synchroniser(RACINE)
    demonstration = {"premier_dossier": premiere["dossier"]}
    ecrire(repere, demonstration)

DOSSIER = RACINE / premiere["dossier"]
candidats = pd.DataFrame(lire(DOSSIER / "candidats.json"))
journal = pd.DataFrame(lire(DOSSIER / "journal.json"))
documents = pd.read_parquet(DOSSIER / "inventaire_documents.parquet")
display(Markdown(f'Passage réel terminé le **{premiere["date_fin_utc"]}** (UTC).'))
display(candidats.groupby("organisme").size().rename("Liens uniques trouvés").to_frame())
display(candidats[["organisme", "titre", "url", "decouvert_depuis"]].head(8))

## Nouveautés, versions et doublons

# Cellule 4
libelles = {
    "ajoute": "Document ajouté", "mis_a_jour": "Document mis à jour",
    "inchange_http": "Inchangé : HTTP 304", "inchange_sha256": "Inchangé : fichier identique",
    "inchange_contenu": "Inchangé : contenu identique", "doublon_exact": "Doublon exact d'un autre lien",
    "doublon_contenu": "Doublon du contenu extrait", "erreur": "Erreur de récupération",
    "extraction_a_verifier": "Extraction à vérifier",
}
statuts = journal.statut.value_counts().rename_axis("Statut").rename("Documents ou liens").to_frame()
statuts.index = statuts.index.map(lambda x: libelles.get(x, x))
display(statuts)
display(Markdown(
    f'Le premier passage ajoute **{premiere["documents_ajoutes"]} documents**, '
    f'détecte **{premiere["documents_mis_a_jour"]} mises à jour** et évite '
    f'**{premiere["doublons_evites"]} réinsertions** de contenus inchangés ou déjà connus. '
    f'La découverte a aussi écarté **{premiere["doublons_liens_decouverte"]} occurrences répétées de liens. '
    'Ces deux compteurs portent sur des étapes différentes et ne doivent pas être additionnés.'
))

## Téléchargement, extraction et provenance

# Cellule 5
ids_nouveaux = set(journal.loc[journal.statut.isin(["ajoute", "mis_a_jour"]), "document_id"])
nouveaux = documents.loc[documents.document_id.isin(ids_nouveaux)].copy()
nouveaux = nouveaux.sort_values("date_publication", ascending=False, na_position="last")
display(nouveaux[["organisme_source", "titre", "date_publication", "date_modification",
                  "periode_reference", "date_collecte", "url_officielle"]].head(10))

if len(nouveaux):
    exemple_document = nouveaux.iloc[0]
    display(Markdown(f'**Extrait réellement obtenu — {exemple_document.titre}**'))
    print(exemple_document.texte[:900])
    display(nouveaux[["document_id", "sha256_original", "chemin_original", "statut_corpus"]].head(3))

## Erreurs et continuité de service

# Cellule 6
problemes = journal.loc[journal.statut.isin(["erreur", "extraction_a_verifier"])].copy()
colonnes = [c for c in ["organisme", "titre", "url", "statut", "erreur", "qualite"] if c in problemes]
display(problemes[colonnes])
display(pd.DataFrame(lire(DOSSIER / "erreurs_decouverte.json")))
display(Markdown(
    f'**{premiere["erreurs_documents"]} erreurs de récupération**, '
    f'**{premiere["extractions_a_verifier"]} extractions à vérifier** et '
    f'**{premiere["erreurs_decouverte"]} erreurs de découverte** sont enregistrées.'
))

# Cellule 7
# Lire le bilan par source, puis visualiser le devenir des liens uniques.
bilan_sources = pd.DataFrame.from_dict(premiere["par_source"], orient="index")
bilan_sources.index = bilan_sources.index.map({
    "ansm": "ANSM", "sante_publique_france": "Santé publique France", "sentinelles": "Réseau Sentinelles",
})
display(bilan_sources.rename_axis("Source"))
categories = ["ajoutes", "mis_a_jour", "inchanges_ou_doublons", "erreurs_ou_a_verifier"]
ax = bilan_sources[categories].rename(columns={
    "ajoutes": "Ajoutés", "mis_a_jour": "Mis à jour",
    "inchanges_ou_doublons": "Inchangés ou doublons", "erreurs_ou_a_verifier": "Erreurs ou à vérifier",
}).plot.barh(stacked=True, figsize=(10, 3.8), color=["#4F846B", "#315A7D", "#A2A8AD", "#BA874D"])
ax.set(xlabel="Liens uniques traités", ylabel="", title="Premier passage : devenir des publications trouvées")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False)
plt.tight_layout()
plt.show()

## Actualisation incrémentale des index

# Cellule 8
display(pd.Series(premiere["index"], name="Premier passage").to_frame())
display(pd.DataFrame({
    "État": ["Avant la veille", "Après le premier passage"],
    "Documents actifs": [premiere["documents_actifs_avant"], premiere["documents_actifs_apres"]],
}))

## Idempotence de la veille

# Cellule 9
seconde = synchroniser(RACINE)
demonstration["second_dossier"] = seconde["dossier"]
ecrire(repere, demonstration)
display(pd.DataFrame([
    {"Passage": "Premier", "Publications trouvées": premiere["publications_trouvees"],
     "Ajouts": premiere["documents_ajoutes"], "Mises à jour": premiere["documents_mis_a_jour"],
     "Réinsertions évitées": premiere["doublons_evites"],
     "Documents actifs": premiere["documents_actifs_apres"], "Textes encodés": premiere["index"]["textes_encodes"]},
    {"Passage": "Deuxième", "Publications trouvées": seconde["publications_trouvees"],
     "Ajouts": seconde["documents_ajoutes"], "Mises à jour": seconde["documents_mis_a_jour"],
     "Réinsertions évitées": seconde["doublons_evites"],
     "Documents actifs": seconde["documents_actifs_apres"], "Textes encodés": seconde["index"]["textes_encodes"]},
]).set_index("Passage"))
display(Markdown(
    f'Le deuxième passage se termine avec **{seconde["documents_ajoutes"]} ajout(s)** et '
    f'**{seconde["documents_mis_a_jour"]} mise(s) à jour**. '
    f'**{seconde["doublons_evites"]} réinsertions** sont évitées. '
    f'L’index est {"réutilisé sans nouvel encodage" if seconde["index"].get("index_reutilise") else "actualisé avec les changements observés"}.'
))

## Recherche après actualisation

# Cellule 10
courant = lire(RACINE / configuration["pointer_path"])
index = IndexRecherche(RACINE, RACINE / courant["index"])
configuration_recherche = lire(RACINE / "config/pharmasentinel/rag21_v2.json")
publication = nouveaux.iloc[0] if len(nouveaux) else corpus_initial.iloc[0]
question = "Que rapporte la publication : " + publication.titre + " ?"
resultats, contexte = rechercher_v2(index, question, configuration_recherche)

display(Markdown(f'**Question exécutée :** {question}'))
display(resultats[["rang", "organisme_source", "titre", "date_publication", "periode_reference",
                   "page", "url_officielle", "texte"]])
display(Markdown(
    f'**{len(resultats)} passages retenus**. La publication choisie '
    f'{"figure" if publication.document_id in set(resultats.document_id) else "ne figure pas"} '
    'dans ce résultat. Les extraits restent reliés à leurs pages et positions dans les textes sources.'
))
resultats.to_parquet(RACINE / "reports/veille23/exemple_recherche.parquet", index=False)
ecrire(RACINE / "reports/veille23/exemple_recherche.json", {
    "question": question, "document_attendu": publication.document_id,
    "document_retrouve": publication.document_id in set(resultats.document_id),
    "index": courant["index"], "contexte": contexte,
})

## Planification de la veille
## Publications et index actualisés

# Cellule 11
display(Markdown(
    f'Le corpus actif passe de **{premiere["documents_actifs_avant"]} à '
    f'{seconde["documents_actifs_apres"]} documents** après les deux passages. '
    f'Le premier a ajouté **{premiere["documents_ajoutes"]} documents** et actualisé '
    f'**{premiere["documents_mis_a_jour"]} versions**. '
    f'Le deuxième a produit **{seconde["documents_ajoutes"]} ajout(s)** et '
    f'**{seconde["documents_mis_a_jour"]} mise(s) à jour**. '
    f'Il reste **{seconde["extractions_a_verifier"]} extraction(s) à vérifier**, '
    f'**{seconde["erreurs_documents"]} erreur(s) de récupération** et '
    f'**{seconde["erreurs_decouverte"]} erreur(s) de découverte** sur ce dernier passage.'
))
