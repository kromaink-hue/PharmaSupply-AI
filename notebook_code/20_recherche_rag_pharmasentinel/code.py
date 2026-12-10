

# Recherche documentaire
## Problème et corpus

# Cellule 1
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(RACINE / "src"))
from pharmasupply.pharmasentinel.recherche import (
    EncodeurCPU, IndexRecherche, charger_corpus, decouper_documents, construire_ou_charger_index,
)
from pharmasupply.pharmasentinel.recherche_hybride import rechercher_hybride
from pharmasupply.pharmasentinel.evaluation_recherche import (
    charger_annotations, evaluer_recherche, exporter_evaluation,
)

# Reprendre uniquement le lot du notebook 19 fixé dans la configuration.
configuration = json.loads((RACINE / "config/pharmasentinel/rag20_v1.json").read_text(encoding="utf-8"))
corpus = charger_corpus(RACINE, configuration)
comparaison_config = json.loads((RACINE / "config/pharmasentinel/comparaison20_v1.json").read_text(encoding="utf-8"))
NOMS_METHODES = {"bm25": "BM25", "dense": "E5 Small", "hybride": "Hybride RRF"}

## Passages traçables et baseline BM25

# Cellule 2
# Découper les textes sans modifier le corpus original.
encodeur = EncodeurCPU(RACINE, configuration)
passages = decouper_documents(corpus, encodeur.charger_tokenizer(),
    taille=configuration["chunk_tokens"], chevauchement=configuration["overlap_tokens"])
display(Markdown(f'**{len(corpus)} documents → {len(passages)} passages traçables.**'))

# Montrer un passage contenant un nom de médicament et sa provenance.
apercu = passages.loc[passages.texte.str.contains("AMIKACINE VIATRIS 250", case=False)].head(1)
display(apercu[["organisme_source", "titre", "page", "date_publication", "date_collecte"]]
    .rename(columns={"organisme_source": "Source", "titre": "Document", "page": "Page PDF",
                     "date_publication": "Publication vérifiée", "date_collecte": "Collecte de la version"})
    .reset_index(drop=True).fillna({"Publication vérifiée": "Non vérifiée"}))

# Cellule 3
# Construire une fois l'index persistant, ou réutiliser le même contrat déjà enregistré.
index_construit = construire_ou_charger_index(RACINE)
index = IndexRecherche(RACINE, index_construit.dossier)

# Lancer une première recherche lexicale sur un nom de médicament.
QUESTION_BASELINE = "Quel document signale une rupture pour l'amikacine Viatris injectable 250 mg ?"
baseline = index.rechercher(QUESTION_BASELINE, methode="bm25", k=5)
premier = baseline.iloc[0]
display(Markdown(
    f'**Baseline BM25 :** [{premier.titre}]({premier.url_officielle}). '
    f'Index rechargé : **{len(index.passages)} passages**, vecteurs de **{index.vecteurs.shape[1]} dimensions**.'
))

## Expérimentations : embeddings et recherche hybride

# Cellule 4
# Appliquer les deux alternatives sur la même question documentaire.
recherche_semantique = index.rechercher(QUESTION_BASELINE, methode="dense", k=5)
recherche_hybride = rechercher_hybride(index, QUESTION_BASELINE, k=5,
    constante=comparaison_config["rrf_constante"])

# Les preuves ont été vérifiées dans les pages du corpus avant les classements.
questions, pertinences, annotations = charger_annotations(RACINE, index)
display(Markdown(
    f'**{len(questions)} questions documentaires**, '
    f'**{sum(len(p) for p in questions.preuves)} extraits de preuve vérifiés**, '
    f'**{len(pertinences)} passages annotés pertinents** après prise en compte du chevauchement.'
))

# Cellule 5
# Mesurer les recherches réellement exécutées, sans modifier les hyperparamètres.
metriques, details, classements = evaluer_recherche(index, questions, pertinences,
    comparaison=comparaison_config)

## Résultats et analyse des cas

# Cellule 6
# Comparer qualité de recherche et latence sur les mêmes 12 questions.
colonnes = ["Recall@5", "MRR", "Temps médian (ms)", "Temps P95 (ms)", "Questions"]
display(metriques.set_index("methode")[colonnes].rename(index=NOMS_METHODES)
    .style.format({"Recall@5": "{:.1%}", "MRR": "{:.3f}",
                   "Temps médian (ms)": "{:.1f}", "Temps P95 (ms)": "{:.1f}"}))
display(Markdown(
    f'Préchauffage hors mesures : **{metriques.attrs["prechauffage_secondes"]:.2f} s**. '
    'Les temps dépendent de la machine et de sa charge ; les scores ne mesurent pas la qualité d’une réponse générée.'
))

# Cellule 7
# Observer le compromis entre pertinence et temps de recherche.
table = metriques.set_index("methode").rename(index=NOMS_METHODES)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
table[["Recall@5", "MRR"]].plot.bar(ax=axes[0], color=["#315A7D", "#4F846B"], rot=0)
axes[0].set(title="Preuves retrouvées et rang", xlabel="Méthode", ylabel="Score", ylim=(0, 1.05))
table["Temps médian (ms)"].plot.bar(ax=axes[1], color="#BA874D", rot=0)
axes[1].set(title="Latence après chargement", xlabel="Méthode", ylabel="Millisecondes par question")
for ax in axes:
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# Cellule 8
# Montrer trois thèmes et le cas le plus difficile pour l'hybride.
recall = details.pivot(index="question_id", columns="methode", values="Recall@5")
cas_difficile = recall["hybride"].idxmin()
cas_ids = list(dict.fromkeys(["A03", "P02", "S02", cas_difficile]))
rangs = details.pivot(index="question_id", columns="methode", values="premier_rang_pertinent")
cas = questions.set_index("question_id")[["question"]].join(rangs).loc[cas_ids]
cas["question"] = cas.question.str.slice(0, 85)
display(cas.rename(columns=NOMS_METHODES | {"question": "Question (extrait)"})
    .rename_axis("Cas").style.format({nom: "{:.0f}" for nom in NOMS_METHODES.values()}, na_rep="Non retrouvé"))

# Cellule 9
# Comparer un nom de médicament et une question de surveillance sanitaire.
for identifiant in ["A03", "P02"]:
    question = questions.loc[questions.question_id.eq(identifiant), "question"].iloc[0]
    display(Markdown(f'### {question}'))
    for methode in ["bm25", "dense", "hybride"]:
        resultats = classements.loc[classements.question_id.eq(identifiant) & classements.methode.eq(methode)]
        if resultats.empty:
            display(Markdown(f'**{methode} :** aucun résultat lexical.'))
            continue
        premier = resultats.iloc[0]
        page = f'page {int(premier.page)}' if pd.notna(premier.page) else "page HTML"
        publication = premier.date_publication if pd.notna(premier.date_publication) else "non vérifiée"
        extrait = " ".join(premier.texte.split())[:340].rsplit(" ", 1)[0]
        display(Markdown(
            f'**{methode} — rang 1 — {premier.organisme_source}, {page}**\n\n'
            f'[{premier.titre}]({premier.url_officielle}) — publication : **{publication}**.\n\n'
            f'> {extrait}…'
        ))

# Cellule 10
# Enregistrer l'évaluation sans écraser les résultats d'un autre contrat.
DOSSIER_RESULTATS = exporter_evaluation(RACINE, index, questions, pertinences, annotations,
    metriques, details, classements)
display(Markdown(
    f'**Index :** `{index.dossier.relative_to(RACINE).as_posix()}`\n\n'
    f'**Résultats :** `{DOSSIER_RESULTATS.relative_to(RACINE).as_posix()}`'
))

# Cellule 11
# Résumer le rappel effectivement obtenu, sans optimiser sur ces questions.
scores = metriques.set_index("methode")
display(Markdown(" ; ".join(
    f'**{NOMS_METHODES[m]}** : Recall@5 {scores.loc[m, "Recall@5"]:.1%}, MRR {scores.loc[m, "MRR"]:.3f}'
    for m in comparaison_config["methodes"]
) + "."))
## Les passages retrouvés

