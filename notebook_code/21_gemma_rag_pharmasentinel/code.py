

# Réponses Gemma et preuves

# Cellule 1
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from pharmasupply.pharmasentinel.gemma_rag import (
    charger_configuration, construire_messages, executer_experience, lire, questions,
)
from pharmasupply.pharmasentinel.evaluation_gemma import evaluer_reponses
from pharmasupply.pharmasentinel.evaluation_gemma import verifier_citations

racine = Path.cwd() if (Path.cwd() / "data").is_dir() else Path.cwd().parent
config = charger_configuration(racine)
dossier = racine / config["output_path"]
pd.set_option("display.max_colwidth", 85)

## Le modèle sur cette machine

# Cellule 2
# Fixer la configuration de génération pour les deux conditions.
pd.DataFrame({
    "Paramètre": ["Modèle", "Quantification", "Calcul", "Contexte", "Réponse maximale", "Température", "Graine", "Recherche"],
    "Valeur": ["Gemma 4 E2B Instruct", "QAT Q4_0 officiel", "CPU, 4 threads", config["ctx_size"],
               config["max_tokens"], config["temperature"], config["seed"], "Hybride RRF, top-5"],
})

## Des questions et des preuves avant les réponses

# Cellule 3
jeu = questions(config)
questions_table = pd.DataFrame(jeu)
display(questions_table[["question_id", "categorie", "question", "repondable"]])

# Montrer une référence et la preuve qui permet de la vérifier.
exemple_reference = next(q for q in jeu if q["question_id"] == "H01")
display(Markdown("**Référence H01 :** " + exemple_reference["reponse_reference"]))
display(pd.DataFrame(exemple_reference["preuves"])[["quote", "titre", "url_officielle"]])

## Des passages au prompt

# Cellule 4
# Suivre une question depuis la recherche jusqu'aux messages envoyés au modèle.
contextes = lire(dossier / "contextes.json")
exemple_contexte = next(q for q in contextes["questions"] if q["question_id"] == "A04")
messages = construire_messages(exemple_contexte["question"], exemple_contexte["passages"])

display(pd.DataFrame(exemple_contexte["passages"])[
    ["citation", "titre", "date_publication", "page"]
])
display(Markdown("**Question :** " + exemple_contexte["question"]))
source = exemple_contexte["passages"][0]
display(Markdown("**Extrait S1 :** " + source["texte"]))
display(Markdown(f"**Source :** [{source['titre']}]({source['url_officielle']}) — {source['organisme_source']}, passage `{source['passage_id']}`."))

## Comparaison sans contexte et avec RAG

# Cellule 5
# Exécuter les générations manquantes ou relire l'expérience déjà sauvegardée.
dossier = executer_experience(config)
reponses = lire(dossier / "reponses.json")
execution = lire(dossier / "execution.json")

display(Markdown(
    f"**{len(reponses)} réponses réelles conservées.** "
    f"Chargement CPU : **{execution['chargement_secondes']:.1f} s**. "
    f"Chargement de l'encodeur de recherche : **{contextes['chargement_encodeur_secondes']:.1f} s**."
))

## Évaluation documentaire

# Cellule 6
# Relier chaque note à la réponse et à sa référence documentaire.
details, scores = evaluer_reponses(
    dossier, racine / "config/pharmasentinel/revue_gemma21_v1.json"
)
colonnes = ["condition", "reponses_entierement_correctes_sur_14", "exactitude_moyenne_sur_2",
            "reponses_avec_hallucination_sur_16", "abstentions_appropriees_sur_2",
            "generation_mediane_secondes"]
noms = {"rag": "Gemma + RAG", "sans_contexte": "Gemma seul"}
comparaison = scores.assign(condition=scores.condition.map(noms))
display(comparaison[colonnes].round(2).rename(columns={
    "condition": "Condition", "reponses_entierement_correctes_sur_14": "Correctes /14",
    "exactitude_moyenne_sur_2": "Exactitude /2",
    "reponses_avec_hallucination_sur_16": "Hallucinations /16",
    "abstentions_appropriees_sur_2": "Abstentions /2",
    "generation_mediane_secondes": "Génération (s)",
}))
rag = scores.set_index("condition").loc["rag"]
display(Markdown(
    f"**Fidélité RAG : {rag.fidelite_moyenne_sur_2:.2f}/2**, sur {int(rag.effectif_fidelite)} réponses factuelles. "
    f"**{rag.citations_existantes_sur_citations_emises:.0%}** des citations émises désignent un passage fourni ; "
    f"**{int(rag.reponses_citees_entierement_etayees)} réponses citées** sont entièrement étayées. "
    "L'existence d'une citation ne suffit donc pas à valider son contenu."
))

# Cellule 7
# Comparer la qualité et le temps de réponse sans confondre leurs unités.
figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
couleurs = ["#007F86", "#B56B2B"]
comparaison.plot.bar(x="condition", y="reponses_entierement_correctes_sur_14", ax=axes[0],
                color=couleurs, legend=False, rot=0)
axes[0].set(title="Réponses entièrement correctes", ylabel="Nombre sur 14", xlabel="", ylim=(0, 14))
comparaison.plot.bar(x="condition", y="generation_mediane_secondes", ax=axes[1],
                color=couleurs, legend=False, rot=0)
axes[1].set(title="Génération sur CPU", ylabel="Secondes, médiane", xlabel="")
axes[0].bar_label(axes[0].containers[0], fmt="%.0f", padding=3)
axes[1].bar_label(axes[1].containers[0], fmt="%.1f", padding=3)
figure.tight_layout()
figure.savefig(dossier / "comparaison_qualite_latence.png", dpi=150, bbox_inches="tight")
plt.show()

# Cellule 8
# Lire une réussite, une erreur temporelle, un dosage et une abstention.
for identifiant in ["A04", "P02", "H01", "N02"]:
    exemple = details[details.question_id.eq(identifiant)]
    display(Markdown("**" + identifiant + " — " + exemple.iloc[0].question + "**"))
    affichage = exemple if identifiant == "A04" else exemple[exemple.condition.eq("rag")]
    for _, ligne in affichage.iterrows():
        display(Markdown(f"**{noms[ligne.condition]} :** {ligne.reponse}\n\n*Lecture :* {ligne.justification}"))
        originale = next(r for r in reponses if r["question_id"] == identifiant and r["condition"] == ligne.condition)
        labels = verifier_citations(ligne.reponse, originale["passages"])["citations"]
        for source in originale["passages"]:
            if source["citation"] in labels:
                date = source["date_publication"] or "publication non vérifiée"
                display(Markdown(f"[{source['citation']}] [{source['titre']}]({source['url_officielle']}) — {source['organisme_source']}, {date}."))
## Réponses et abstentions observées

