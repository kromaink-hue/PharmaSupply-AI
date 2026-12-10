

# Dates et citations

# Cellule 1
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from pharmasupply.pharmasentinel.documents_v2 import intention_temporelle
from pharmasupply.pharmasentinel.experience_v2 import configuration, executer
from pharmasupply.pharmasentinel.evaluation_v2 import evaluer
from pharmasupply.pharmasentinel.gemma_rag import lire
from pharmasupply.pharmasentinel.preuves_v2 import verifier_reponse

racine = Path.cwd() if (Path.cwd() / "data").is_dir() else Path.cwd().parent
config = configuration(racine)
dossier = racine / config["output_path"]
pd.set_option("display.max_colwidth", 80)

## Contrôles du RAG V2

# Cellule 2
# Suivre la date demandée jusqu'aux passages réellement retenus.
contextes = lire(dossier / "contextes.json")["questions"]
exemple = next(q for q in contextes if q["question_id"] == "P02" and q["version"] == "V2")
display(intention_temporelle(exemple["question"]))
display(pd.DataFrame(exemple["passages"])[["citation", "titre", "date_publication", "periode_reference"]])

# Retrouver séparément les taux des deux semaines Sentinelles.
comparaison_semaines = next(q for q in contextes if q["question_id"] == "H02" and q["version"] == "V2")
display(pd.DataFrame(comparaison_semaines["passages"])[["citation", "semaine_mesure", "valeur", "unite"]])

## Une comparaison figée

# Cellule 3
# Exécuter les réponses manquantes ; les générations terminées sont réutilisées.
dossier = executer(config)
details, scores = evaluer(dossier, racine / "config/pharmasentinel/revue_rag_v2.json")
reponses = lire(dossier / "reponses.json")
execution = lire(dossier / "execution.json")
display(Markdown(f"**Chargement de Gemma sur CPU : {execution['chargement_secondes']:.1f} s**, séparé du temps des réponses."))

# Comparer les jeux séparément, avec leurs dénominateurs réels.
for jeu, titre in [("developpement", "16 questions connues"), ("inedit", "6 questions inédites")]:
    tableau = scores[scores.jeu.eq(jeu)].copy()
    tableau["Correctes"] = tableau.correctes.astype(str) + "/" + tableau.repondables.astype(str)
    tableau["Citations étayées"] = tableau.citations_entierement_etayees.astype(str) + "/" + tableau.reponses_citees.astype(str)
    tableau["Abstentions appropriées"] = tableau.abstentions_appropriees.astype(str) + "/" + tableau.sans_reponse.astype(str)
    display(Markdown("**" + titre + "**"))
    display(tableau[["version", "Correctes", "Citations étayées", "Abstentions appropriées", "abstentions_sur_repondables",
                     "erreurs_temporelles", "generation_mediane_secondes"]].round(1).rename(columns={
        "version": "Version", "abstentions_sur_repondables": "Faux refus", "erreurs_temporelles": "Erreurs de période", "generation_mediane_secondes": "Génération (s)"}))

## Résultats et cas concrets

# Cellule 4
# Comparer la couverture des réponses, sans confondre les tailles des deux jeux.
figure, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, jeu, titre in zip(axes, ["developpement", "inedit"], ["Questions connues", "Questions inédites"]):
    tableau = scores[scores.jeu.eq(jeu)]
    valeurs = tableau.correctes / tableau.repondables * 100
    bars = ax.bar(tableau.version, valeurs, color=["#B56B2B", "#007F86"])
    ax.set(title=titre, ylabel="Réponses entièrement correctes (%)", ylim=(0, 115))
    ax.bar_label(bars, labels=[f"{n}/{d}" for n, d in zip(tableau.correctes, tableau.repondables)], padding=3)
figure.tight_layout()
figure.savefig(dossier / "comparaison_couverture.png", dpi=150, bbox_inches="tight")
plt.show()

# Cellule 5
# Relire la sortie brute, puis appliquer les mêmes contrôles au cas Sentinelles.
exemple = next(r for r in reponses if r["question_id"] == "H02" and r["version"] == "V2")
display(Markdown("**Sélection brute de Gemma :**\n```json\n" + exemple["reponse_brute"] + "\n```"))
controle = verifier_reponse(exemple["question"], exemple["reponse_brute"],
                            exemple["passages_effectifs"], exemple["diagnostic"], exemple["finish_reason"])
display(Markdown("**Réponse finale H02 :** " + controle["reponse"]))

# Lire une réussite temporelle et une limite réelle de la V2.
for identifiant in ["P02", "A02"]:
    exemple = details[details.question_id.eq(identifiant) & details.version.eq("V2")].iloc[0]
    display(Markdown(f"**{identifiant} :** {exemple.reponse}\n\n*Lecture :* {exemple.justification}"))
    if identifiant == "P02":
        trace = next(r for r in reponses if r["question_id"] == identifiant and r["version"] == "V2")
        for preuve in trace["preuves_acceptees"]:
            display(Markdown(f"[{preuve['source']}] [{preuve['titre']}]({preuve['url']}) — passage `{preuve['passage_id']}`."))
## Des preuves mieux contrôlées

