

# Évaluation sur le test
## Objectif et modèles retenus

# Cellule 1
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
ref = json.loads((RACINE / "data/metadata/evaluation17_export_courant.json").read_text(encoding="utf-8"))
DOSSIER = RACINE / ref["dossier"]
FIGURES = DOSSIER / "figures"
FIGURES.mkdir(exist_ok=True)
selection = json.loads((DOSSIER / "selection_gelee.json").read_text(encoding="utf-8"))
comparaison = pd.read_parquet(DOSSIER / "comparaison_validation_test.parquet")
par_classe = pd.read_parquet(DOSSIER / "metriques_atc3.parquet")
previsions = pd.read_parquet(DOSSIER / "previsions_test.parquet")
modeles = [n for n in ["Naïve saisonnière", "MLP M1", "GRU B16", "Chronos LoRA"] if n in comparaison.modele.unique()]
couleurs = dict(zip(modeles, ["#92969C", "#6B8EA4", "#315A7D", "#4F846B"]))

## Protocole d'évaluation
## Résultats sur le test

# Cellule 2
# Lire les performances des modèles, avec leur fenêtre gelée.
ordre = pd.MultiIndex.from_product([[1, 3, 6], modeles], names=["horizon", "modele"])
tableau = comparaison.set_index(["horizon", "modele"])[["fenetre", "WAPE", "MAE", "RMSE", "MSE"]].reindex(ordre)
tableau = tableau.rename(columns={"fenetre": "Contexte (mois)"}).rename_axis(["Horizon (mois)", "Modèle"])
display(tableau.style.format({"Contexte (mois)": "{:.0f}", "WAPE": "{:.2f}", "MAE": "{:,.0f}", "RMSE": "{:,.0f}", "MSE": "{:.2e}"}, thousands=" "))

# Cellule 3
# Résumer les classes difficiles pour la référence saisonnière.
classes = par_classe.groupby(["atc3", "modele"]).WAPE.mean().unstack().reindex(columns=modeles)
difficiles = classes.sort_values("Naïve saisonnière", ascending=False).head(6)
display(difficiles.rename_axis("ATC3").round(2))

## Analyse des résultats

# Cellule 4
# Comparer directement validation et test, avec une échelle commune.
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, colonne, titre in zip(axes, ["WAPE_validation", "WAPE"], ["Validation : référence", "Test rétrospectif"]):
    t = comparaison.pivot(index="horizon", columns="modele", values=colonne).reindex(columns=modeles)
    t.plot.bar(ax=ax, color=[couleurs[n] for n in modeles], legend=False, rot=0)
    ax.set(title=titre, xlabel="Horizon (mois)")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_ylabel("WAPE (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
plt.tight_layout(rect=[0, .1, 1, 1])
fig.savefig(FIGURES / "comparaison_validation_test.png", dpi=130, bbox_inches="tight")
plt.show()

# Cellule 5
# Comparer les erreurs relatives des quatre modèles sur les 16 classes.
fig, ax = plt.subplots(figsize=(8.5, 6.5))
image = ax.imshow(classes.values, aspect="auto", cmap="Blues", vmin=0)
ax.set_xticks(range(len(modeles)), modeles, rotation=15, ha="right")
ax.set_yticks(range(len(classes)), classes.index)
for i in range(len(classes)):
    for j in range(len(modeles)):
        valeur = classes.iloc[i, j]
        ax.text(j, i, f"{valeur:.1f}", ha="center", va="center", fontsize=9, color="white" if valeur > classes.max().max() / 2 else "black")
ax.set(title="Erreurs par ATC3 : moyenne des WAPE aux trois horizons", ylabel="Classe ATC3")
fig.colorbar(image, ax=ax, label="WAPE moyen (%)", shrink=.8)
plt.tight_layout()
fig.savefig(FIGURES / "erreurs_atc3.png", dpi=130, bbox_inches="tight")
plt.show()

# Cellule 6
# Illustrer les prévisions de R06A à H1, sur les seules observations du test.
t = previsions.query("atc3 == 'R06A' and horizon == 1")
observe = t[["cible_mois", "observe_boites"]].drop_duplicates().sort_values("cible_mois")
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(observe.cible_mois, observe.observe_boites / 1e6, color="black", linewidth=2.2, label="Observé")
for nom in modeles:
    s = t.loc[t.modele.eq(nom)].sort_values("cible_mois")
    ax.plot(s.cible_mois, s.prediction_boites / 1e6, color=couleurs[nom], label=nom)
ax.set(title="R06A : prévisions du test à horizon 1 mois", xlabel="Mois cible", ylabel="Millions de boîtes")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
fig.autofmt_xdate()
plt.tight_layout()
fig.savefig(FIGURES / "previsions_r06a.png", dpi=130, bbox_inches="tight")
plt.show()
## Les modèles comparés
## Tableau récapitulatif des performances

