

# Chronos-2 Small et LoRA

# Cellule 1
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from pharmasupply.pharmademand.chronos16 import MODELES, construire_entrees
from pharmasupply.pharmademand.lecture_chronos16 import (
    charger_resultats,
    tableau_apport_lora,
    tableau_performances,
)

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
reference = json.loads((RACINE / "data/metadata/chronos16_export_courant.json").read_text(encoding="utf-8"))
DOSSIER = RACINE / reference["dossier"]
resultats = charger_resultats(DOSSIER)
scores, previsions = resultats["scores"], resultats["previsions"]
wape = scores.pivot(index=["fenetre", "modele"], columns="horizon", values="WAPE")
couleurs = dict(zip(MODELES, ["#92969C", "#6B8EA4", "#315A7D", "#C49B62", "#4F846B"]))

## Données
### Entrées Chronos

# Cellule 2
# Reprendre les entrées du lot existant, sans recréer les exports.
FENETRE = 12
config = resultats["manifeste"]["configuration"]
train, description_train, _ = construire_entrees(DOSSIER, fenetre=FENETRE, retard=3, jeu="train")
validation, description_val, _ = construire_entrees(DOSSIER, fenetre=FENETRE, retard=3, jeu="validation")

display(pd.DataFrame({
    "Jeu": ["Entraînement", "Validation"],
    "Fenêtres natives": [len(train), len(validation)],
    "Classes ATC3": [description_train.atc3.nunique(), description_val.atc3.nunique()],
    "Longueur de target": [len(train[0]["target"]), len(validation[0]["target"])],
    "Étiquettes ajoutées à target": [config["prediction_length"], 0],
}))

# Cellule 3
# Distinguer les trois consommations masquées des six étiquettes apprises.
i = description_train.index[description_train.atc3.eq("R06A")][0]
exemple_train = train[i]
origine_exemple = description_train.loc[i, "origine_mois"]
dates_exemple = pd.date_range(end=origine_exemple, periods=FENETRE, freq="MS").append(
    pd.date_range(origine_exemple + pd.offsets.MonthBegin(), periods=config["prediction_length"], freq="MS"))
apercu_train = pd.DataFrame({
    "Mois": dates_exemple.strftime("%Y-%m"),
    "Medic’AM dans target (boîtes)": exemple_train["target"],
    "Rôle": ["Historique"] * (FENETRE - 3) + ["Indisponible à l'origine"] * 3
            + ["Étiquette d'entraînement"] * config["prediction_length"],
})
display(apercu_train.tail(9).style.format(
    {"Medic’AM dans target (boîtes)": "{:,.0f}"}, thousands=" ", na_rep="Manquant"))

## Adaptation LoRA
### Paramètres

# Cellule 4
# Lire les hyperparamètres du fine-tuning déjà exécuté.
display(pd.Series({
    "Modèle": config["model_id"],
    "Mode d'adaptation": config["finetune_mode"],
    "Learning rate": config["learning_rate"],
    "Pas d'apprentissage": config["num_steps"],
    "Batch Chronos": config["batch_size"],
    "Graine": config["seed"],
    "Rang LoRA": config["lora_config"]["r"],
    "Alpha LoRA": config["lora_config"]["lora_alpha"],
    "Modules adaptés": ", ".join(config["lora_config"]["target_modules"]),
}, name="Configuration enregistrée").to_frame())

# Cellule 5
# Présenter les réglages et la dernière perte enregistrée, sans longs journaux.
display(resultats["parametres"].style.format({"Loss au pas 200": "{:.4f}"}))

### Chargement du modèle

# Cellule 6
# Charger le modèle Chronos-2 préentraîné
base = Chronos2Pipeline.from_pretrained(
    config["model_id"],
    revision=config["model_revision"],
    device_map="cuda"
)

# Adapter Chronos-2 aux données Medic'AM avec LoRA
finetuned = base.fit(
    inputs=train,
    prediction_length=6,
    context_length=w,
    min_past=w,
    finetune_mode="lora",
    lora_config=config["lora_config"],
    learning_rate=1e-5,
    num_steps=200,
    batch_size=128,
    validation_inputs=None
)

# Cellule 7
# Retrouver les deux checkpoints déjà produits, sans les modifier.
checkpoints = pd.DataFrame({
    "Fenêtre (mois)": config["pilote"]["fenetres"],
    "Adaptateur sauvegardé": [
        (DOSSIER / "execution_gpu" / f"fenetre_{w}" / "adaptation/adapter").relative_to(RACINE).as_posix()
        for w in config["pilote"]["fenetres"]
    ],
})
display(checkpoints)

### Rechargement et prévisions
## Comparaison des résultats
### Contexte de 12 mois

# Cellule 8
display(tableau_performances(scores, 12))

### Contexte de 24 mois

# Cellule 9
display(tableau_performances(scores, 24))

# Cellule 10
# Comparer les deux versions de Chronos sur les mêmes cibles.
chronos = scores.loc[scores.modele.isin(["Chronos zero-shot", "Chronos LoRA"])]
apport = chronos.pivot(index=["fenetre", "horizon"], columns="modele", values="WAPE")
apport["Gain LoRA (points)"] = apport["Chronos zero-shot"] - apport["Chronos LoRA"]
display(tableau_apport_lora(chronos))

# Cellule 11
# Comparer les cinq modèles aux trois horizons, pour chaque fenêtre.
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, fenetre in zip(axes, [12, 24]):
    wape.loc[fenetre].reindex(MODELES).T.plot.bar(ax=ax, color=[couleurs[n] for n in MODELES], legend=False, rot=0)
    ax.set(title=f"Contexte de {fenetre} mois", xlabel="Horizon (mois)")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_ylabel("WAPE (%) — plus bas = meilleur")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
fig.suptitle("Performances des cinq modèles sur la validation")
plt.tight_layout(rect=[0, .1, 1, .94])
plt.show()

# Cellule 12
# Lire séparément l'effet de la longueur du contexte pour Chronos.
fig, ax = plt.subplots(figsize=(9.5, 3.5))
for modele in ["Chronos zero-shot", "Chronos LoRA"]:
    for fenetre, style in [(12, "-"), (24, "--")]:
        s = apport[modele].xs(fenetre, level="fenetre")
        ax.plot(s.index, s.values, linestyle=style, marker="o" if fenetre == 12 else "s", color=couleurs[modele], label=f"{modele} · {fenetre} mois")
ax.set(title="Chronos : influence de la fenêtre historique", xlabel="Horizon (mois)", ylabel="WAPE (%)", xticks=[1, 3, 6])
ax.grid(axis="y", alpha=.2)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
plt.tight_layout()
plt.show()

# Cellule 13
# Illustrer les prévisions de la classe R06A, sans généraliser ce seul exemple.
t = previsions.query("fenetre == 12 and horizon == 1 and atc3 == 'R06A'")
observe = t[["cible_mois", "observe_boites"]].drop_duplicates().sort_values("cible_mois")
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(observe.cible_mois, observe.observe_boites / 1e6, color="black", linewidth=2.2, label="Observé")
for modele in MODELES:
    s = t.loc[t.modele.eq(modele)].sort_values("cible_mois")
    ax.plot(s.cible_mois, s.prediction_boites / 1e6, color=couleurs[modele], marker=".", label=modele)
ax.set(title="R06A : validation, contexte 12 mois, horizon 1 mois", xlabel="Mois cible", ylabel="Millions de boîtes")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
fig.autofmt_xdate()
plt.tight_layout()
plt.show()
## Résultats

