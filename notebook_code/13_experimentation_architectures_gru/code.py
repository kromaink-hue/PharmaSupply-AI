

# Architectures GRU
## Protocole court
### Conditions de comparaison

# Cellule 1
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from pharmasupply.pharmademand.experiences_gru13 import ARCHITECTURES, CLES, ArchitectureGRU, donnees_cas

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
reference = json.loads((RACINE / "data/metadata/architectures_gru13_export_courant.json").read_text(encoding="utf-8"))
DOSSIER = RACINE / reference["dossier"]
manifeste = json.loads((DOSSIER / "manifeste.json").read_text(encoding="utf-8"))
resultats = pd.read_parquet(DOSSIER / "index_essais.parquet")
comparaisons = pd.read_parquet(DOSSIER / "comparaisons.parquet")
pilote = donnees_cas(str(RACINE), ("essentielle", 12, 1, 3))
X_train, y_train = pilote["train"]["X"], pilote["train"]["y"]
X_val, y_val = pilote["validation"]["X"], pilote["validation"]["y"]

## Architectures

# Cellule 2
# Compter les couches paramétrées et les paramètres, sur 22 canaux.
display(pd.DataFrame([
    {"Architecture": nom, "GRU": s["couches"], "Dropout": s["dropout"],
     "Dense32/ReLU": s["dense"], "Conv3": s["conv"],
     "Couches paramétrées": s["couches"] + 1 + int(s["dense"]) + int(s["conv"]),
     "Paramètres": sum(p.numel() for p in ArchitectureGRU(22, nom).parameters())}
    for nom, s in ARCHITECTURES.items()
]))

### Apprentissage et arrêt anticipé
## Performances

# Cellule 3
pilotes = resultats.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 and seed == 42")
reference11 = pd.read_parquet(DOSSIER / "references11.parquet").query(
    "configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3"
).rename(columns={"modele": "architecture"})
synthese = pd.concat([pilotes[["architecture", "horizon", "WAPE"]], reference11[["architecture", "horizon", "WAPE"]]])
table = synthese.pivot(index="architecture", columns="horizon", values="WAPE")
table["Finaliste"] = table.index.isin(manifeste["finalistes"])
display(table.round(2))

# Cellule 4
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, configuration in zip(axes, ["essentielle", "etendue"]):
    for nom in manifeste["finalistes"]:
        t = comparaisons.query("seed == 42 and architecture == @nom and configuration == @configuration")
        medianes = t.groupby("horizon").gain_vs_G1.median()
        ax.plot(medianes.index, medianes.values, marker="o", label=nom)
    ax.axhline(0, color="grey", linestyle="--")
    ax.set(title=configuration, xlabel="Horizon (mois)", xticks=[1, 3, 6])
    ax.legend()
axes[0].set_ylabel("Gain médian face à G1 (points WAPE)")
plt.tight_layout()
plt.show()

## Stabilité

# Cellule 5
stabilite = pd.read_parquet(DOSSIER / "stabilite_synthese.parquet")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (cas, t) in zip(axes, stabilite.groupby(CLES, sort=False)):
    t = t.sort_values("architecture")
    ax.errorbar(t.architecture, t.WAPE_moyen, yerr=t.WAPE_ecart_type, fmt="o", capsize=4)
    ax.set(title=f"{cas[0]} / F{cas[1]} / H{cas[2]} / R{cas[3]}", ylabel="WAPE (%)")
plt.tight_layout()
plt.show()
## Les architectures les plus régulières

