

# Profondeur des MLP
## Protocole

# Cellule 1
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from pharmasupply.pharmademand.experiences_gru13 import CLES, donnees_cas
from pharmasupply.pharmademand.experiences_mlp14 import ARCHITECTURES, vectoriser

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
ref = json.loads((RACINE / "data/metadata/architectures_mlp14_export_courant.json").read_text(encoding="utf-8"))
DOSSIER = RACINE / ref["dossier"]
manifeste = json.loads((DOSSIER / "manifeste.json").read_text(encoding="utf-8"))
resultats = pd.read_parquet(DOSSIER / "index_essais.parquet")
comparaisons = pd.read_parquet(DOSSIER / "comparaisons.parquet")
pilote = donnees_cas(str(RACINE), ("essentielle", 12, 1, 3))
X_train, y_train = vectoriser(pilote["train"]), pilote["train"]["y"]
X_val, y_val = vectoriser(pilote["validation"]), pilote["validation"]["y"]

## Architectures et pilote

# Cellule 2
focus = resultats.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3")
architecture = focus.query("horizon == 1").set_index("architecture")
architecture["Couches cachées"] = [" → ".join(map(str, ARCHITECTURES[a])) for a in architecture.index]
architecture["Dropout"] = [.2 if a == "M4" else 0 for a in architecture.index]
display(architecture[["Couches cachées", "Dropout", "parametres", "val_mse"]].round({"val_mse": 3}))

# Cellule 3
# Comparer les trois horizons et les deux lectures du WAPE, sur les mêmes cibles.
perf = comparaisons.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3")
display(perf.pivot(index="architecture", columns="horizon", values=["WAPE", "WAPE_moyen_classes"]).round(2))

### Apprentissage et validation

# Cellule 4
# Lire les courbes déjà sauvegardées ; aucun entraînement n'est relancé.
source11 = RACINE / json.loads((RACINE / "data/metadata/premiers_modeles_export_courant.json").read_text(encoding="utf-8"))["dossier"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for r in focus.query("horizon == 1").itertuples():
    fichier = source11 / "apprentissages" / (r.cas_id_original + ".parquet") if r.reutilise else Path(r.dossier) / "apprentissage.parquet"
    h = pd.read_parquet(fichier)
    axes[0].plot(h.epoque, h.train_mse, label=r.architecture)
    axes[1].plot(h.epoque, h.val_mse, label=r.architecture)
for ax, titre in zip(axes, ["Entraînement", "Validation"]):
    ax.set(title=titre, xlabel="Époque", ylabel="MSE normalisée")
    ax.legend()
plt.tight_layout()
plt.show()

## Comparaison sur les 36 cas

# Cellule 5
retenue = manifeste["architecture_retenue"]
p = comparaisons.pivot(index=CLES, columns="architecture", values="WAPE").reset_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, socle in zip(axes, ["essentielle", "etendue"]):
    t = p.loc[p.configuration.eq(socle)]
    for gru in ["G3DR", "C3G"]:
        gains = (t[gru] - t[retenue]).groupby(t.horizon).median()
        ax.plot(gains.index, gains.values, marker="o", label=gru)
    ax.axhline(0, color="grey", linestyle="--")
    ax.set(title=socle, xlabel="Horizon (mois)", xticks=[1, 3, 6])
    ax.legend()
axes[0].set_ylabel("Gain médian du MLP face au GRU (points WAPE)")
plt.tight_layout()
plt.show()
## La profondeur ne suffit pas

