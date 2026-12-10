

# Hyperparamètres du GRU
## Protocole

# Cellule 1
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from pharmasupply.pharmademand.experiences_gru13 import donnees_cas
from pharmasupply.pharmademand.optimisation_gru15 import VARIATIONS

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
ref = json.loads((RACINE / "data/metadata/optimisation_gru15_export_courant.json").read_text(encoding="utf-8"))
DOSSIER = RACINE / ref["dossier"]
manifeste = json.loads((DOSSIER / "manifeste.json").read_text(encoding="utf-8"))
resultats = pd.read_parquet(DOSSIER / "index_essais.parquet")
comparaisons = pd.read_parquet(DOSSIER / "comparaisons.parquet")
stabilite = pd.read_parquet(DOSSIER / "stabilite.parquet")
pilote = donnees_cas(str(RACINE), ("essentielle", 12, 1, 3))
X_train, y_train = pilote["train"]["X"], pilote["train"]["y"]
X_val, y_val = pilote["validation"]["X"], pilote["validation"]["y"]
retenu = manifeste["reglage_retenu"]

## Réglages d'apprentissage

# Cellule 2
# Résumer le pilote : WAPE par horizon et moyenne des WAPE des classes.
focus = resultats.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 and seed == 42")
reglages = focus.loc[focus.essai.isin(list(VARIATIONS) + ["COMB"])]
table = reglages.pivot(index="essai", columns="horizon", values="WAPE")
table.columns = [f"WAPE H{h}" for h in table.columns]
table["WAPE classes moyen"] = reglages.groupby("essai").WAPE_moyen_classes.mean()
variations = {n: ", ".join(f"{k}={v}" for k, v in spec.items() if v != manifeste["specifications"]["P0"][k]) or "Référence" for n, spec in manifeste["specifications"].items()}
table["Variation"] = table.index.map(variations)
display(table.round(2))

### Boucle d'optimisation
## Vérification sur les 36 configurations

# Cellule 3
modeles = list(dict.fromkeys(["P0", retenu, "G1", "C3G", "MLP", "Naïf saisonnier"]))
t = comparaisons.loc[comparaisons.essai.isin(modeles) & comparaisons.seed.eq(42)]
display(t.groupby(["essai", "horizon"])[["WAPE", "WAPE_moyen_classes"]].median().unstack("horizon").round(2))

# Mesurer l'effet de 24 mois, à profil, horizon et retard identiques.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
for ax, socle in zip(axes, ["essentielle", "etendue"]):
    for modele in list(dict.fromkeys(["P0", retenu])):
        w = t.loc[t.essai.eq(modele) & t.configuration.eq(socle)].pivot(index=["horizon", "retard_medicam"], columns="fenetre", values="WAPE")
        gain = (w[12] - w[24]).groupby("horizon").median()
        ax.plot(gain.index, gain.values, marker="o", label=modele)
    ax.axhline(0, color="grey", linestyle="--")
    ax.set(title=socle, xlabel="Horizon (mois)", xticks=[1, 3, 6])
    ax.legend()
axes[0].set_ylabel("Gain médian de 24 mois (points WAPE)")
plt.tight_layout()
plt.show()

## Saison, familles de variables et ATC3

# Cellule 4
# Comparer les extensions sur les trois horizons, puis les familles sur H1 et H6.
extensions = focus.loc[focus.essai.isin(list(dict.fromkeys(["P0", retenu, "RES", "EMB"])))]
display(extensions.pivot(index="essai", columns="horizon", values=["WAPE", "WAPE_moyen_classes"]).round(2))
familles = resultats.query("fenetre == 12 and retard_medicam == 3 and seed == 42 and horizon in [1, 6]").copy()
familles = familles.loc[((familles.essai.isin(["A0", "AS", "ASM"])) & familles.configuration.eq("essentielle")) | familles.essai.eq(retenu)]
familles["Familles"] = ["Medic’AM + calendrier" if e == "A0" else "+ Sentinelles" if e == "AS" else "+ météo" if e == "ASM" else "+ pollution" if c == "essentielle" else "+ RNSA et SPF" for e, c in zip(familles.essai, familles.configuration)]
ordre = ["Medic’AM + calendrier", "+ Sentinelles", "+ météo", "+ pollution", "+ RNSA et SPF"]
display(familles.pivot(index="Familles", columns="horizon", values="WAPE").reindex(ordre).round(2))

## Stabilité

# Cellule 5
fig, ax = plt.subplots(figsize=(7, 3.5))
for nom, s in stabilite.groupby("essai"):
    s = s.sort_values("horizon")
    ax.errorbar(s.horizon, s.WAPE_moyen, yerr=[s.WAPE_moyen - s.WAPE_min, s.WAPE_max - s.WAPE_moyen], marker="o", capsize=4, label=nom)
ax.set(xlabel="Horizon (mois)", ylabel="WAPE (%)", xticks=[1, 3, 6])
ax.legend()
plt.tight_layout()
plt.show()
## Le réglage retenu

