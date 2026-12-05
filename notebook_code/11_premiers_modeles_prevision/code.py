# Cellule 1
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
from IPython.display import display
from pharmasupply.pharmademand.notebook10 import charger_preparation10
from pharmasupply.pharmademand.premiers_modeles import (
    charger_cas, enregistrer_cas, finaliser_exports,
)

# Charger les références existantes, sans réajuster les prétraitements.
RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
preparation = charger_preparation10(RACINE)
ENTREE = preparation["dossier"]
pretraitements = preparation["pretraitements"]
index_lots = pd.read_parquet(ENTREE / "index_sequences.parquet")
metadonnees = pd.read_parquet(ENTREE / "metadonnees_fenetres.parquet")
reglages = {"graine": 42, "ridge_alpha": 10.0, "ridge_solver": "cholesky",
            "couches_cachees": [64, 32], "epochs_max": 60, "patience": 8,
            "batch_size": 128, "learning_rate": 0.001, "loss": "MSELoss",
            "threads_cpu": 2, "projection_nonnegative": True}
torch.set_num_threads(reglages["threads_cpu"])
torch.use_deterministic_algorithms(True)
SORTIE = RACINE / "data/processed" / ("premiers_modeles_11_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
SORTIE.mkdir()
for nom in ["modeles", "apprentissages", "figures"]:
    (SORTIE / nom).mkdir()

# Cellule 3
# Retrouver les volumes exacts pour la référence saisonnière.
limite_reference = metadonnees.loc[metadonnees.jeu.eq("validation"), "dernier_mois_medicam"].max()
consommations = pd.read_parquet(
    preparation["source09"] / "base_historique_commune.parquet",
    columns=["periode", "atc3", "nombre_boites"],
    filters=[("periode", "<=", limite_reference)],
).set_index(["periode", "atc3"]).nombre_boites


def naive_saisonniere(meta, volumes):
    reference = meta.cible_mois - pd.DateOffset(years=1)
    clefs = pd.MultiIndex.from_arrays([reference, meta.atc3])
    connue = reference.le(meta.dernier_mois_medicam) & clefs.isin(volumes.index)
    mois_utilise = reference.where(connue, meta.dernier_mois_medicam)
    clefs = pd.MultiIndex.from_arrays([mois_utilise, meta.atc3])
    retard = int(meta.retard_medicam.iloc[0])
    disponibilite = (mois_utilise + pd.offsets.MonthBegin(retard + 1)).dt.tz_localize("Europe/Paris").dt.tz_convert("UTC")
    return pd.DataFrame({
        "mois_utilise": mois_utilise.to_numpy(), "repli": (~connue).to_numpy(),
        "prediction_boites": volumes.reindex(clefs).to_numpy(dtype=float),
        "available_at_reference": disponibilite.to_numpy(),
    })


# Illustrer une comparaison fixée à l'avance : essentielle, 12 mois, horizon 1, retard 3.
cas_demo = index_lots.query(
    "jeu == 'train' and configuration == 'essentielle' and fenetre == 12 "
    "and horizon == 1 and retard_medicam == 3"
).iloc[0]
demo = charger_cas(ENTREE, index_lots, metadonnees, cas_demo)

# Lire les entrées et les cibles préparées du cas de présentation.
X_train = demo["train"]["X"]
y_train = demo["train"]["y"]

X_val = demo["validation"]["X"]
y_val = demo["validation"]["y"]

naive_demo = naive_saisonniere(demo["meta_validation"], consommations)
exemple_r06a = demo["meta_validation"].atc3.eq("R06A")
exemple = demo["meta_validation"].loc[exemple_r06a, ["origine_mois", "cible_mois", "dernier_mois_medicam"]].copy()
exemple["mois_reference"] = naive_demo.loc[exemple_r06a.to_numpy(), "mois_utilise"].to_numpy()
exemple["prevision_boites"] = naive_demo.loc[exemple_r06a.to_numpy(), "prediction_boites"].to_numpy()
display(exemple.head(3).reset_index(drop=True))

# Cellule 6
# Aplatir les fenêtres déjà préparées ; aucun nouveau scaler n'est calculé.
def vectoriser(lot):
    historique = lot["X"].flatten(start_dim=1)
    classes = nn.functional.one_hot(lot["atc3_id"], num_classes=16).float()
    horizons = torch.column_stack([lot["horizon"], lot["horizon_from_last_observed"]]).float()
    return torch.cat([historique, lot["future_calendar"], classes, horizons], dim=1)


def ajuster_ridge(x, y):
    # Construire le modèle avec les paramètres retenus.
    modele = Ridge(alpha=reglages["ridge_alpha"], solver=reglages["ridge_solver"])
    with threadpool_limits(limits=reglages["threads_cpu"]):
        # Ajuster les coefficients uniquement sur l’entraînement.
        modele.fit(x.numpy(), y.numpy().ravel())
    return modele


x_train = vectoriser(demo["train"])
x_validation = vectoriser(demo["validation"])
# Donner un nom explicite aux vecteurs existants, sans les recopier.
X_train_vecteurs = x_train
X_val_vecteurs = x_validation

# Entraîner Ridge, puis prédire sur la validation.
ridge_demo = ajuster_ridge(X_train_vecteurs, y_train)
pred_ridge_demo = ridge_demo.predict(X_val_vecteurs.numpy())
print("Ridge :", len(x_train), "exemples d'entraînement ;", x_train.shape[1], "entrées par exemple.")

# Cellule 8
def creer_mlp(nombre_entrees):
    return nn.Sequential(
        nn.Linear(nombre_entrees, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
    )


def entrainer_mlp(x_train, y_train, x_val, y_val):
    # Construire le réseau et préparer son apprentissage.
    torch.manual_seed(reglages["graine"])
    modele = creer_mlp(x_train.shape[1])
    optimiseur = torch.optim.Adam(modele.parameters(), lr=reglages["learning_rate"])
    perte = nn.MSELoss()
    meilleur, attente, historique = float("inf"), 0, []
    for epoque in range(1, reglages["epochs_max"] + 1):
        # Entraîner avec les mini-lots issus de x_train et y_train.
        modele.train()
        ordre = torch.randperm(len(x_train))
        for indices in ordre.split(reglages["batch_size"]):
            optimiseur.zero_grad()
            erreur = perte(modele(x_train[indices]), y_train[indices])
            erreur.backward()
            optimiseur.step()
        # Mesurer la loss de validation sans calculer de gradients.
        modele.eval()
        with torch.no_grad():
            train_mse = float(perte(modele(x_train), y_train))
            val_mse = float(perte(modele(x_val), y_val))
        historique.append({"epoque": epoque, "train_mse": train_mse, "val_mse": val_mse})
        # Mémoriser les meilleurs poids selon la validation.
        if val_mse < meilleur:
            meilleur, attente = val_mse, 0
            meilleurs_poids = copy.deepcopy(modele.state_dict())
        else:
            attente += 1
        if attente >= reglages["patience"]:
            break
    # Restaurer les poids retenus par l’arrêt anticipé.
    modele.load_state_dict(meilleurs_poids)
    modele.eval()
    return modele, pd.DataFrame(historique)


mlp_demo, histoire_demo = entrainer_mlp(
    X_train_vecteurs, y_train, X_val_vecteurs, y_val
)
# Prédire sur la validation avec le modèle entraîné.
with torch.no_grad():
    pred_mlp_demo = mlp_demo(X_val_vecteurs).numpy().ravel()

# Cellule 9
# Observer l'apprentissage sur le cas d'exemple.
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(histoire_demo.epoque, histoire_demo.train_mse, label="Entraînement")
ax.plot(histoire_demo.epoque, histoire_demo.val_mse, label="Validation")
ax.axvline(histoire_demo.loc[histoire_demo.val_mse.idxmin(), "epoque"], color="grey", linestyle="--", label="Poids retenus")
ax.set(xlabel="Époque", ylabel="MSE sur la cible normalisée", title="MLP : essentielle, fenêtre 12, horizon 1, retard 3")
ax.legend()
plt.tight_layout()
plt.savefig(SORTIE / "figures/apprentissage_exemple.png", dpi=140)
plt.show()

# Cellule 12
# Répéter la même expérience, en réutilisant les modèles du cas d'exemple.
grille = index_lots.loc[index_lots.jeu.eq("train")].sort_values(
    ["configuration", "retard_medicam", "fenetre", "horizon"]
)
previsions, descriptions = [], []
for cas in grille.itertuples():
    est_demo = (cas.configuration, cas.fenetre, cas.horizon, cas.retard_medicam) == ("essentielle", 12, 1, 3)
    donnees = demo if est_demo else charger_cas(ENTREE, index_lots, metadonnees, cas)
    xt, xv = vectoriser(donnees["train"]), vectoriser(donnees["validation"])
    ridge = ridge_demo if est_demo else ajuster_ridge(xt, donnees["train"]["y"])
    if est_demo:
        mlp, histoire = mlp_demo, histoire_demo
    else:
        mlp, histoire = entrainer_mlp(xt, donnees["train"]["y"], xv, donnees["validation"]["y"])
    with torch.no_grad():
        prediction_mlp = mlp(xv).numpy().ravel()
    naive = naive_saisonniere(donnees["meta_validation"], consommations)
    table, description = enregistrer_cas(
        SORTIE, cas, donnees, ridge, mlp, histoire, naive,
        ridge.predict(xv.numpy()), prediction_mlp, pretraitements, reglages,
    )
    previsions.append(table)
    descriptions.append(description)
previsions = pd.concat(previsions, ignore_index=True)
print(len(descriptions), "cas comparés sur la validation ;", len(descriptions), "Ridge et", len(descriptions), "MLP sauvegardés.")

# Cellule 14
def mesurer(table):
    reel = table.observe_boites.to_numpy(dtype=float)
    predit = table.prediction_boites.to_numpy(dtype=float)
    return pd.Series({
        "MAE": mean_absolute_error(reel, predit),
        "RMSE": np.sqrt(mean_squared_error(reel, predit)),
        "WAPE": 100 * np.abs(reel - predit).sum() / np.abs(reel).sum(),
        "exemples": len(table), "mois_cibles": table.cible_mois.nunique(),
    })


# Garder chaque configuration, fenêtre, horizon et retard dans son propre groupe.
clefs = ["modele", "configuration", "fenetre", "horizon", "retard_medicam"]
metriques = previsions.groupby(clefs).apply(mesurer).reset_index()
par_classe = previsions.groupby(clefs + ["atc3"]).apply(mesurer).reset_index()
macro = par_classe.groupby(clefs).WAPE.mean().rename("WAPE_moyen_classes").reset_index()
metriques = metriques.merge(macro, on=clefs)
metriques["methode"] = metriques.modele + " · " + metriques.configuration
metriques.loc[metriques.modele.eq("Naïf saisonnier"), "methode"] = "Naïf saisonnier"
comparatif = metriques.drop_duplicates(["retard_medicam", "fenetre", "horizon", "methode"]).pivot(
    index=["retard_medicam", "fenetre", "horizon"], columns="methode", values="WAPE"
).reset_index()

# Lire les métriques sur le cas de présentation fixé avant l'entraînement.
focus = metriques.query("retard_medicam == 3 and fenetre == 12").drop_duplicates(["horizon", "methode"])
display(focus[["horizon", "methode", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]].sort_values(
    ["horizon", "WAPE"]
).round({"MAE": 0, "RMSE": 0, "WAPE": 2, "WAPE_moyen_classes": 2}).reset_index(drop=True))

# Cellule 15
# Comparer les configurations sans mélanger les scénarios de publication.
display(comparatif.round(2))

# Observer les différences entre les 16 classes, à horizon 1 et retard 3.
classes_focus = par_classe.query("retard_medicam == 3 and fenetre == 12 and horizon == 1").copy()
classes_focus["methode"] = classes_focus.modele + " · " + classes_focus.configuration
classes_focus.loc[classes_focus.modele.eq("Naïf saisonnier"), "methode"] = "Naïf saisonnier"
display(classes_focus.drop_duplicates(["atc3", "methode"]).pivot(
    index="atc3", columns="methode", values="WAPE"
).round(2))

# Cellule 16
# Visualiser R06A avec les trois méthodes, sur les mêmes mois cibles.
courbes = previsions.query(
    "configuration == 'essentielle' and fenetre == 12 and horizon == 1 "
    "and retard_medicam == 3 and atc3 == 'R06A'"
)
fig, ax = plt.subplots(figsize=(10, 3.5))
reel = courbes.drop_duplicates("cible_mois").sort_values("cible_mois")
ax.plot(reel.cible_mois, reel.observe_boites / 1e6, color="black", marker="o", label="Observé")
for nom, table in courbes.groupby("modele"):
    table = table.sort_values("cible_mois")
    ax.plot(table.cible_mois, table.prediction_boites / 1e6, marker=".", label=nom)
ax.set(title="R06A : validation, essentielle, fenêtre 12, horizon 1, retard 3", ylabel="Millions de boîtes", xlabel="Mois cible")
ax.legend()
plt.tight_layout()
plt.savefig(SORTIE / "figures/previsions_r06a.png", dpi=140)
plt.show()

# Cellule 18
# Enregistrer les résultats et leur provenance, sans recopier les données du notebook 10.
supports = [
    "Machine-Learning/Part1/Alyra-intro-ML.ipynb",
    "Machine-Learning/Evaluation/Evaluation_regression.ipynb",
    "Deep-Learning/Live_1/2_simple_ann.ipynb",
    "Deep-Learning/Live_2/Alyra - RNN_LSTM_GRU_Series_Temporelles.ipynb",
]
manifeste = finaliser_exports(
    RACINE, ENTREE, SORTIE, previsions, metriques, par_classe, comparatif,
    descriptions, reglages, supports,
)
print("Modèles, prévisions de validation et métriques enregistrés dans", SORTIE.relative_to(RACINE))
