

# GRU de référence
## Séquences et références

# Cellule 1
from pathlib import Path
import copy
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from IPython.display import display
from pharmasupply.pharmademand.premiers_modeles import charger_cas
from pharmasupply.pharmademand.gru_base import charger_references12, sauvegarder_gru, finaliser_gru12, verifier_cohortes

# Charger les lots existants et fixer les mêmes réglages pour tous les GRU.
RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
references = charger_references12(RACINE)
ENTREE = references["dossier"]
pretraitements = references["pretraitements"]
index_lots = pd.read_parquet(ENTREE / "index_sequences.parquet")
metadonnees = pd.read_parquet(ENTREE / "metadonnees_fenetres.parquet")
reglages = {"graine": 42, "batch_size": 32, "epochs_max": 100, "patience": 10,
            "learning_rate": 0.001, "loss": "MSELoss", "optimiseur": "Adam",
            "threads_cpu": 1, "num_layers": 1, "tailles_comparees": [16, 32, 64]}
torch.set_num_threads(reglages["threads_cpu"])
torch.use_deterministic_algorithms(True)
SORTIE = RACINE / "data/processed" / ("gru_base_12_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
SORTIE.mkdir()
for nom in ["modeles", "apprentissages", "figures"]:
    (SORTIE / nom).mkdir()

## Séquence R06A

# Cellule 2
# Charger le cas de comparaison demandé : essentielle, 12 mois, horizon 1, retard 3.
cas_pilote = index_lots.query(
    "jeu == 'train' and configuration == 'essentielle' and fenetre == 12 "
    "and horizon == 1 and retard_medicam == 3"
).iloc[0]
pilote = charger_cas(ENTREE, index_lots, metadonnees, cas_pilote)

# Nommer les entrées et les cibles du cas pilote.
X_train = pilote["train"]["X"]
y_train = pilote["train"]["y"]

X_val = pilote["validation"]["X"]
y_val = pilote["validation"]["y"]

meta = pilote["meta_train"]
position = int(meta.index[meta.atc3.eq("R06A") & meta.origine_mois.eq(pd.Timestamp("2020-12-01"))][0])
exemple = meta.iloc[position]
mois = pd.date_range(exemple.debut_fenetre, exemple.fin_fenetre, freq="MS")
display(pd.DataFrame({
    "Mois": mois.strftime("%Y-%m"),
    "Medic’AM normalisé": X_train[position, :, 0].numpy(),
    "Encore indisponible": pilote["train"]["mask_unavailable"][position, :, 0].numpy(),
}))
print("Entrée du GRU, cas pilote :", tuple(X_train.shape))

## Architecture du GRU

# Cellule 3
class GRUBase(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)
        self.sortie = nn.Linear(hidden_size + 5 + 16 + 2, 1)

    def forward(self, sequence, calendrier, atc3_id, horizons):
        representations, _ = self.gru(sequence)
        derniere = representations[:, -1, :]
        classes = nn.functional.one_hot(atc3_id, num_classes=16).float()
        contexte = torch.cat([derniere, calendrier, classes, horizons], dim=1)
        return self.sortie(contexte)


def creer_loader(lot, melanger=False):
    horizons = torch.column_stack([lot["horizon"], lot["horizon_from_last_observed"]]).float()
    # Associer les séquences et les cibles aux informations complémentaires.
    donnees = TensorDataset(lot["X"], lot["future_calendar"], lot["atc3_id"], horizons, lot["y"])
    generateur = torch.Generator().manual_seed(reglages["graine"])
    return DataLoader(donnees, batch_size=reglages["batch_size"], shuffle=melanger,
                      generator=generateur, num_workers=0)

## Apprentissage et arrêt anticipé

# Cellule 4
def predire_gru(modele, loader):
    # Prédire sans modifier les poids ni calculer de gradients.
    modele.eval()
    predictions = []
    with torch.no_grad():
        for sequence, calendrier, classes, horizons, _ in loader:
            predictions.append(modele(sequence, calendrier, classes, horizons))
    return torch.cat(predictions).numpy().ravel()


def entrainer_gru(donnees, hidden_size):
    # Construire le GRU et les DataLoader à partir des lots transmis.
    torch.manual_seed(reglages["graine"])
    modele = GRUBase(donnees["train"]["X"].shape[-1], hidden_size).to("cpu")
    optimiseur = torch.optim.Adam(modele.parameters(), lr=reglages["learning_rate"])
    perte = nn.MSELoss()
    train = creer_loader(donnees["train"], melanger=True)
    validation = creer_loader(donnees["validation"])
    meilleur, attente, historique = float("inf"), 0, []
    debut = time.perf_counter()
    for epoque in range(1, reglages["epochs_max"] + 1):
        # Entraîner : sequence vient de X_train et cible de y_train pour le pilote.
        modele.train()
        somme_train = 0.0
        for sequence, calendrier, classes, horizons, cible in train:
            optimiseur.zero_grad()
            erreur = perte(modele(sequence, calendrier, classes, horizons), cible)
            erreur.backward()
            optimiseur.step()
            somme_train += float(erreur.detach()) * len(cible)
        # Valider : le loader garde l’ordre de X_val et y_val, sans gradient.
        predit = predire_gru(modele, validation)
        val_mse = float(np.mean((predit - donnees["validation"]["y"].numpy().ravel()) ** 2))
        historique.append({"epoque": epoque, "train_mse": somme_train / len(train.dataset), "val_mse": val_mse})
        # Retenir le minimum de loss et compter les époques sans amélioration.
        if val_mse < meilleur:
            meilleur, attente = val_mse, 0
            meilleurs_poids = copy.deepcopy(modele.state_dict())
        else:
            attente += 1
        if attente >= reglages["patience"]:
            break
    # Restaurer les meilleurs poids avant les prédictions finales.
    modele.load_state_dict(meilleurs_poids)
    modele.eval()
    return modele, pd.DataFrame(historique), time.perf_counter() - debut


def mesurer(table):
    reel, predit = table.observe_boites.to_numpy(dtype=float), table.prediction_boites.to_numpy(dtype=float)
    return pd.Series({"MAE": mean_absolute_error(reel, predit),
                      "RMSE": np.sqrt(mean_squared_error(reel, predit)),
                      "WAPE": 100 * np.abs(reel - predit).sum() / np.abs(reel).sum(),
                      "exemples": len(table), "mois_cibles": table.cible_mois.nunique()})

## Tailles de 16, 32 et 64 unités

# Cellule 5
# Entraîner réellement les trois tailles, avec le même protocole.
candidats, lignes_architectures = {}, []
for taille in reglages["tailles_comparees"]:
    modele, histoire, secondes = entrainer_gru(pilote, taille)
    # Prédire sur X_val ; les métriques utilisent les boîtes correspondant à y_val.
    prediction = predire_gru(modele, creer_loader(pilote["validation"]))
    table, description = sauvegarder_gru(
        SORTIE, cas_pilote, pilote, modele, histoire, prediction,
        pretraitements, secondes, role="comparaison_architectures",
    )
    scores = mesurer(table).to_dict()
    scores["WAPE_moyen_classes"] = table.groupby("atc3").apply(mesurer).WAPE.mean()
    lignes_architectures.append({**description, **scores})
    candidats[taille] = {"modele": modele, "histoire": histoire, "previsions": table, "description": description}
architectures = pd.DataFrame(lignes_architectures)
choix = architectures.sort_values(["WAPE", "parametres", "secondes"]).iloc[0]
taille_retenue = int(choix.hidden_size)
architectures["retenu"] = architectures.hidden_size.eq(taille_retenue)
display(architectures[["hidden_size", "parametres", "epoque_retenue", "epochs_effectuees", "secondes"]].round({"secondes": 1}))
display(architectures[["hidden_size", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes", "retenu"]].round(2))
print("Taille retenue selon le WAPE :", taille_retenue)

# Cellule 6
# Comparer les courbes sur les mêmes cibles normalisées.
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for taille, candidat in candidats.items():
    histoire = candidat["histoire"]
    axes[0].plot(histoire.epoque, histoire.train_mse, label=f"{taille} unités")
    axes[1].plot(histoire.epoque, histoire.val_mse, label=f"{taille} unités")
    meilleur = histoire.loc[histoire.val_mse.idxmin()]
    axes[1].scatter(meilleur.epoque, meilleur.val_mse, s=25)
for ax, titre in zip(axes, ["Entraînement : moyenne des mini-lots", "Validation : poids en fin d'époque"]):
    ax.set(xlabel="Époque", ylabel="MSE normalisée", title=titre)
    ax.legend()
plt.tight_layout()
plt.savefig(SORTIE / "figures/comparaison_architectures.png", dpi=140)
plt.show()

## Résultats sur les 36 cas

# Cellule 7
# Garder le pilote retenu et entraîner une fois les autres cas.
grille = index_lots.loc[index_lots.jeu.eq("train")].sort_values(
    ["configuration", "retard_medicam", "fenetre", "horizon"]
)
previsions_gru, modeles = [], []
for cas in grille.itertuples():
    est_pilote = (cas.configuration, cas.fenetre, cas.horizon, cas.retard_medicam) == ("essentielle", 12, 1, 3)
    if est_pilote:
        retenu = candidats[taille_retenue]
        table, description = retenu["previsions"], retenu["description"]
    else:
        donnees = charger_cas(ENTREE, index_lots, metadonnees, cas)
        modele, histoire, secondes = entrainer_gru(donnees, taille_retenue)
        prediction = predire_gru(modele, creer_loader(donnees["validation"]))
        table, description = sauvegarder_gru(
            SORTIE, cas, donnees, modele, histoire, prediction,
            pretraitements, secondes, role="grille",
        )
    previsions_gru.append(table)
    modeles.append(description)
previsions_gru = pd.concat(previsions_gru, ignore_index=True)
print("36 cas disponibles ; taille cachée fixée à", taille_retenue, "; pilote réutilisé.")

## Comparaison aux références

# Cellule 8
# Comparer uniquement les cohortes communes aux quatre modèles.
verifier_cohortes(previsions_gru, references["previsions11"])
colonnes = ["cas_id", "sample_id", "modele", "configuration", "fenetre", "horizon",
            "retard_medicam", "atc3", "cible_mois", "observe_boites", "prediction_boites"]
previsions = pd.concat([
    references["previsions11"][colonnes], previsions_gru[colonnes]
], ignore_index=True)
clefs = ["configuration", "fenetre", "horizon", "retard_medicam"]
metriques = previsions.groupby(clefs + ["modele"]).apply(mesurer).reset_index()
par_classe = previsions.groupby(clefs + ["modele", "atc3"]).apply(mesurer).reset_index()
macro = par_classe.groupby(clefs + ["modele"]).WAPE.mean().rename("WAPE_moyen_classes").reset_index()
metriques = metriques.merge(macro, on=clefs + ["modele"])
comparatif = metriques.pivot(index=clefs, columns="modele", values="WAPE").reset_index()

# Calculer les gains séparément face à chaque référence.
def calculer_gains(scores, groupes):
    gru = scores.loc[scores.modele.eq("GRU")].drop(columns="modele")
    autres = scores.loc[~scores.modele.eq("GRU")]
    gains = autres.merge(gru, on=groupes, suffixes=("_reference", "_GRU"), validate="many_to_one")
    gains["gain_WAPE_points"] = gains.WAPE_reference - gains.WAPE_GRU
    return gains


gains = calculer_gains(metriques, clefs)
gains_classes = calculer_gains(par_classe, clefs + ["atc3"])
comparatif["gain_vs_MLP_points"] = comparatif.MLP - comparatif.GRU
comparatif["gain_vs_naif_points"] = comparatif["Naïf saisonnier"] - comparatif.GRU
display(comparatif.round(2))

# Cellule 9
# Lire aussi les erreurs en boîtes sur le cas de présentation.
focus = metriques.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3")
display(focus[["horizon", "modele", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]].sort_values(
    ["horizon", "WAPE"]
).round({"MAE": 0, "RMSE": 0, "WAPE": 2, "WAPE_moyen_classes": 2}).reset_index(drop=True))

# Repérer les gains par ATC3 aux trois horizons ; positif signifie une amélioration.
classes_focus = gains_classes.query(
    "configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 "
    "and modele in ['MLP', 'Naïf saisonnier']"
)
display(classes_focus.pivot(
    index="atc3", columns=["modele", "horizon"], values="gain_WAPE_points"
).round(2))

# Cellule 10
# Visualiser R06A sur les mêmes mois, sans réentraîner les modèles 11.
courbes = previsions.query(
    "configuration == 'essentielle' and fenetre == 12 and horizon == 1 "
    "and retard_medicam == 3 and atc3 == 'R06A'"
)
fig, ax = plt.subplots(figsize=(10, 3.5))
observe = courbes.drop_duplicates("cible_mois").sort_values("cible_mois")
ax.plot(observe.cible_mois, observe.observe_boites / 1e6, color="black", marker="o", label="Observé")
for nom, table in courbes.groupby("modele"):
    table = table.sort_values("cible_mois")
    ax.plot(table.cible_mois, table.prediction_boites / 1e6, marker=".", label=nom)
ax.set(title=f"R06A : essentielle, fenêtre 12, horizon 1, retard 3 — GRU {taille_retenue}",
       xlabel="Mois cible", ylabel="Millions de boîtes")
ax.legend()
plt.tight_layout()
plt.savefig(SORTIE / "figures/previsions_r06a.png", dpi=140)
plt.show()

# Cellule 11
# Sauvegarder seulement les nouveaux modèles et les résultats nécessaires.
tables = {
    "comparaison_architectures": architectures.drop(columns="fichiers_entree"),
    "previsions_architectures": pd.concat([c["previsions"] for c in candidats.values()], ignore_index=True),
    "previsions_gru_validation": previsions_gru,
    "metriques_comparaison": metriques, "metriques_par_atc3": par_classe,
    "comparatif_wape": comparatif, "gains_par_cas": gains, "gains_par_atc3": gains_classes,
}
manifeste = finaliser_gru12(
    RACINE, references, SORTIE, tables, modeles,
    architectures.to_dict(orient="records"), reglages, taille_retenue,
)
print("GRU, historiques d'apprentissage, prévisions et comparaisons enregistrés dans", SORTIE.relative_to(RACINE))
## Résultats du GRU

