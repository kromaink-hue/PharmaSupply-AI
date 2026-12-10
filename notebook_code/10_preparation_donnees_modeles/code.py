

# Fenêtres temporelles
## Base mensuelle consolidée

# Cellule 1
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset
from IPython.display import display
from pharmasupply.pharmademand.notebook10 import charger_preparation10

# Charger les références et les transformations déjà enregistrées.
RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
preparation = charger_preparation10(RACINE)
DOSSIER = preparation["dossier"]
parametres = preparation["parametres"]
pretraitements = preparation["pretraitements"]
base = pd.read_parquet(preparation["source09"] / "base_historique_commune.parquet")
metadonnees = pd.read_parquet(DOSSIER / "metadonnees_fenetres.parquet")

## Profils de 10 et 16 variables

# Cellule 2
# Retrouver les colonnes sélectionnées, sans modifier la consolidation.
configurations = pretraitements["configurations"]
calendrier = parametres["calendrier_futur"]
essentielles = configurations["essentielle"]
display(pd.DataFrame([
    {"Configuration": nom, "Variables externes": len(colonnes), "Historique Medic’AM": 1}
    for nom, colonnes in configurations.items()
]))

## Découpage temporel
### Conditions de comparaison

# Cellule 3
# Afficher les périodes conservées et leurs pauses de publication.
decoupage = pd.read_parquet(DOSSIER / "decoupage_chronologique.parquet")
periodes = decoupage[["periode", "debut_cible", "fin_cible"]].copy()
periodes["periode"] = periodes.periode.replace({
    "train": "Entraînement", "validation": "Validation", "test": "Test",
    "pause_train_validation": "Pause", "pause_validation_test": "Pause",
})
display(periodes.rename(columns={
    "periode": "Ensemble", "debut_cible": "Premier mois cible", "fin_cible": "Dernier mois cible"
}))

# Compter les mois de validation, sans répéter les fenêtres et les 16 classes.
validation = metadonnees.query("jeu == 'validation' and retard_medicam == 3")
validation_saison = validation.groupby("horizon").cible_mois.agg(
    premier_mois="min", dernier_mois="max", mois_distincts="nunique"
)
display(validation_saison)

## Normalisation et masques

# Cellule 4
# Illustrer une transformation déjà ajustée sur l'entraînement.
variable = "meteo_tm_groupes_panel_variable"
traces = pd.read_parquet(DOSSIER / "traces_ajustement_scalers.parquet")
periode_fit = traces.set_index("variable").loc[variable]
temperature = base.drop_duplicates("periode").set_index("periode")[variable]
temperature = temperature.loc[periode_fit.debut_fit:periode_fit.fin_fit]
scaler_temperature = pretraitements["scalers_x"][variable]
temperature_normalisee = scaler_temperature.transform(temperature.to_numpy().reshape(-1, 1))[:, 0]

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].plot(temperature.index, temperature)
axes[0].set(title="Température d'entraînement", ylabel="°C", xlabel="Mois")
axes[1].plot(temperature.index, temperature_normalisee)
axes[1].set(title="Après StandardScaler", ylabel="Valeur sans unité", xlabel="Mois")
plt.tight_layout()
plt.show()

# Cellule 5
# Transformer trois consommations connues, puis retrouver les boîtes.
boites = base.loc[
    base.atc3.eq("R06A") & base.periode.le("2021-12-01")
].sort_values("periode").nombre_boites.head(3).to_numpy().reshape(-1, 1)
scaler_r06a = pretraitements["scalers_y_par_atc3"]["R06A"]
z = scaler_r06a.transform(np.log1p(boites))
retour_boites = np.expm1(scaler_r06a.inverse_transform(z))
display(pd.DataFrame({
    "Boîtes": boites.ravel(), "Valeur normalisée": z.ravel(),
    "Retour en boîtes": retour_boites.ravel().round(0),
}))

## Fenêtres de 12 et 24 mois

# Cellule 6
# Comparer les deux fenêtres pour une même origine de prévision.
cas_r06a = metadonnees.query(
    "jeu == 'train' and atc3 == 'R06A' "
    "and horizon == 1 and retard_medicam == 3"
)
cas_r06a = cas_r06a.loc[cas_r06a.origine_mois.eq(pd.Timestamp("2020-12-01"))].sort_values("fenetre")
comparaison = cas_r06a[[
    "fenetre", "debut_fenetre", "fin_fenetre", "dernier_mois_medicam", "cible_mois"
]].copy()
comparaison["mois_MedicAM_accessibles"] = comparaison.fenetre - 3
display(comparaison.rename(columns={
    "fenetre": "Fenêtre", "debut_fenetre": "Début", "fin_fenetre": "Fin",
    "dernier_mois_medicam": "Dernier Medic’AM connu", "cible_mois": "Cible",
    "mois_MedicAM_accessibles": "Consommations connues",
}).reset_index(drop=True))
exemple = cas_r06a.loc[cas_r06a.fenetre.eq(12)].iloc[0]

# Cellule 7
# Charger les séries normalisées et ne montrer que les consommations accessibles.
series_train = pd.read_parquet(DOSSIER / "series_preparees/essentielle_train.parquet")
r06a = series_train.query("atc3 == 'R06A'").set_index("periode").sort_index()
historique = r06a.loc[exemple.debut_fenetre:exemple.fin_fenetre]
medicam_accessible = historique.index <= exemple.dernier_mois_medicam
display(pd.DataFrame({
    "Mois historique": historique.index.strftime("%Y-%m"),
    "Boîtes connues à l'origine": historique.y_boites.where(medicam_accessible).to_numpy(),
    "Medic’AM disponible": medicam_accessible,
}))

# Cellule 8
# Aligner les valeurs et les deux types de masques sur les mêmes mois.
colonnes = ["y_normalise"] + essentielles
valeurs = historique[colonnes].to_numpy(dtype=np.float32, copy=True)
masques_sauves = pd.read_parquet(DOSSIER / "series_preparees/essentielle_train_masques.parquet")
masques_r06a = masques_sauves.query("atc3 == 'R06A'").set_index("periode")
manque_source = np.column_stack([
    np.zeros(len(historique), dtype=bool),
    masques_r06a.loc[historique.index, essentielles].to_numpy(dtype=bool),
])
non_disponible = np.zeros_like(manque_source)
non_disponible[:, 0] = ~medicam_accessible
masque = manque_source | non_disponible
valeurs[masque] = np.nan

# Encoder les places absentes sans reconstruire une observation.
encodeur = pretraitements["imputers_techniques"]["essentielle"]
valeurs_codees = encodeur.transform(valeurs).astype(np.float32)
X_numpy = np.concatenate([valeurs_codees, masque.astype(np.float32)], axis=1)[None, :, :]
y_numpy = r06a.loc[[exemple.cible_mois], ["y_normalise"]].to_numpy(dtype=np.float32, copy=True)
calendrier_numpy = r06a.loc[[exemple.cible_mois], calendrier].to_numpy(dtype=np.float32, copy=True)

## Tenseurs PyTorch

# Cellule 9
# Convertir une fenêtre, sa cible et son calendrier futur.
X = torch.from_numpy(X_numpy)
y = torch.from_numpy(y_numpy)
calendrier_futur = torch.from_numpy(calendrier_numpy)
atc3_id = torch.tensor([exemple.atc3_id], dtype=torch.int64)
print("Exemple R06A : X", tuple(X.shape), "; y", tuple(y.shape),
      "; calendrier futur", tuple(calendrier_futur.shape))

# Cellule 10
# Réutiliser le lot complet correspondant, sans le recréer ni l'écraser.
index_lots = pd.read_parquet(DOSSIER / "index_sequences.parquet")
reference_lot = index_lots.query(
    "configuration == 'essentielle' and jeu == 'train' and fenetre == 12 "
    "and horizon == 1 and retard_medicam == 3"
).iloc[0]
lot = torch.load(DOSSIER / reference_lot.fichier, map_location="cpu", weights_only=True)
# Nommer les entrées et les cibles du lot, sans copie de tenseur.
X_train = lot["X"]
y_train = lot["y"]

dataset = TensorDataset(X_train, lot["future_calendar"], lot["atc3_id"], y_train)
print("Lot d'entraînement :", len(dataset), "séquences ; X", tuple(X_train.shape))

# Les effectifs sont identiques pour les deux configurations et les trois retards.
dimensions = pd.read_parquet(DOSSIER / "dimensions_sequences.parquet")
effectifs = dimensions.query("configuration == 'essentielle' and retard_medicam == 3")
display(effectifs[["fenetre", "horizon", "train", "validation", "test"]].reset_index(drop=True))

### Dimensions des ensembles

# Cellule 11
# Charger les lots de validation et de test déjà préparés, sans les transformer.
references_formes = index_lots.query(
    "configuration == 'essentielle' and fenetre == 12 and horizon == 1 and retard_medicam == 3"
).set_index("jeu")
lot_val = torch.load(DOSSIER / references_formes.loc["validation", "fichier"], map_location="cpu", weights_only=True)
lot_test = torch.load(DOSSIER / references_formes.loc["test", "fichier"], map_location="cpu", weights_only=True)

X_val = lot_val["X"]
y_val = lot_val["y"]

X_test = lot_test["X"]
y_test = lot_test["y"]

# Afficher seulement les dimensions, sans évaluer le test.
display(pd.DataFrame([
    {"Ensemble": "Entraînement", "Entrées": "X_train", "Dimensions X": tuple(X_train.shape), "Cibles": "y_train", "Dimensions y": tuple(y_train.shape)},
    {"Ensemble": "Validation", "Entrées": "X_val", "Dimensions X": tuple(X_val.shape), "Cibles": "y_val", "Dimensions y": tuple(y_val.shape)},
    {"Ensemble": "Test réservé", "Entrées": "X_test", "Dimensions X": tuple(X_test.shape), "Cibles": "y_test", "Dimensions y": tuple(y_test.shape)},
]))
## Lots de comparaison

