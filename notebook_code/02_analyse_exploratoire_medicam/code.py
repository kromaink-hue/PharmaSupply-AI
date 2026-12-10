

# Consommations et saisonnalité
## Configuration

# Cellule 1
# Bibliothèques et accès aux données
from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from pharmasupply.ingestion.medicam import CLASSES, sha256

# Rechercher la configuration dans le dossier courant et ses parents
candidats = [Path.cwd(), *Path.cwd().parents]
# Repérer la racine du projet à partir de sa configuration
RACINE = next(
    (p for p in candidats if (p / "pyproject.toml").is_file()),
    None,
)
if RACINE is None:
    raise RuntimeError("Ouvrir le notebook depuis le projet PharmaSupply_AI.")

# Choisir la classe ATC3 utilisée pour l’analyse détaillée
CLASSE_ETUDIEE = "R06A"  # Classe de référence : antihistaminiques à usage systémique.
# Vérifier la cohérence des données avant de poursuivre
assert CLASSE_ETUDIEE in CLASSES
plt.rcParams.update({"figure.figsize": (12, 4), "axes.grid": True, "grid.alpha": 0.25})

# Afficher les informations utiles à la lecture des résultats
print("Python :", sys.version.split()[0])


print("Classe étudiée :", CLASSE_ETUDIEE)

## Chargement

# Cellule 2
# Charger le lot et conserver son empreinte
LOT_CHOISI = "medicam_20261104T161143750368Z"
# Repérer les dossiers de données déjà consolidées
processed = RACINE / "data" / "processed"
# Rechercher les lots contenant tous les fichiers nécessaires
lots = sorted(
    p
    for p in processed.glob("medicam_*")
    if all(
        (p / name).is_file()
        for name in ["medicam_atc3.parquet", "quality.json", "source_observations.parquet"]
    )
)
if not lots:
    raise FileNotFoundError("Aucun lot complet. Exécuter la CLI ingest-medicam depuis la racine.")

# Sélectionner le lot à analyser
lot = processed / LOT_CHOISI if LOT_CHOISI else lots[-1]
if lot not in lots:
    raise ValueError("Le lot demandé ne correspond pas à un lot complet du projet.")
# Construire le chemin du fichier de données
source = lot / "medicam_atc3.parquet"
# Conserver l’empreinte du fichier pour contrôler son intégrité
empreinte = sha256(source)
df = pd.read_parquet(source)
# Préparer le bilan des contrôles et des limites du lot
qualite = json.loads((lot / "quality.json").read_text(encoding="utf-8"))
# Convertir les périodes en dates utilisables dans les graphiques
df["date"] = pd.to_datetime(df["mois"], format="%Y-%m", errors="raise")

# Afficher les informations utiles à la lecture des résultats
print("Lot :", lot.name)
print("SHA-256 Parquet :", empreinte)
print("Dimensions :", df.shape)
# Afficher les 8 premières lignes du tableau
display(df[["mois", "atc3", "nombre_boites", "libelle_atc3"]].head(8))

## Qualité et couverture

# Cellule 3
# Contrôler les types, les volumes et les identifiants
colonnes_requises = {
    "mois",
    "atc3",
    "nombre_boites",
    "source_file",
    "source_sheet",
    "source_row",
    "source_column",
    "source_hash",
    "available_at",
    "available_at_quality",
}
# Vérifier la cohérence des données avant de poursuivre
assert colonnes_requises.issubset(df.columns)
assert not df.empty
assert set(df["atc3"]) == set(CLASSES)
assert df["atc3"].str.fullmatch(r"[A-Z][0-9]{2}[A-Z]").all()
assert not df.duplicated(["mois", "atc3"]).any()
# Sélectionner la colonne des quantités mensuelles
volumes = df["nombre_boites"]
# Vérifier la cohérence des données avant de poursuivre
assert pd.api.types.is_integer_dtype(volumes)
assert volumes.notna().all() and (volumes >= 0).all()
assert len(df) == qualite["observations"]

# Afficher les informations utiles à la lecture des résultats
print("Contrat vérifié sur", len(df), "observations réelles.")
print("Valeur minimale :", int(volumes.min()))
print("Valeur maximale :", int(volumes.max()))
print("Doublons mois/classe :", int(df.duplicated(["mois", "atc3"]).sum()))

# Cellule 4
# Comparer les dates observées au calendrier attendu
calendrier = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
# Rassembler les contrôles de continuité par classe
couverture = []
for classe in CLASSES:
    # Sélectionner et trier l’historique de la classe étudiée
    serie = df.loc[df["atc3"] == classe].sort_values("date")
    absents = calendrier.difference(pd.DatetimeIndex(serie["date"]))
    couverture.append(
        {
            "atc3": classe,
            "observations": len(serie),
            "debut": serie["mois"].min(),
            "fin": serie["mois"].max(),
            "mois_absents": len(absents),
        }
    )
# Rassembler les contrôles de continuité par classe
couverture = pd.DataFrame(couverture)
# Afficher le tableau des résultats sous la cellule
display(couverture)
# Vérifier la cohérence des données avant de poursuivre
assert couverture["mois_absents"].eq(0).all(), "Investiguer les mois absents avant la suite."

## Origine des données

# Cellule 5
# Importer les bibliothèques nécessaires à cette étape
from openpyxl import load_workbook

# Choisir une observation et vérifier sa source
observation = df.loc[df.atc3.eq(CLASSE_ETUDIEE)].sort_values("date").iloc[0]
# Retrouver le classeur d’origine de l’observation
source_excel = RACINE / "data" / "raw" / "medicam" / observation["source_file"]
# Vérifier la cohérence des données avant de poursuivre
assert sha256(source_excel) == observation["source_hash"]
# Ouvrir le classeur en lecture seule
classeur = load_workbook(source_excel, read_only=True, data_only=True)
try:
    # Lire la quantité dans la feuille et la cellule indiquées
    valeur_excel = (
        classeur[observation["source_sheet"]]
        .cell(row=int(observation["source_row"]), column=int(observation["source_column"]))
        .value
    )
finally:
    # Fermer la ressource après sa lecture ou son affichage
    classeur.close()
# Vérifier la cohérence des données avant de poursuivre
assert valeur_excel == observation["nombre_boites"]
# Afficher le tableau des résultats sous la cellule
display(
    observation[
        [
            "mois",
            "atc3",
            "nombre_boites",
            "source_file",
            "source_sheet",
            "source_row",
            "source_column",
        ]
    ].to_frame("preuve")
)
# Afficher les informations utiles à la lecture des résultats
print("Valeur Excel et empreinte source vérifiées.")

## Comparaisons annuelles

# Cellule 6
# Repérer les années complètes et préparer le dossier de résultats
df["annee"] = df.date.dt.year
# Extraire le mois pour comparer les profils saisonniers
df["mois_calendaire"] = df.date.dt.month
# Repérer les années possédant douze mois observés par classe
complets = df.groupby(["atc3", "annee"])["date"].transform("nunique").eq(12)
# Conserver uniquement les observations des années complètes
annuel = df.loc[complets].copy()
# Préparer un nouveau dossier de résultats horodaté
SORTIE = (
    RACINE
    / "reports"
    / ("medicam_eda_complete_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
)
# Créer le dossier de sortie sans remplacer un lot existant
SORTIE.mkdir(exist_ok=False)

## Évolution mensuelle

# Cellule 7
# Tracer les historiques en millions de boîtes
fig, axes = plt.subplots(4, 4, figsize=(18, 12), sharex=True)
for classe, ax in zip(CLASSES, axes.flat):
    # Sélectionner et trier l’historique de la classe étudiée
    serie = df.loc[df["atc3"] == classe].sort_values("date")
    ax.plot(serie["date"], serie["nombre_boites"] / 1_000_000, linewidth=1)
    ax.set_title(classe)
    ax.set_ylabel("Millions de boîtes")
fig.suptitle("Medic’AM : historiques mensuels nationaux", fontsize=16)
fig.autofmt_xdate()
fig.tight_layout()
# Afficher le graphique sous la cellule
plt.show()

## Volumes et variabilité

# Cellule 8
# Calculer les statistiques et les totaux des années complètes
statistiques = df.groupby("atc3")["nombre_boites"].agg(["count", "mean", "std", "min", "max"])
# Rapporter l’écart-type à la moyenne pour comparer la dispersion relative
statistiques["cv"] = statistiques["std"] / statistiques["mean"].replace(0, np.nan)
# Calculer les statistiques descriptives de chaque classe ATC3
statistiques = statistiques.reindex(CLASSES)
# Additionner les volumes des douze mois de chaque année complète
totaux_annuels = (
    annuel.groupby(["annee", "atc3"])["nombre_boites"]
    .sum()
    .unstack("atc3")
    .reindex(columns=CLASSES)
)
# Enregistrer les résultats dans le dossier de sortie
statistiques.to_csv(SORTIE / "statistiques_classes.csv")
totaux_annuels.to_csv(SORTIE / "totaux_annuels_complets.csv")
# Afficher le tableau des résultats sous la cellule
display(statistiques.round(3))

# Cellule 9
# Visualiser les tendances annuelles, avec une échelle propre à chaque classe
fig, axes = plt.subplots(4, 4, figsize=(17, 12), sharex=True)
for code_atc, ax in zip(CLASSES, axes.flat):
    ax.plot(totaux_annuels.index, totaux_annuels[code_atc] / 1e6)
    ax.set_title(code_atc)
    ax.set_ylabel("Millions de boîtes/an")
    ax.grid(alpha=0.25)
fig.suptitle("Tendances annuelles — années complètes, axes verticaux indépendants")
fig.tight_layout(rect=[0, 0, 1, 0.96])
# Enregistrer le graphique et conserver sa référence
fig.savefig(SORTIE / "01_tendances_annuelles.png", dpi=130)
# Afficher le graphique sous la cellule
plt.show()

## Saisonnalité

# Cellule 10
# Calculer les indices saisonniers par classe
moyennes_annuelles = annuel.groupby(["atc3", "annee"])["nombre_boites"].transform("mean")
# Ramener chaque année à une moyenne de référence de 100
annuel["indice_annuel"] = 100 * annuel.nombre_boites / moyennes_annuelles.replace(0, np.nan)
# Construire les profils saisonniers moyens par classe
profils = (
    annuel.groupby(["atc3", "mois_calendaire"])["indice_annuel"].mean().unstack().reindex(CLASSES)
)
# Enregistrer les résultats dans le dossier de sortie
profils.to_csv(SORTIE / "profils_saisonniers_base100.csv")

# Cellule 11
# Comparer les douze mois avec une même échelle de couleurs
fig, ax = plt.subplots(figsize=(12, 8))
# Centrer les indices saisonniers autour de leur référence de 100
ecarts = profils.to_numpy() - 100
# Définir une échelle de couleurs symétrique autour de la référence
amplitude = float(np.nanmax(np.abs(ecarts)))
image = ax.imshow(profils, aspect="auto", cmap="RdBu_r", vmin=100 - amplitude, vmax=100 + amplitude)
ax.set_xticks(
    range(12),
    ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"],
)
ax.set_yticks(range(16), profils.index)
ax.set_title("Profils saisonniers : chaque année complète a une moyenne de 100")
fig.colorbar(image, ax=ax, label="Indice moyen")
fig.tight_layout()
# Enregistrer le graphique et conserver sa référence
fig.savefig(SORTIE / "02_saisonnalite.png", dpi=130)
# Afficher le graphique sous la cellule
plt.show()

## Variations de R06A

# Cellule 12
# Sélectionner la classe étudiée et tracer les cinq dernières années
serie = df.loc[df.atc3.eq(CLASSE_ETUDIEE)].sort_values("date").copy()
# Limiter l’affichage aux cinq dernières années disponibles
zoom = serie.loc[serie.date >= serie.date.max() - pd.DateOffset(years=5)]
# Créer la figure et ses axes pour présenter les résultats
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(zoom.date, zoom.nombre_boites / 1_000_000)
ax.set(title=f"{CLASSE_ETUDIEE} : évolution récente", ylabel="Millions de boîtes", xlabel="Année")
fig.tight_layout()
# Enregistrer le graphique et conserver sa référence
fig.savefig(SORTIE / "06_zoom_classe_reference.png", dpi=130)
# Afficher le graphique sous la cellule
plt.show()

# Cellule 13
# Calculer les écarts annuels sans modifier les observations
serie_mensuelle = serie.set_index("date")["nombre_boites"].reindex(calendrier)
# Décaler la série de douze mois pour comparer les mêmes mois
reference_annuelle = serie_mensuelle.shift(12).replace(0, np.nan)
# Rassembler les variations calculées pour les examiner
variations = pd.DataFrame(
    {
        "nombre_boites": serie_mensuelle,
        "variation_annuelle_pct": 100 * (serie_mensuelle / reference_annuelle - 1),
    }
)
# Conserver les variations pour lesquelles une référence annuelle existe
a_examiner = variations.dropna(subset=["variation_annuelle_pct"]).copy()
# Classer les variations selon leur amplitude absolue
a_examiner["amplitude_pct"] = a_examiner["variation_annuelle_pct"].abs()
# Afficher le tableau des résultats sous la cellule
display(a_examiner.nlargest(10, "amplitude_pct"))
# Afficher les informations utiles à la lecture des résultats
print("Aucune observation supprimée ou corrigée.")

## Répétition du cycle annuel

# Cellule 14
# Calculer les autocorrélations des résidus aux principaux retards
autocorrelations = []
# Traiter séparément chaque groupe pour respecter sa période et son territoire
for atc, groupe in df.groupby("atc3"):
    # Préparer les valeurs numériques pour le calcul
    valeurs = groupe.sort_values("date").nombre_boites.reset_index(drop=True)
    t = np.arange(len(valeurs))
    # Retirer la tendance linéaire pour décrire la récurrence
    residus = valeurs - np.polyval(np.polyfit(t, valeurs, 1), t)
    autocorrelations.append(
        {"atc3": atc, **{f"acf_{h}": residus.autocorr(h) for h in [1, 6, 12, 24, 36]}}
    )
# Organiser les autocorrélations dans le même ordre que les classes
acf = pd.DataFrame(autocorrelations).set_index("atc3").reindex(CLASSES)
# Enregistrer les résultats dans le dossier de sortie
acf.to_csv(SORTIE / "autocorrelations_detrend.csv")
# Afficher le tableau des résultats sous la cellule
display(acf.round(3))

# Cellule 15
# Visualiser les retards de 12 et 24 mois
ax = acf[["acf_12", "acf_24"]].plot.bar(figsize=(13, 5))
ax.set(title="Récurrence annuelle après retrait de tendance", ylabel="Corrélation", ylim=(-1, 1))
ax.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
# Enregistrer le graphique et conserver sa référence
plt.savefig(SORTIE / "03_autocorrelations.png", dpi=130)
# Afficher le graphique sous la cellule
plt.show()

## Valeurs atypiques

# Cellule 16
# Repérer les écarts au profil habituel de chaque mois
groupes = annuel.groupby(["atc3", "mois_calendaire"])["nombre_boites"]
# Calculer le premier quartile de chaque groupe comparable
q1 = groupes.transform(lambda x: x.quantile(0.25))
# Calculer le troisième quartile de chaque groupe comparable
q3 = groupes.transform(lambda x: x.quantile(0.75))
# Calculer l’écart interquartile entre Q3 et Q1
iqr = q3 - q1
# Repérer les valeurs situées hors des bornes de la règle IQR
masque = (annuel.nombre_boites < q1 - 1.5 * iqr) | (annuel.nombre_boites > q3 + 1.5 * iqr)
# Conserver les observations signalées avec leur provenance
atypiques = annuel.loc[masque, ["mois", "atc3", "nombre_boites", "source_file"]].sort_values(
    ["atc3", "mois"]
)
# Enregistrer les résultats dans le dossier de sortie
atypiques.to_csv(SORTIE / "points_signales_iqr_mensuel.csv", index=False)
# Compter les observations signalées dans chaque classe
compte_atypiques = atypiques.groupby("atc3").size().reindex(CLASSES, fill_value=0)
# Afficher le tableau des résultats sous la cellule
display(compte_atypiques.rename("points_signales").to_frame())
# Afficher le tableau des résultats sous la cellule
display(atypiques.loc[atypiques.atc3.eq("R06A")])
# Afficher les informations utiles à la lecture des résultats
print("Aucune valeur supprimée ou imputée.")

## Comparaison des périodes

# Cellule 17
# Calculer les niveaux moyens et les écarts à la période de référence
periodes = annuel.loc[annuel.annee.between(2017, 2025)].copy()
periodes["periode"] = np.select(
    [periodes.annee <= 2019, periodes.annee <= 2022],
    ["2017-2019", "2020-2022"],
    default="2023-2025",
)
# Calculer le volume moyen de chaque classe dans chaque période
niveaux = periodes.groupby(["atc3", "periode"])["nombre_boites"].mean().unstack().reindex(CLASSES)
niveaux["ecart_2020_2022_pct"] = 100 * (niveaux["2020-2022"] / niveaux["2017-2019"] - 1)
niveaux["ecart_2023_2025_pct"] = 100 * (niveaux["2023-2025"] / niveaux["2017-2019"] - 1)
# Enregistrer les résultats dans le dossier de sortie
niveaux.to_csv(SORTIE / "comparaison_periodes.csv")
# Afficher le tableau des résultats sous la cellule
display(niveaux.round(2))

# Cellule 18
# Comparer les écarts entre classes
ax = niveaux[["ecart_2020_2022_pct", "ecart_2023_2025_pct"]].plot.bar(figsize=(13, 5))
ax.set(
    title="Écarts de niveaux moyens par rapport à 2017–2019, sans interprétation causale",
    ylabel="Écart (%)",
)
ax.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
# Enregistrer le graphique et conserver sa référence
plt.savefig(SORTIE / "04_comparaison_periodes.png", dpi=130)
# Afficher le graphique sous la cellule
plt.show()

## Transformations et fenêtres

# Cellule 19
# Décrire la transformation logarithmique et compter les fenêtres candidates
df["log1p_boites"] = np.log1p(df.nombre_boites)
# Réutiliser les statistiques brutes déjà calculées.
transformations = statistiques[["mean", "std"]].rename(
    columns={"mean": "moyenne_brute", "std": "ecart_type_brut"}
).copy()
# Mesurer la dispersion des volumes après transformation logarithmique
transformations["ecart_type_log1p"] = df.groupby("atc3")["log1p_boites"].std()
# Enregistrer les résultats dans le dossier de sortie
transformations.to_csv(SORTIE / "transformations_descriptives.csv")
# Compter les fenêtres théoriques selon l’historique et l’horizon
fenetres = pd.DataFrame(
    [
        {
            "fenetre_mois": w,
            "horizon_mois": h,
            "maximum_par_classe": max(0, len(calendrier) - w - h + 1),
            "maximum_16_classes": 16 * max(0, len(calendrier) - w - h + 1),
        }
        for w in [12, 24]
        for h in range(1, 7)
    ]
)
# Enregistrer les résultats dans le dossier de sortie
fenetres.to_csv(SORTIE / "fenetres_theoriques.csv", index=False)
# Afficher le tableau des résultats sous la cellule
display(transformations[["ecart_type_log1p"]].round(3))
# Afficher le tableau des résultats sous la cellule
display(fenetres)

# Cellule 20
# Examiner la dispersion après transformation logarithmique
fig, ax = plt.subplots(figsize=(12, 4))
ax.boxplot([df.loc[df.atc3.eq(c), "log1p_boites"] for c in CLASSES], tick_labels=CLASSES)
ax.set(
    title="Distribution des volumes après log1p — analyse descriptive",
    ylabel="log(1 + nombre de boîtes)",
)
ax.tick_params(axis="x", labelrotation=90)
fig.tight_layout()
# Enregistrer le graphique et conserver sa référence
fig.savefig(SORTIE / "05_echelles_transformations.png", dpi=130)
# Afficher le graphique sous la cellule
plt.show()

# Cellule 21
# Examiner la disponibilité et confirmer l’intégrité des données
etat_disponibilite = df.groupby("available_at_quality", dropna=False).size().rename("observations")
# Afficher le tableau des résultats sous la cellule
display(etat_disponibilite.to_frame())
# Afficher les informations utiles à la lecture des résultats
print("Dates available_at inconnues :", int(df["available_at"].isna().sum()))
print("Période observée :", df["mois"].min(), "à", df["mois"].max())
print("Aucun découpage train/validation/test ni scaler ajusté dans ce notebook.")
# Vérifier la cohérence des données avant de poursuivre
assert sha256(source) == empreinte
# Afficher les informations utiles à la lecture des résultats
print("Le Parquet chargé est inchangé.")

# Cellule 22
# Enregistrer les principaux constats et vérifier l’intégrité de la source
synthese = {
    "lot": LOT_CHOISI,
    "sha256": empreinte,
    "observations": len(df),
    "mois": len(calendrier),
    "acf_R06A_12": float(acf.loc["R06A", "acf_12"]),
    "acf_R06A_24": float(acf.loc["R06A", "acf_24"]),
    "iqr_R06A_points": int(compte_atypiques.loc["R06A"]),
    "ratio_moyennes_classes_max_min": float(
        statistiques["mean"].max() / statistiques["mean"].min()
    ),
    "R06A_periodes": niveaux.loc["R06A"].to_dict(),
    "available_at_inconnus": int(df.available_at.isna().sum()),
    "entrainement_execute": False,
}
# Vérifier la cohérence des données avant de poursuivre
assert sha256(source) == empreinte
# Enregistrer les résultats dans le dossier de sortie
(SORTIE / "synthese.json").write_text(
    json.dumps(synthese, ensure_ascii=False, indent=2), encoding="utf-8"
)
# Afficher le tableau des résultats sous la cellule
display(pd.Series(synthese, name="résultat"))
# Afficher les informations utiles à la lecture des résultats
print("Rapports enregistrés dans", SORTIE)
print("Analyse descriptive terminée. Aucun modèle entraîné.")

# Enregistrer les résultats dans le dossier de sortie
couverture.to_csv(SORTIE / "couverture_classes.csv", index=False)
variations.to_csv(SORTIE / "variations_annuelles_classe_reference.csv")
## Des consommations hétérogènes

