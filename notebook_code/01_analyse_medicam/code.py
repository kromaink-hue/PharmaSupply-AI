

# Lire les fichiers Medic’AM

# Cellule 1
# Retrouver les classeurs depuis le projet ou le dossier notebooks.
from pathlib import Path
import pandas as pd

RACINE = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()))
dossier_medicam = RACINE / "data/raw/medicam"
fichiers_excel = sorted(dossier_medicam.rglob("*.xlsx"))
print(len(fichiers_excel), "classeurs disponibles")

# Cellule 2
# Sélectionner le premier fichier de la liste.
premier_fichier = fichiers_excel[0]
with pd.ExcelFile(premier_fichier) as classeur:
    feuilles = classeur.sheet_names
feuilles

# Cellule 3
# Lire le début de la feuille sans définir les en-têtes.
apercu_atc3 = pd.read_excel(premier_fichier, sheet_name="2012_atc3_total", header=None, nrows=15)
apercu_atc3

# Cellule 4
# Utiliser la sixième ligne du fichier comme en-tête.
medicam_atc3 = pd.read_excel(premier_fichier, sheet_name="2012_atc3_total", header=5)
medicam_atc3.head()

## Garder les quantités utiles

# Cellule 5
# Repérer les colonnes contenant les nombres de boîtes.
colonnes_boites = [
    colonne for colonne in medicam_atc3.columns if "nombre de boites" in str(colonne).lower()
]
colonnes_utiles = ["Code ATC3", "Libellé ATC3"] + colonnes_boites
medicam_boites = medicam_atc3[colonnes_utiles].copy()
print(f"Nombre de colonnes mensuelles : {len(colonnes_boites)}")
medicam_boites.head()

# Cellule 6
# Les 16 classes ATC3 retenues pour PharmaSupply AI.
classes_atc3 = [
    "R06A",
    "R01A",
    "A07D",
    "N02B",
    "R03A",
    "S01G",
    "J01C",
    "A02B",
    "R03B",
    "J01F",
    "M01A",
    "A10B",
    "C09A",
    "N05B",
    "N06A",
    "B01A",
]
medicam_selection = medicam_boites[medicam_boites["Code ATC3"].isin(classes_atc3)].copy()
print(f"Nombre de lignes retenues : {len(medicam_selection)}")
classes_absentes = sorted(set(classes_atc3) - set(medicam_selection["Code ATC3"]))
print("Classes absentes :", classes_absentes)
medicam_selection

# Cellule 7
# Transformer les colonnes mensuelles en lignes.
medicam_long = medicam_selection.melt(
    id_vars=["Code ATC3", "Libellé ATC3"],
    value_vars=colonnes_boites,
    var_name="periode_source",
    value_name="boites",
)
print(f"Nombre d'observations : {len(medicam_long)}")
medicam_long.head(10)

# Cellule 8
# Extraire l'année et le mois du nom de la colonne d'origine.
mois_extraits = medicam_long["periode_source"].str.extract("(\\d{4}-\\d{2})", expand=False)
medicam_long["date"] = pd.to_datetime(mois_extraits, format="%Y-%m", errors="raise")
print("Dates manquantes :", medicam_long["date"].isna().sum())
medicam_long[["Code ATC3", "date", "boites"]].head(10)

# Cellule 9
# Compter les observations et les classes.
print("Observations :", len(medicam_long))
print("Classes distinctes :", medicam_long["Code ATC3"].nunique())
print("Mois distincts :", medicam_long["date"].nunique())
print("Dates manquantes :", medicam_long["date"].isna().sum())
print("Quantités manquantes :", medicam_long["boites"].isna().sum())
doublons = medicam_long.duplicated(subset=["Code ATC3", "date"])
print("Doublons classe-mois :", doublons.sum())
print("Quantités négatives :", (medicam_long["boites"] < 0).sum())
medicam_long.groupby("Code ATC3")["date"].nunique()

# Cellule 10
# Garder les colonnes utiles et simplifier leurs noms.
medicam_propre = (
    medicam_long[["Code ATC3", "Libellé ATC3", "date", "boites"]]
    .rename(columns={"Code ATC3": "atc3", "Libellé ATC3": "libelle_atc3"})
    .sort_values(["atc3", "date"])
    .reset_index(drop=True)
)
medicam_propre["fichier_source"] = str(premier_fichier.relative_to(dossier_medicam))
medicam_propre.head(12)

## Réunir les deux semestres

# Cellule 11
# Sélectionner le deuxième classeur.
deuxieme_fichier = fichiers_excel[1]
with pd.ExcelFile(deuxieme_fichier) as classeur:
    feuilles_deuxieme = classeur.sheet_names
feuilles_deuxieme

# Cellule 12
# Lire le début de la feuille du second semestre 2012.
apercu_deuxieme = pd.read_excel(
    deuxieme_fichier, sheet_name="2012_atc3_total", header=None, nrows=10
)
apercu_deuxieme

# Cellule 13
# Lire le second semestre avec les bons en-têtes.
medicam_s2 = pd.read_excel(deuxieme_fichier, sheet_name="2012_atc3_total", header=5)
colonnes_boites_s2 = [
    colonne for colonne in medicam_s2.columns if "nombre de boites" in str(colonne).lower()
]
selection_s2 = medicam_s2.loc[
    medicam_s2["Code ATC3"].isin(classes_atc3), ["Code ATC3", "Libellé ATC3"] + colonnes_boites_s2
].copy()
print("Lignes retenues :", len(selection_s2))
print("Colonnes mensuelles :", len(colonnes_boites_s2))
selection_s2.head()

# Cellule 14
# Transformer les colonnes mensuelles en lignes.
medicam_s2_long = selection_s2.melt(
    id_vars=["Code ATC3", "Libellé ATC3"],
    value_vars=colonnes_boites_s2,
    var_name="periode_source",
    value_name="boites",
)
mois_s2 = medicam_s2_long["periode_source"].str.extract("(\\d{4}-\\d{2})", expand=False)
medicam_s2_long["date"] = pd.to_datetime(mois_s2, format="%Y-%m", errors="raise")
print("Observations :", len(medicam_s2_long))
print("Dates manquantes :", medicam_s2_long["date"].isna().sum())
medicam_s2_long[["Code ATC3", "date", "boites"]].head()

# Cellule 15
# Sélectionner, renommer et trier les colonnes.
medicam_s2_propre = (
    medicam_s2_long[["Code ATC3", "Libellé ATC3", "date", "boites"]]
    .rename(columns={"Code ATC3": "atc3", "Libellé ATC3": "libelle_atc3"})
    .sort_values(["atc3", "date"])
    .reset_index(drop=True)
)
medicam_s2_propre["fichier_source"] = str(deuxieme_fichier.relative_to(dossier_medicam))
medicam_s2_propre.head(12)

# Cellule 16
# Empiler les lignes des deux semestres.
medicam_2012 = (
    pd.concat([medicam_propre, medicam_s2_propre], ignore_index=True)
    .sort_values(["atc3", "date"])
    .reset_index(drop=True)
)
print("Nombre d'observations :", len(medicam_2012))
print("Nombre de classes :", medicam_2012["atc3"].nunique())
print("Nombre de mois :", medicam_2012["date"].nunique())
medicam_2012.head(12)

# Cellule 17
print("Doublons classe-mois :", medicam_2012.duplicated(subset=["atc3", "date"]).sum())
print("Dates manquantes :", medicam_2012["date"].isna().sum())
print("Quantités manquantes :", medicam_2012["boites"].isna().sum())
print("Quantités négatives :", (medicam_2012["boites"] < 0).sum())
mois_attendus = set(pd.date_range("2012-01-01", "2012-12-01", freq="MS"))
controle_2012 = medicam_2012.groupby("atc3")["date"].agg(
    nombre_mois="nunique", calendrier_complet=lambda dates: set(dates) == mois_attendus
)
controle_2012

## Préparer tous les fichiers

# Cellule 18
# 1. Lire la feuille.
def preparer_medicam(fichier, feuille, classes):
    donnees = pd.read_excel(fichier, sheet_name=feuille, header=5)
    colonnes_boites = [
        colonne for colonne in donnees.columns if "nombre de boites" in str(colonne).lower()
    ]
    selection = donnees.loc[
        donnees["Code ATC3"].isin(classes), ["Code ATC3", "Libellé ATC3"] + colonnes_boites
    ].copy()
    resultat = selection.melt(
        id_vars=["Code ATC3", "Libellé ATC3"],
        value_vars=colonnes_boites,
        var_name="periode_source",
        value_name="boites",
    )
    mois = resultat["periode_source"].str.extract("(\\d{4}-\\d{2})", expand=False)
    resultat["date"] = pd.to_datetime(mois, format="%Y-%m", errors="raise")
    resultat = resultat.rename(columns={"Code ATC3": "atc3", "Libellé ATC3": "libelle_atc3"})
    resultat["fichier_source"] = str(fichier.relative_to(dossier_medicam))
    return (
        resultat[["atc3", "libelle_atc3", "date", "boites", "fichier_source"]]
        .sort_values(["atc3", "date"])
        .reset_index(drop=True)
    )

# Cellule 19
# Préparer chaque fichier et conserver les tableaux séparément.
tableaux_medicam = []
for fichier in fichiers_excel:
    with pd.ExcelFile(fichier) as classeur:
        feuilles_atc3 = [nom for nom in classeur.sheet_names if nom.lower().endswith("_atc3_total")]
    if len(feuilles_atc3) != 1:
        raise ValueError(
            f"{fichier.name} : une seule feuille ATC3 attendue, feuilles trouvées : {feuilles_atc3}"
        )
    tableau = preparer_medicam(fichier, feuilles_atc3[0], classes_atc3)
    tableaux_medicam.append(tableau)
print("Fichiers traités :", len(tableaux_medicam))

# Cellule 20
# Réunir les données des 30 fichiers.
medicam_complet = (
    pd.concat(tableaux_medicam, ignore_index=True)
    .sort_values(["atc3", "date"])
    .reset_index(drop=True)
)
print("Observations :", len(medicam_complet))
print("Classes ATC3 :", medicam_complet["atc3"].nunique())
print("Mois distincts :", medicam_complet["date"].nunique())
print("Début :", medicam_complet["date"].min())
print("Fin :", medicam_complet["date"].max())
print("Quantités absentes :", medicam_complet.boites.isna().sum())
print("Couples classe/mois répétés :", medicam_complet.duplicated(["atc3", "date"]).sum())
display(medicam_complet.head())

## Explorer les consommations

# Cellule 21
# Choisir la classe à explorer.
import matplotlib.pyplot as plt

classe = "R06A"
serie = medicam_complet.loc[medicam_complet["atc3"] == classe].sort_values("date")
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(serie["date"], serie["boites"] / 1000000, linewidth=1.5)
ax.set_title(f"Évolution mensuelle des consommations — {classe}")
ax.set_xlabel("Année")
ax.set_ylabel("Millions de boîtes remboursées")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Cellule 22
# Conserver uniquement les années ayant 12 mois observés.
serie = serie.copy()
serie["annee"] = serie["date"].dt.year
serie["mois"] = serie["date"].dt.month
nombre_mois = serie.groupby("annee")["mois"].nunique()
annees_completes = nombre_mois[nombre_mois == 12].index
serie_complete = serie[serie["annee"].isin(annees_completes)]
profil_mensuel = serie_complete.groupby("mois")["boites"].mean().reindex(range(1, 13))
noms_mois = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(noms_mois, profil_mensuel / 1000000, color="steelblue")
ax.set_title(f"Profil saisonnier moyen — {classe}")
ax.set_xlabel("Mois")
ax.set_ylabel("Millions de boîtes remboursées")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
print("Années utilisées :", annees_completes.min(), "à", annees_completes.max())

# Cellule 23
# Une colonne par année, une ligne par mois.
profils_annuels = serie_complete.pivot(index="mois", columns="annee", values="boites").reindex(
    range(1, 13)
)
fig, ax = plt.subplots(figsize=(13, 6))
for annee in profils_annuels.columns:
    ax.plot(
        profils_annuels.index,
        profils_annuels[annee] / 1000000,
        label=str(annee),
        linewidth=1,
        alpha=0.6,
    )
ax.plot(
    profil_mensuel.index,
    profil_mensuel / 1000000,
    color="black",
    linewidth=3,
    linestyle="--",
    label="Moyenne",
)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(noms_mois)
ax.set_title(f"Comparaison des profils annuels — {classe}")
ax.set_xlabel("Mois")
ax.set_ylabel("Millions de boîtes remboursées")
ax.legend(title="Année", bbox_to_anchor=(1.02, 1), loc="upper left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Cellule 24
# Regrouper les volumes par mois, sur les années complètes.
volumes_par_mois = [
    serie_complete.loc[serie_complete["mois"] == mois, "boites"].to_numpy() / 1000000
    for mois in range(1, 13)
]
fig, ax = plt.subplots(figsize=(13, 5))
ax.boxplot(volumes_par_mois, tick_labels=noms_mois, showmeans=True)
ax.set_title(f"Variabilité des consommations par mois — {classe}")
ax.set_xlabel("Mois")
ax.set_ylabel("Millions de boîtes remboursées")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Cellule 25
# Construire une série avec un calendrier mensuel régulier.
volumes = serie.set_index("date")["boites"].sort_index().asfreq("MS")
import numpy as np

valeurs_valides = volumes.notna()
temps = np.arange(len(volumes))
coefficients = np.polyfit(temps[valeurs_valides], volumes.loc[valeurs_valides], deg=1)
tendance = np.polyval(coefficients, temps)
volumes_sans_tendance = volumes - tendance
decalages = range(1, 37)
correlations = [volumes_sans_tendance.autocorr(lag=decalage) for decalage in decalages]
fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(decalages, correlations, color="steelblue")
ax.axhline(0, color="black", linewidth=0.8)
for decalage in [12, 24, 36]:
    ax.axvline(decalage, color="darkorange", linestyle="--", alpha=0.8)
ax.set_title(f"Autocorrélation après retrait d’une tendance linéaire — {classe}")
ax.set_xlabel("Décalage en mois")
ax.set_ylabel("Corrélation")
ax.set_xticks(range(0, 37, 3))
ax.set_ylim(-1, 1)
plt.tight_layout()
plt.show()
print("Autocorrélation à 12 mois :", round(volumes_sans_tendance.autocorr(lag=12), 3))

### Le cycle saisonnier des classes

# Cellule 26
# Calculer les quartiles séparément pour chaque mois calendaire.
analyse_atypiques = serie_complete.copy()
groupes = analyse_atypiques.groupby("mois")["boites"]
analyse_atypiques["q1"] = groupes.transform(lambda valeurs: valeurs.quantile(0.25))
analyse_atypiques["q3"] = groupes.transform(lambda valeurs: valeurs.quantile(0.75))
iqr = analyse_atypiques["q3"] - analyse_atypiques["q1"]
borne_basse = analyse_atypiques["q1"] - 1.5 * iqr
borne_haute = analyse_atypiques["q3"] + 1.5 * iqr
analyse_atypiques["atypique"] = (analyse_atypiques["boites"] < borne_basse) | (
    analyse_atypiques["boites"] > borne_haute
)
observations_atypiques = analyse_atypiques.loc[
    analyse_atypiques["atypique"], ["date", "atc3", "boites", "fichier_source"]
].sort_values("date")
print("Observations signalées :", len(observations_atypiques))
display(observations_atypiques)

# Cellule 27
# Historique complet de la classe étudiée.
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(
    serie["date"],
    serie["boites"] / 1000000,
    color="steelblue",
    linewidth=1.5,
    label="Volume mensuel",
)
ax.axvspan(
    pd.Timestamp("2020-03-01"),
    pd.Timestamp("2022-12-31"),
    color="orange",
    alpha=0.2,
    label="Fenêtre COVID étudiée : mars 2020–décembre 2022",
)
ax.scatter(
    observations_atypiques["date"],
    observations_atypiques["boites"] / 1000000,
    color="crimson",
    s=45,
    zorder=3,
    label="Valeurs signalées par l’IQR",
)
ax.set_title(f"Consommations et période COVID — {classe}")
ax.set_xlabel("Année")
ax.set_ylabel("Millions de boîtes remboursées")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Cellule 28
# Sélectionner trois périodes de trois années complètes.
comparaison = serie_complete.loc[serie_complete["annee"].between(2017, 2025)].copy()
comparaison["periode"] = comparaison["annee"].map(
    {
        2017: "2017–2019",
        2018: "2017–2019",
        2019: "2017–2019",
        2020: "2020–2022",
        2021: "2020–2022",
        2022: "2020–2022",
        2023: "2023–2025",
        2024: "2023–2025",
        2025: "2023–2025",
    }
)
profils_periodes = (
    comparaison.groupby(["mois", "periode"])["boites"]
    .mean()
    .unstack("periode")
    .reindex(index=range(1, 13))[["2017–2019", "2020–2022", "2023–2025"]]
)
ax = (profils_periodes / 1000000).plot(figsize=(13, 5), marker="o")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(noms_mois)
ax.set_title(f"Profils mensuels moyens par période — {classe}")
ax.set_xlabel("Mois")
ax.set_ylabel("Millions de boîtes remboursées")
ax.legend(title="Années comparées")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Cellule 29
# Ramener chaque période à une moyenne de 100.
profils_base100 = profils_periodes.div(profils_periodes.mean(axis=0), axis="columns") * 100
ax = profils_base100.plot(figsize=(13, 5), marker="o")
ax.axhline(100, color="black", linestyle="--", linewidth=1)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(noms_mois)
ax.set_title(f"Saisonnalité comparée à niveau moyen égal — {classe}")
ax.set_xlabel("Mois")
ax.set_ylabel("Indice : moyenne de chaque période = 100")
ax.legend(title="Années comparées")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Cellule 30
# Afficher les historiques des 16 classes.
fig, axes = plt.subplots(4, 4, figsize=(18, 12), sharex=True)
for classe_atc3, ax in zip(classes_atc3, axes.flat):
    donnees_classe = medicam_complet.loc[medicam_complet["atc3"] == classe_atc3].sort_values("date")
    ax.plot(
        donnees_classe["date"], donnees_classe["boites"] / 1000000, color="steelblue", linewidth=1
    )
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-12-31"), color="orange", alpha=0.15)
    ax.set_title(classe_atc3)
    ax.set_ylabel("Millions de boîtes")
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(alpha=0.3)
fig.suptitle("Évolution des consommations des 16 classes ATC3", fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

## Comparaison de la saisonnalité des 16 classes ATC3

# Cellule 31
# Préparer les informations calendaires.
import numpy as np
import matplotlib.pyplot as plt

saisonnalite = medicam_complet.copy()
saisonnalite["annee"] = saisonnalite["date"].dt.year
saisonnalite["mois"] = saisonnalite["date"].dt.month
nombre_mois = saisonnalite.groupby(["atc3", "annee"])["mois"].transform("nunique")
saisonnalite = saisonnalite.loc[nombre_mois == 12].copy()
moyenne_annuelle = saisonnalite.groupby(["atc3", "annee"])["boites"].transform("mean")
saisonnalite["indice"] = saisonnalite["boites"] / moyenne_annuelle.replace(0, np.nan) * 100
profils_classes = (
    saisonnalite.groupby(["atc3", "mois"])["indice"]
    .mean()
    .unstack("mois")
    .reindex(index=classes_atc3, columns=range(1, 13))
)
amplitude = np.nanmax(np.abs(profils_classes.to_numpy() - 100))
fig, ax = plt.subplots(figsize=(13, 8))
image = ax.imshow(
    profils_classes, aspect="auto", cmap="RdBu_r", vmin=100 - amplitude, vmax=100 + amplitude
)
ax.set_xticks(range(12))
ax.set_xticklabels(
    ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
)
ax.set_yticks(range(len(profils_classes)))
ax.set_yticklabels(profils_classes.index)
ax.set_title("Profils saisonniers moyens des 16 classes ATC3")
ax.set_xlabel("Mois")
ax.set_ylabel("Classe ATC3")
ax.grid(False)
fig.colorbar(image, ax=ax, label="Indice : moyenne annuelle = 100")
plt.tight_layout()
plt.show()
## Le cycle saisonnier des classes

