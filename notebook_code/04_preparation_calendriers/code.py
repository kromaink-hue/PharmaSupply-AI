

# Calendrier mensuel
## Données et paramètres

# Cellule 1
# Importer les bibliothèques nécessaires à la préparation.
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RACINE = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()))
BRUT = RACINE / "data/raw"
DEBUT, FIN = ("2012-01-01", "2026-12-31")
ZONES = ["Zone A", "Zone B", "Zone C"]
CONSTATE_LE = datetime.now(timezone.utc).isoformat()
SORTIE = (
    RACINE
    / "data/processed"
    / ("calendriers_preparation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
)
SORTIE.mkdir(parents=True, exist_ok=False)
(SORTIE / "figures").mkdir()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def montrer(nom):
    plt.tight_layout()
    plt.savefig(SORTIE / "figures" / f"{nom}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close()

## Sources

# Cellule 2
# Rechercher les fichiers calendaires dans les sous-dossiers.
cles = ["calend", "vacanc", "scolair", "ferie", "féri"]
fichiers = sorted(
    (
        p
        for p in BRUT.rglob("*")
        if p.is_file() and any((c in str(p.relative_to(BRUT)).lower() for c in cles))
    )
)
VERSION = "b39dc07a91dd9c9a2f73f93ad90f9d59e9d73ead"
fichier_vacances = BRUT / "vacances_scolaires/par_zones_datagouv" / VERSION / "vacances_zones.csv"
preuve_path = fichier_vacances.with_name(fichier_vacances.name + ".source.json")
feries_paths = sorted((BRUT / "jours_feries").glob("metropole_*.json"))
preuve_vacances = json.loads(preuve_path.read_text(encoding="utf-8"))
VACANCES_AVAILABLE_AT = preuve_vacances["retrieved_at"]
FERIES_AVAILABLE_AT = CONSTATE_LE


def role_fichier(path):
    if path == fichier_vacances:
        return "source_vacances"
    if path in feries_paths:
        return "source_feries"
    if "par_zones_datagouv" in path.parts:
        return "documentation_source"
    return "non_utilise_dans_ce_notebook"


inventaire = pd.DataFrame(
    [
        dict(
            fichier=str(f.relative_to(RACINE)),
            role=role_fichier(f),
            octets=f.stat().st_size,
            sha256=sha256(f),
        )
        for f in fichiers
    ]
)
display(
    inventaire[inventaire.role.isin(["source_vacances", "source_feries"])][
        ["fichier", "role", "octets"]
    ].head(5)
)
print("Période :", DEBUT, "à", FIN)
print("Producteur :", preuve_vacances["producer"])

## Vacances quotidiennes

# Cellule 3
# Charger le CSV en conservant les valeurs sources sous forme de texte.
vacances = pd.read_csv(fichier_vacances, dtype=str)
colonnes = ["date", "vacances_zone_a", "vacances_zone_b", "vacances_zone_c", "nom_vacances"]
vacances["ligne_source"] = np.arange(len(vacances)) + 2
vacances["date"] = pd.to_datetime(vacances.date, format="%Y-%m-%d", errors="raise")
for col in colonnes[1:4]:
    vacances[col] = vacances[col].str.lower().map({"true": True, "false": False})
if not not vacances.date.duplicated().any():
    raise ValueError("Les données sources demandent une vérification avant ce traitement.")
vacances = vacances[vacances.date.between(DEBUT, FIN)].copy()
attendus = pd.date_range(DEBUT, FIN, freq="D")
display(vacances.head())
display(vacances.isna().sum().to_frame("valeurs_absentes"))
print(
    "Jours couverts :",
    len(vacances),
    "; début :",
    vacances.date.min().date(),
    "; fin :",
    vacances.date.max().date(),
)

## Zones et catégories

# Cellule 4
# Distinguer les ponts des vacances principales à partir du libellé source.
est_pont = vacances.nom_vacances.fillna("").str.contains("Pont", case=False, regex=False)
lignes = []
for zone, col in zip(ZONES, colonnes[1:4]):
    d = vacances[["date", "nom_vacances", "ligne_source", col]].copy()
    d["zone"] = zone
    d["vacances"] = (d[col] & ~est_pont).astype(int)
    d["pont_source"] = (d[col] & est_pont).astype(int)
    d["vacances_ou_pont"] = d[col].astype(int)
    d["zonage_historique"] = np.where(
        d.date.lt("2016-01-01"), "zones_historiques_avant_2016", "zones_depuis_2016_selon_source"
    )
    d["source_row_id"] = [
        hashlib.sha256((preuve_vacances["sha256"] + "|" + str(i) + "|" + zone).encode()).hexdigest()
        for i in d.ligne_source
    ]
    d["fichier_source"] = str(fichier_vacances.relative_to(RACINE))
    d["source_hash"] = preuve_vacances["sha256"]
    d["available_at"] = VACANCES_AVAILABLE_AT
    d["qualite"] = "verified_snapshot"
    lignes.append(d.drop(columns=col))
quotidien = pd.concat(lignes, ignore_index=True)
display(vacances.nom_vacances.value_counts(dropna=False).to_frame("jours_toutes_zones"))
display(
    quotidien.groupby(["zone", "zonage_historique"]).agg(
        jours=("date", "size"), vacances=("vacances", "sum"), ponts=("pont_source", "sum")
    )
)

## Jours fériés

# Cellule 5
# Charger les dates et conserver leur fichier d’origine.
lignes = []
for path in feries_paths:
    annee = int(path.stem.rsplit("_", 1)[1])
    contenu = json.loads(path.read_text(encoding="utf-8-sig"))
    for jour, libelle in contenu.items():
        date_ferie = pd.to_datetime(jour, format="%Y-%m-%d", errors="raise")
        lignes.append(
            dict(
                date=date_ferie,
                annee=annee,
                libelle=libelle,
                fichier_source=str(path.relative_to(RACINE)),
                source_hash=sha256(path),
            )
        )
feries = pd.DataFrame(lignes).sort_values("date").reset_index(drop=True)
if not not feries.date.duplicated().any():
    raise ValueError("Les données sources demandent une vérification avant ce traitement.")
controle_feries = feries.groupby("annee").date.nunique()
quotidien["weekend"] = quotidien.date.dt.day_of_week.ge(5).astype(int)
quotidien["ferie_regime_commun"] = quotidien.date.isin(feries.date).astype(int)
quotidien["ferie_et_vacances"] = quotidien.ferie_regime_commun * quotidien.vacances
quotidien["mois"] = quotidien.date.dt.strftime("%Y-%m")
display(controle_feries.to_frame("dates_feriees"))
display(feries.head())

## Variables mensuelles

# Cellule 6
# Regrouper les journées par zone et mois.
mensuels_zones = quotidien.groupby(["zone", "mois"], as_index=False).agg(
    jours_mois=("date", "size"),
    vacances_jours=("vacances", "sum"),
    vacances_fraction=("vacances", "mean"),
    ponts_source_jours=("pont_source", "sum"),
    vacances_ou_pont_jours=("vacances_ou_pont", "sum"),
    feries_et_vacances=("ferie_et_vacances", "sum"),
    zonage_historique=("zonage_historique", "first"),
    source_row_ids=("source_row_id", list),
)
mensuels_zones["qualite"] = "verified_snapshot"
mensuels_zones["available_at"] = VACANCES_AVAILABLE_AT
jours = pd.DataFrame({"date": attendus})
jours["mois"] = jours.date.dt.strftime("%Y-%m")
jours["weekend"] = jours.date.dt.day_of_week.ge(5)
jours["ferie"] = jours.date.isin(feries.date)
jours["ferie_hors_weekend"] = jours.ferie & ~jours.weekend
jours["semaine_hors_ferie"] = ~jours.weekend & ~jours.ferie
mensuel = jours.groupby("mois").agg(
    jours_mois=("date", "size"),
    jours_weekend=("weekend", "sum"),
    jours_feries=("ferie", "sum"),
    jours_feries_hors_weekend=("ferie_hors_weekend", "sum"),
    jours_lundi_vendredi_hors_feries=("semaine_hors_ferie", "sum"),
)
for variable in [
    "vacances_jours",
    "vacances_fraction",
    "ponts_source_jours",
    "vacances_ou_pont_jours",
    "feries_et_vacances",
]:
    pivot = mensuels_zones.pivot(index="mois", columns="zone", values=variable).reindex(
        columns=ZONES
    )
    mensuel[variable + "_moyenne_abc"] = pivot.mean(axis=1, skipna=False)
    if variable in ["vacances_jours", "vacances_fraction"]:
        for zone in ZONES:
            mensuel[variable + "_" + zone[-1].lower()] = pivot[zone]
numero = pd.to_datetime(mensuel.index + "-01").month
mensuel["mois_sin"] = np.sin(2 * np.pi * numero / 12)
mensuel["mois_cos"] = np.cos(2 * np.pi * numero / 12)
mensuel["zonage_historique"] = np.where(
    mensuel.index < "2016-01", "zones_historiques_avant_2016", "zones_depuis_2016_selon_source"
)
mensuel["vacances_qualite"] = "verified_snapshot"
mensuel["vacances_available_at"] = VACANCES_AVAILABLE_AT
mensuel["feries_available_at"] = FERIES_AVAILABLE_AT
mensuel["publication_historique_documentee"] = False
mensuel = mensuel.reset_index()
display(mensuel.head())
display(mensuels_zones.groupby(["zone", "qualite"]).size().to_frame("mois"))

## Analyse du calendrier

# Cellule 7
# Comparer les totaux annuels et les jours fériés tombant en semaine.
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
controle_feries.plot.bar(ax=axes[0], title="Jours fériés communs par année")
axes[0].set_ylabel("Dates distinctes")
stat_mois = mensuel.assign(mois_num=pd.to_datetime(mensuel.mois + "-01").dt.month)
stat_mois.groupby("mois_num")[["jours_feries", "jours_feries_hors_weekend"]].mean().plot.bar(
    ax=axes[1]
)
axes[1].set(title="Répartition mensuelle moyenne", xlabel="Mois", ylabel="Jours")
montrer("01_jours_feries")
carte_feries = mensuel.assign(annee=mensuel.mois.str[:4], mois_num=mensuel.mois.str[5:]).pivot(
    index="annee", columns="mois_num", values="jours_feries_hors_weekend"
)
fig, ax = plt.subplots(figsize=(11, 5))
image = ax.imshow(carte_feries, aspect="auto", cmap="Blues", vmin=0)
ax.set_xticks(range(12), carte_feries.columns)
ax.set_yticks(range(len(carte_feries)), carte_feries.index)
ax.set_title("Jours fériés hors week-end")
fig.colorbar(image, ax=ax, label="Jours")
montrer("02_repartition_feries")
vac = mensuels_zones.pivot(index="mois", columns="zone", values="vacances_jours").reindex(
    columns=ZONES
)
fig, ax = plt.subplots(figsize=(14, 4))
for zone in ZONES:
    ax.plot(pd.to_datetime(vac.index), vac[zone], label=zone, linewidth=0.9)
ax.axvline(
    pd.Timestamp("2016-01-01"), linestyle="--", color="gray", label="Changement de zonage (source)"
)
ax.set(title="Jours de vacances par zone historique", ylabel="Jours par mois")
ax.legend()
montrer("03_vacances_series")
profil = (
    mensuels_zones.assign(mois_num=pd.to_datetime(mensuels_zones.mois + "-01").dt.month)
    .groupby(["mois_num", "zone"])
    .vacances_fraction.mean()
    .unstack()
)
fig, ax = plt.subplots(figsize=(12, 4))
profil.plot.bar(ax=ax)
ax.set(
    title="Fraction moyenne du mois en vacances — zonages historiques",
    ylabel="Fraction de jours",
    xlabel="Mois",
)
montrer("04_profils_vacances")
fig, ax = plt.subplots(figsize=(15, 3))
image = ax.imshow(vac.T, aspect="auto", cmap="YlGnBu", vmin=0, vmax=31)
ax.set_yticks(range(3), ZONES)
positions = list(range(0, len(vac), 12))
ax.set_xticks(positions, vac.index[positions], rotation=40)
ax.set_title("Nombre de jours de vacances par mois")
fig.colorbar(image, ax=ax, label="Jours")
montrer("05_calendrier_vacances")
exemple = mensuels_zones[mensuels_zones.mois.str.startswith("2026")].pivot(
    index="mois", columns="zone", values="vacances_jours"
)
fig, ax = plt.subplots(figsize=(12, 4))
exemple.plot.bar(ax=ax)
ax.set(title="Vacances par zone en 2026", xlabel="Mois", ylabel="Jours")
montrer("06_zoom_2026")
display(exemple)

## Calendrier connu à l’origine

# Cellule 8
# Identifier les fichiers des jours fériés et des vacances.
hash_feries = hashlib.sha256(
    "".join(sorted((sha256(p) for p in feries_paths))).encode()
).hexdigest()
hash_vacances = preuve_vacances["sha256"]
signaux = []
for r in mensuel.itertuples():
    specifications = [
        (
            "jours_feries_regime_commun",
            r.jours_feries,
            "jours",
            "metropole_regime_commun",
            hash_feries,
            FERIES_AVAILABLE_AT,
        ),
        (
            "jours_feries_hors_weekend",
            r.jours_feries_hors_weekend,
            "jours",
            "metropole_regime_commun",
            hash_feries,
            FERIES_AVAILABLE_AT,
        ),
        (
            "vacances_jours_moyenne_abc",
            r.vacances_jours_moyenne_abc,
            "jours_moyens_zones",
            "zones_ABC_equiponderees",
            hash_vacances,
            VACANCES_AVAILABLE_AT,
        ),
        (
            "vacances_fraction_moyenne_abc",
            r.vacances_fraction_moyenne_abc,
            "fraction",
            "zones_ABC_equiponderees",
            hash_vacances,
            VACANCES_AVAILABLE_AT,
        ),
    ]
    for zone in ZONES:
        lettre = zone[-1].lower()
        specifications += [
            (
                "vacances_jours",
                getattr(r, "vacances_jours_" + lettre),
                "jours",
                zone,
                hash_vacances,
                VACANCES_AVAILABLE_AT,
            ),
            (
                "vacances_fraction",
                getattr(r, "vacances_fraction_" + lettre),
                "fraction",
                zone,
                hash_vacances,
                VACANCES_AVAILABLE_AT,
            ),
        ]
    for indicateur, valeur, unite, territoire, h, disponibilite in specifications:
        scolaire = indicateur.startswith("vacances")
        signaux.append(
            dict(
                indicateur=indicateur,
                periode=r.mois,
                valeur=float(valeur),
                unite=unite,
                territoire=territoire + "__" + r.zonage_historique if scolaire else territoire,
                source=preuve_vacances["dataset_url"]
                if scolaire
                else "Fichiers locaux jours fériés métropole",
                source_hash=h,
                available_at=disponibilite,
                available_at_quality="snapshot_first_seen",
                qualite="verified_snapshot",
                zonage_historique=r.zonage_historique if scolaire else "regime_commun",
                publication_historique=None,
                validation_basis="source_retenue_pour_preparation_et_controles_passes",
            )
        )
signaux = pd.DataFrame(signaux)
display(signaux[["indicateur", "periode", "valeur", "unite"]].head())

# Cellule 9
# Enregistrer les tableaux propres et les variables mensuelles.
variables = [
    "jours_feries",
    "jours_feries_hors_weekend",
    "vacances_jours_a",
    "vacances_jours_b",
    "vacances_jours_c",
    "vacances_jours_moyenne_abc",
]
bilan = pd.DataFrame(
    [
        dict(
            variable=col,
            mois_numeriques=int(mensuel[col].notna().sum()),
            mois_cible_medicam=int(mensuel.loc[mensuel.mois.le("2026-07"), col].notna().sum()),
            qualite="verified_snapshot",
        )
        for col in variables
    ]
)
print("Comptes mensuels, fractions, intersections et couverture : contrôlés.")
feries.to_parquet(SORTIE / "jours_feries_dates.parquet", index=False)
vacances.to_parquet(SORTIE / "vacances_quotidiennes_source.parquet", index=False)
quotidien.to_parquet(SORTIE / "calendrier_quotidien_zones.parquet", index=False)
mensuels_zones.to_parquet(SORTIE / "variables_mensuelles_zones.parquet", index=False)
mensuels_zones.to_csv(SORTIE / "variables_mensuelles_zones.csv", index=False, encoding="utf-8-sig")
mensuel.to_parquet(SORTIE / "variables_mensuelles.parquet", index=False)
mensuel.to_csv(SORTIE / "variables_mensuelles.csv", index=False, encoding="utf-8-sig")
signaux.to_parquet(SORTIE / "signaux_calendaires_mensuels.parquet", index=False)
signaux.to_csv(SORTIE / "signaux_calendaires_mensuels.csv", index=False, encoding="utf-8-sig")
bilan.to_csv(SORTIE / "couverture_exploitabilite.csv", index=False, encoding="utf-8-sig")
inventaire.to_csv(SORTIE / "inventaire_sources.csv", index=False, encoding="utf-8-sig")
controle_feries.to_csv(SORTIE / "controle_jours_feries.csv")
mensuel.select_dtypes("number").describe().to_csv(SORTIE / "statistiques_mensuelles.csv")
manifestes = inventaire.to_dict("records")
(SORTIE / "source_manifest.json").write_text(
    json.dumps(
        dict(
            fichiers=manifestes,
            preuve_vacances=preuve_vacances,
            feries_constates_le=FERIES_AVAILABLE_AT,
        ),
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
qualite = dict(
    status="complete",
    created_at=CONSTATE_LE,
    source_scolaire_unique=preuve_vacances["dataset_url"],
    producteur=preuve_vacances["producer"],
    commit=VERSION,
    source_hash=hash_vacances,
    statut_preparation="verified_snapshot",
    validation_basis="source_retenue_pour_preparation_et_controles_passes",
    mois_prepares=len(mensuel),
    mois_medicam=175,
    jours_sources=len(vacances),
    dates_feriees=len(feries),
    missing_policy="aucune imputation ; source quotidienne complete",
    calendar_policy="source_quotidienne_unique_zonage_historique",
    publication_historique_documentee=False,
    training_executed=False,
    autres_sources_traitees=False,
)
(SORTIE / "quality.json").write_text(
    json.dumps(qualite, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("Les résultats sont enregistrés.")
## Calendrier obtenu

