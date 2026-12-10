

# Pollution : NO₂ et PM2.5
## Données et paramètres

# Cellule 1
from pathlib import Path
import gzip, hashlib, json, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RACINE = Path.cwd()
if not (RACINE / "data/raw").exists():
    RACINE = RACINE.parent
MAINTENANT = pd.Timestamp.now(tz="UTC")
MOIS = pd.date_range("2012-01-01", "2026-12-01", freq="MS")
CIBLE = MOIS[MOIS <= "2026-07-01"]
HORIZONS_MOIS = [1, 3, 6]
COUVERTURE_JOUR_MIN = 75
COUVERTURE_MOIS_MIN = 0.9
SORTIE = RACINE / "data/processed" / ("geodair_eda_" + MAINTENANT.strftime("%Y%m%dT%H%M%S%fZ"))
SORTIE.mkdir(parents=True, exist_ok=False)
(SORTIE / "figures").mkdir()
plt.rcParams.update({"figure.figsize": (12, 4), "axes.grid": True, "grid.alpha": 0.25})


def empreinte(p, contenu=False):
    ouvrir = gzip.open if contenu and p.name.endswith(".gz") else open
    with ouvrir(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normaliser(s):
    return (
        "".join((c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)))
        .lower()
        .strip()
    )


def graphique(nom):
    plt.tight_layout()
    plt.savefig(SORTIE / "figures" / (nom + ".png"), dpi=140, bbox_inches="tight")
    plt.show()
    plt.close("all")


print("Fréquence modèle : mensuelle ; horizons :", HORIZONS_MOIS)

## Sources et unités

# Cellule 2
# Rechercher les fichiers Geod’air et les exports CSV du dossier pollution.
bases = [
    RACINE / "data/raw/geodair",
    RACINE / "data/raw/_archives/imports_manuels_2026-11-06/geodair",
]
fichiers = sorted((p for base in bases if base.exists() for p in base.rglob("*") if p.is_file()))
for p in (RACINE / "data/raw/pollution").glob("*.csv"):
    with p.open(encoding="utf-8-sig") as f:
        ligne = f.readline()
    if "code site" in ligne and "validité" in ligne:
        fichiers.append(p)
fichiers = sorted(set(fichiers), key=lambda p: ("data/raw/geodair" not in p.as_posix(), str(p)))
inventaire = []
for p in fichiers:
    contenu = empreinte(p, contenu=True) if p.name.endswith((".csv", ".csv.gz")) else None
    inventaire.append(
        dict(
            fichier=str(p.relative_to(RACINE)),
            source_id=empreinte(p),
            sha256_contenu=contenu,
            octets=p.stat().st_size,
            format="".join(p.suffixes),
            snapshot_seen_at=MAINTENANT.isoformat(),
        )
    )
inventaire = pd.DataFrame(inventaire)
inventaire["copie_contenu"] = inventaire.sha256_contenu.notna() & inventaire.duplicated(
    "sha256_contenu"
)
notices = []
for p in fichiers:
    if p.suffix.lower() == ".txt":
        notices.append(
            dict(fichier=str(p.relative_to(RACINE)), texte=p.read_text(encoding="utf-8-sig"))
        )
station_fichier = next((p for p in fichiers if p.name == "stations.json"))
referentiel_stations = pd.json_normalize(
    json.loads(station_fichier.read_text(encoding="utf-8-sig"))
)
display(inventaire[["fichier", "format", "octets", "copie_contenu"]].head(5))
print("Fichiers :", len(inventaire), "; copies de contenu :", inventaire.copie_contenu.sum())
bruts, audits = ([], [])
for ligne in inventaire.itertuples():
    if not ligne.fichier.endswith((".csv", ".csv.gz")) or ligne.copie_contenu:
        continue
    p = RACINE / ligne.fichier
    d = pd.read_csv(p, sep=";", encoding="utf-8-sig", dtype=str)
    d["source_id"] = ligne.source_id
    d["fichier_source"] = ligne.fichier
    d["ligne_source"] = np.arange(len(d)) + 2
    bruts.append(d)
    audits.append(
        dict(
            fichier=ligne.fichier,
            source_id=ligne.source_id,
            lignes=len(d),
            debut=d["Date de début"].min(),
            fin=d["Date de fin"].max(),
            stations=d["code site"].nunique(),
            polluants=" | ".join(sorted(d.Polluant.dropna().unique())),
            types=" | ".join(sorted(d["type de valeur"].dropna().unique())),
        )
    )
natifs = pd.concat(bruts, ignore_index=True)
audit = pd.DataFrame(audits)
display(natifs.head())
display(audit.head(5))

## Nettoyage

# Cellule 3
# Harmoniser les champs sans altérer le tableau natif.
renommage = {
    "Date de début": "debut",
    "Date de fin": "fin",
    "Organisme": "organisme",
    "code site": "station",
    "nom site": "nom_station",
    "type d'implantation": "implantation",
    "type d'influence": "influence",
    "type d'évaluation": "evaluation",
    "type de valeur": "type_valeur",
    "Polluant": "polluant",
    "valeur": "valeur_source",
    "valeur brute": "valeur_brute_source",
    "unité de mesure": "unite_source",
    "code qualité": "code_qualite",
    "validité": "validite",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "taux de saisie": "taux_saisie",
    "couverture de données": "couverture_jour",
}
obs = natifs.rename(columns=renommage).copy()
obs["debut"] = pd.to_datetime(obs.debut, format="%Y/%m/%d %H:%M:%S", errors="coerce")
obs["fin"] = pd.to_datetime(obs.fin, format="%Y/%m/%d %H:%M:%S", errors="coerce")
for c in [
    "valeur_source",
    "valeur_brute_source",
    "validite",
    "latitude",
    "longitude",
    "taux_saisie",
    "couverture_jour",
]:
    obs[c.replace("_source", "") if c.startswith("valeur") else c] = pd.to_numeric(
        obs[c].str.replace(",", ".", regex=False), errors="coerce"
    )
obs["polluant"] = obs.polluant.replace({"NO₂": "NO2", "PM2,5": "PM2.5"})
obs["unite_normalisee"] = (
    obs.unite_source.map(normaliser)
    .str.replace("μ", "u", regex=False)
    .str.replace("µ", "u", regex=False)
)
obs["unite_ok"] = obs.unite_normalisee.isin(["ug-m3", "ug/m3", "ug/m³", "ug.m-3"])
obs["coordonnees_valides"] = (
    obs.latitude.between(-90, 90)
    & obs.longitude.between(-180, 180)
    & ~(obs.latitude.eq(0) & obs.longitude.eq(0))
)
obs["territoire"] = np.select(
    [~obs.coordonnees_valides, obs.latitude.between(41, 52) & obs.longitude.between(-6, 10)],
    ["inconnu", "metropole"],
    default="hors_metropole",
)
obs["duree_heures"] = (obs.fin - obs.debut).dt.total_seconds() / 3600
obs["date"] = obs.debut.dt.normalize()
obs["journalier_complet"] = obs.type_valeur.eq("Moy. journalière") & obs.duree_heures.between(
    23.99, 24.01
)
obs["negatif"] = obs.valeur.lt(0)
obs["valeur_absente"] = obs.valeur.isna()
obs["texte_non_numerique"] = obs.valeur_source.notna() & obs.valeur.isna()
obs["source_valide"] = obs.validite.ge(1)
cles = ["station", "polluant", "debut", "fin", "type_valeur", "evaluation", "influence"]
signatures = (
    obs.assign(signature=obs.valeur.astype("string").fillna("<missing>"))
    .groupby(cles, dropna=False)
    .signature.nunique()
)
contradictions = signatures.loc[signatures.gt(1)].reset_index()[cles]
obs = obs.merge(contradictions.assign(conflit=True), on=cles, how="left")
obs["conflit"] = obs.conflit.fillna(False).astype(bool)
conflits = obs.loc[obs.conflit].copy()
uniques = obs.drop_duplicates(cles).copy()
quotidien = uniques.loc[
    uniques.polluant.isin(["NO2", "PM2.5"]) & uniques.type_valeur.eq("Moy. journalière")
].copy()
quotidien["retenu"] = (
    quotidien.source_valide
    & quotidien.unite_ok
    & quotidien.valeur.notna()
    & ~quotidien.negatif
    & ~quotidien.conflit
    & quotidien.coordonnees_valides
    & quotidien.journalier_complet
    & quotidien.couverture_jour.ge(COUVERTURE_JOUR_MIN)
)
quotidien["concentration_source_qualifiee"] = quotidien.valeur.where(quotidien.retenu)
quotidien["extreme_a_verifier"] = quotidien.retenu & quotidien.valeur.gt(500)
quarantaine = quotidien.loc[quotidien.extreme_a_verifier].copy()
quotidien["concentration"] = quotidien.concentration_source_qualifiee.where(
    ~quotidien.extreme_a_verifier
)
quotidien["unite"] = "ug/m3"
cles_jour = ["station", "polluant", "date"]
multiples = quotidien.loc[quotidien.retenu].groupby(cles_jour).size()
ambigus = multiples.loc[multiples.gt(1)].reset_index()[cles_jour]
quotidien = quotidien.merge(ambigus.assign(configuration_ambigue=True), on=cles_jour, how="left")
quotidien["configuration_ambigue"] = quotidien.configuration_ambigue.fillna(False).astype(bool)
quotidien.loc[
    quotidien.configuration_ambigue, ["concentration", "concentration_source_qualifiee"]
] = np.nan
qualite = (
    obs.groupby(["polluant", "code_qualite", "validite"], dropna=False)
    .size()
    .rename("lignes")
    .reset_index()
)
display(qualite)
display(
    quotidien.groupby("polluant").agg(
        lignes=("station", "size"),
        stations=("station", "nunique"),
        absentes=("valeur_absente", "sum"),
        negatives=("negatif", "sum"),
        valides_source=("source_valide", "sum"),
        retenues=("concentration", "count"),
    )
)
display(
    quotidien.loc[
        quotidien.negatif | quotidien.configuration_ambigue,
        ["station", "polluant", "date", "valeur", "validite", "code_qualite"],
    ].head()
)
display(
    quarantaine.groupby(["station", "nom_station", "polluant"]).agg(
        jours=("date", "nunique"),
        debut=("date", "min"),
        fin=("date", "max"),
        maximum=("valeur", "max"),
    )
)

## Stations et couverture

# Cellule 4
# Décrire la couverture des mesures à leur fréquence quotidienne d’origine.
station_resume = (
    quotidien.groupby(["station", "polluant"])
    .agg(
        nom=("nom_station", "first"),
        organisme=("organisme", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        territoire=("territoire", "first"),
        debut=("date", "min"),
        fin=("date", "max"),
        jours_presents=("date", "nunique"),
        jours_valides=("concentration", "count"),
        influences=("influence", "nunique"),
        lat_variantes=("latitude", "nunique"),
        lon_variantes=("longitude", "nunique"),
    )
    .reset_index()
)
quotidien["annee"] = quotidien.date.dt.year
annuel = (
    quotidien.groupby(["polluant", "annee"])
    .agg(
        stations=("station", "nunique"),
        jours_valides=("concentration", "count"),
        valeurs_absentes=("valeur_absente", "sum"),
    )
    .reset_index()
)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for polluant, g in annuel.groupby("polluant"):
    axes[0].plot(g.annee, g.stations, marker="o", label=polluant)
    axes[1].plot(g.annee, g.jours_valides, label=polluant)
axes[0].set(xlabel="Année", ylabel="Stations présentes", title="Évolution du réseau")
axes[0].legend()
axes[1].set(xlabel="Année", ylabel="Jours-stations retenus", title="Couverture quotidienne")
axes[1].legend()
graphique("01_couverture")
display(annuel)
display(station_resume.groupby(["polluant", "territoire"]).station.nunique().unstack(fill_value=0))
display(
    quotidien.groupby(["polluant", "influence", "evaluation"])
    .station.nunique()
    .rename("stations")
    .reset_index()
)

## Séries mensuelles par station

# Cellule 5
# Préparer les moyennes mensuelles des stations fixes métropolitaines.
q = quotidien.loc[
    quotidien.concentration.notna()
    & quotidien.evaluation.eq("mesures fixes")
    & quotidien.territoire.eq("metropole")
].copy()
q["periode"] = q.date.dt.to_period("M").dt.to_timestamp()
stations_mois = (
    q.groupby(["station", "polluant", "periode"])
    .agg(
        moyenne=("concentration", "mean"),
        jours_valides=("date", "nunique"),
        minimum=("concentration", "min"),
        maximum=("concentration", "max"),
        organisme=("organisme", "first"),
        influence=("influence", "first"),
        influences=("influence", "nunique"),
        implantation=("implantation", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        lat_variantes=("latitude", "nunique"),
        lon_variantes=("longitude", "nunique"),
    )
    .reset_index()
)
stations_mois["jours_attendus"] = stations_mois.periode.dt.days_in_month
stations_mois["couverture"] = stations_mois.jours_valides / stations_mois.jours_attendus
stations_mois["mois_termine"] = stations_mois.periode + pd.offsets.MonthBegin(
    1
) <= MAINTENANT.tz_localize(None)
stations_mois["retenu"] = (
    stations_mois.couverture.ge(COUVERTURE_MOIS_MIN)
    & stations_mois.mois_termine
    & stations_mois.influences.eq(1)
)
stations_mois["valeur"] = stations_mois.moyenne.where(stations_mois.retenu)
display(
    stations_mois.groupby("polluant").agg(
        stations=("station", "nunique"),
        mois_observes=("periode", "size"),
        mois_retenus=("retenu", "sum"),
        couverture_mediane=("couverture", "median"),
    )
)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (pol, g) in zip(axes, stations_mois.groupby("polluant")):
    ax.hist(g.couverture, bins=25)
    ax.axvline(COUVERTURE_MOIS_MIN, color="red", ls="--")
    ax.set(title=pol, xlabel="Fraction des jours valides", ylabel="Mois-stations")
graphique("02_couverture_mensuelle")

## Agrégation nationale

# Cellule 6
# Calculer les moyennes par organisme et le proxy métropolitain de fond.
fond = stations_mois.loc[stations_mois.influence.eq("Fond") & stations_mois.retenu].copy()
organismes_mois = (
    fond.groupby(["polluant", "periode", "organisme"])
    .agg(valeur=("valeur", "mean"), stations=("station", "nunique"))
    .reset_index()
)
index = pd.MultiIndex.from_product([["NO2", "PM2.5"], MOIS], names=["polluant", "periode"])
nationaux = (
    organismes_mois.groupby(["polluant", "periode"])
    .agg(moyenne_organismes=("valeur", "mean"), organismes=("organisme", "nunique"))
    .reindex(index)
)
nationaux["moyenne_stations"] = fond.groupby(["polluant", "periode"]).valeur.mean()
nationaux["stations"] = fond.groupby(["polluant", "periode"]).station.nunique()
for c in ["stations", "organismes"]:
    nationaux[c] = nationaux[c].fillna(0).astype(int)
sensibilite = []
for seuil in [0.75, 0.9, 1.0]:
    g = stations_mois.loc[
        stations_mois.influence.eq("Fond")
        & stations_mois.influences.eq(1)
        & stations_mois.mois_termine
        & stations_mois.couverture.ge(seuil)
    ]
    z = (
        g.groupby(["polluant", "periode", "organisme"])
        .moyenne.mean()
        .groupby(["polluant", "periode"])
        .mean()
        .rename("valeur")
        .reset_index()
    )
    z["couverture_min"] = seuil
    sensibilite.append(z)
sensibilite = pd.concat(sensibilite, ignore_index=True)
avant = quotidien.loc[
    quotidien.concentration_source_qualifiee.notna()
    & quotidien.evaluation.eq("mesures fixes")
    & quotidien.territoire.eq("metropole")
    & quotidien.influence.eq("Fond")
].copy()
avant["periode"] = avant.date.dt.to_period("M").dt.to_timestamp()
avant = (
    avant.groupby(["polluant", "periode", "station"])
    .agg(
        valeur=("concentration_source_qualifiee", "mean"),
        jours=("date", "nunique"),
        organisme=("organisme", "first"),
    )
    .reset_index()
)
avant = avant.loc[
    avant.jours.ge(avant.periode.dt.days_in_month * COUVERTURE_MOIS_MIN)
    & (avant.periode + pd.offsets.MonthBegin(1) <= MAINTENANT.tz_localize(None))
]
avant = (
    avant.groupby(["polluant", "periode", "organisme"])
    .valeur.mean()
    .groupby(["polluant", "periode"])
    .mean()
)
nationaux["moyenne_avant_quarantaine"] = avant
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for ax, (polluant, g) in zip(axes, nationaux.groupby(level="polluant")):
    g = g.droplevel("polluant")
    ax.plot(g.index, g.moyenne_organismes, label="Organismes équipondérés")
    ax.plot(g.index, g.moyenne_stations, label="Stations équipondérées", alpha=0.7)
    ax.plot(
        g.index,
        g.moyenne_avant_quarantaine,
        label="Avant contrôle des extrêmes",
        ls="--",
        alpha=0.6,
    )
    ax.set(title=polluant + " — stations de fond", ylabel="Concentration (µg/m³)")
    ax.legend()
axes[-1].set_xlabel("Mois")
graphique("03_agregation")
influences = (
    stations_mois.loc[stations_mois.retenu]
    .groupby(["polluant", "periode", "influence"])
    .valeur.mean()
    .reset_index()
)
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for ax, polluant in zip(axes, ["NO2", "PM2.5"]):
    for influence, g in influences.loc[influences.polluant.eq(polluant)].groupby("influence"):
        ax.plot(g.periode, g.valeur, label=influence)
    ax.set(title=polluant, ylabel="Concentration (µg/m³)")
    ax.legend()
axes[-1].set_xlabel("Mois")
graphique("04_influences")
display(
    nationaux.groupby("polluant").agg(
        mois_valides=("moyenne_organismes", "count"),
        stations_min=("stations", "min"),
        stations_max=("stations", "max"),
    )
)
display(sensibilite.groupby(["polluant", "couverture_min"]).valeur.agg(["count", "mean"]))

## Groupes constants

# Cellule 7
# Fixer les groupes de surveillance avec la seule référence 2013–2019.
reference = organismes_mois.loc[organismes_mois.periode.between("2013-01-01", "2019-12-01")]
groupes_fixes = (
    reference.groupby(["polluant", "organisme"])
    .periode.nunique()
    .reset_index(name="mois_reference")
)
groupes_fixes = groupes_fixes.loc[groupes_fixes.mois_reference.eq(84)]
fixes = organismes_mois.merge(
    groupes_fixes[["polluant", "organisme"]], on=["polluant", "organisme"]
)
fixes = fixes.groupby(["polluant", "periode"]).agg(
    valeur=("valeur", "mean"), groupes=("organisme", "nunique"), stations=("stations", "sum")
)
attendus = groupes_fixes.groupby("polluant").organisme.nunique()
fixes["attendus"] = fixes.index.get_level_values("polluant").map(attendus)
fixes["valeur"] = fixes.valeur.where(
    fixes.groupes.eq(fixes.attendus) & (fixes.index.get_level_values("periode") >= "2020-01-01")
)
nationaux["groupes_constants"] = fixes.valeur
nationaux["stations_groupes_constants"] = fixes.stations
nationaux["organismes_groupes_constants"] = fixes.groupes
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for ax, polluant in zip(axes, ["NO2", "PM2.5"]):
    g = nationaux.loc[polluant]
    ax.plot(g.index, g.moyenne_organismes, label="Groupes disponibles")
    ax.plot(g.index, g.groupes_constants, label="Groupes constants depuis 2020")
    ax.set(title=polluant, ylabel="Concentration (µg/m³)")
    ax.legend()
axes[-1].set_xlabel("Mois")
graphique("05_groupes_constants")
display(groupes_fixes)
display(nationaux.groupby("polluant").groupes_constants.count())

## Saisonnalité et tendance

# Cellule 8
# Comparer les cycles de NO₂ et de PM2.5.
serie = nationaux.reset_index()
saison = serie.loc[serie.periode.between("2013-01-01", "2025-12-01")].copy()
saison["mois"] = saison.periode.dt.month
saison["annee"] = saison.periode.dt.year
profil = saison.groupby(["polluant", "mois"]).moyenne_organismes.agg(
    ["mean", "min", "max", "count"]
)
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ligne, polluant in enumerate(["NO2", "PM2.5"]):
    p = profil.loc[polluant]
    axes[ligne, 0].plot(p.index, p["mean"], marker="o")
    axes[ligne, 0].fill_between(p.index, p["min"], p["max"], alpha=0.2)
    axes[ligne, 0].set(
        title=polluant + " — profil moyen et min–max", xlabel="Mois", ylabel="Concentration (µg/m³)"
    )
    mat = saison.loc[saison.polluant.eq(polluant)].pivot(
        index="annee", columns="mois", values="moyenne_organismes"
    )
    im = axes[ligne, 1].imshow(mat, aspect="auto", cmap="YlOrRd")
    axes[ligne, 1].set(
        yticks=range(len(mat)),
        yticklabels=mat.index,
        xticks=range(12),
        xticklabels=range(1, 13),
        title=polluant + " — concentrations mensuelles",
        xlabel="Mois",
        ylabel="Année",
    )
    fig.colorbar(im, ax=axes[ligne, 1], label="µg/m³")
graphique("06_saisonnalite")
saison["jours"] = saison.periode.dt.days_in_month
saison["pondere"] = saison.moyenne_organismes * saison.jours
annuel_proxy = saison.groupby(["polluant", "annee"]).agg(
    somme=("pondere", "sum"), jours=("jours", "sum"), mois=("moyenne_organismes", "count")
)
annuel_proxy["valeur"] = (annuel_proxy.somme / annuel_proxy.jours).where(annuel_proxy.mois.eq(12))
display(annuel_proxy[["valeur", "mois"]])

## Géographie

# Cellule 9
# Comparer les territoires de surveillance et la localisation des stations.
geographie = reference.groupby(["polluant", "organisme"]).agg(
    valeur=("valeur", "mean"), mois=("periode", "nunique")
)
geographie = geographie.loc[geographie.mois.eq(84)]
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for ligne, polluant in enumerate(["NO2", "PM2.5"]):
    sites = station_resume.loc[
        station_resume.polluant.eq(polluant) & station_resume.territoire.eq("metropole")
    ]
    axes[ligne, 0].scatter(sites.longitude, sites.latitude, s=10, alpha=0.65)
    axes[ligne, 0].set(
        title=polluant + " — stations recensées", xlabel="Longitude (°)", ylabel="Latitude (°)"
    )
    g = (
        geographie.loc[polluant].sort_values("valeur")
        if polluant in geographie.index.get_level_values(0)
        else pd.DataFrame(columns=["valeur"])
    )
    axes[ligne, 1].barh(g.index, g.valeur)
    axes[ligne, 1].set(
        title=polluant + " — fond, référence 2013–2019", xlabel="Concentration (µg/m³)"
    )
graphique("07_geographie")
display(geographie)

## Fortes concentrations

# Cellule 10
# Calculer les concentrations quotidiennes de fond par organisme.
quotidien_fond = q.loc[q.influence.eq("Fond")]
jours_org = (
    quotidien_fond.groupby(["polluant", "date", "organisme"])
    .agg(valeur=("concentration", "mean"), stations=("station", "nunique"))
    .reset_index()
)
jours_nationaux = (
    jours_org.groupby(["polluant", "date"])
    .agg(
        valeur=("valeur", "mean"), organismes=("organisme", "nunique"), stations=("stations", "sum")
    )
    .reset_index()
)
seuils = (
    jours_nationaux.loc[jours_nationaux.date.between("2013-01-01", "2019-12-31")]
    .groupby("polluant")
    .valeur.quantile(0.95)
)
jours_nationaux["p95_reference"] = jours_nationaux.polluant.map(seuils)
jours_nationaux["depassement_p95"] = jours_nationaux.valeur.gt(
    jours_nationaux.p95_reference
) & jours_nationaux.date.ge("2020-01-01")
episodes = jours_nationaux.loc[jours_nationaux.depassement_p95].sort_values(
    "valeur", ascending=False
)
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for ax, polluant in zip(axes, ["NO2", "PM2.5"]):
    g = jours_nationaux.loc[jours_nationaux.polluant.eq(polluant)]
    e = g.loc[g.depassement_p95]
    ax.plot(g.date, g.valeur, lw=0.5)
    ax.scatter(e.date, e.valeur, s=9, color="red", label="Dépassement P95 depuis 2020")
    ax.axhline(seuils.loc[polluant], color="orange", ls="--", label="P95 de référence")
    ax.set(title=polluant, ylabel="Concentration (µg/m³)")
    ax.legend()
axes[-1].set_xlabel("Jour")
graphique("08_episodes")
display(seuils.rename("seuil_ug_m3").to_frame())
display(episodes.groupby("polluant").head(5))
display(
    quotidien.loc[quotidien.concentration.notna()].nlargest(10, "concentration")[
        ["station", "polluant", "date", "influence", "concentration", "code_qualite", "validite"]
    ]
)

## Relations avec Medic’AM

# Cellule 11
# Charger les consommations mensuelles validées.
chemin_medicam = RACINE / "data/processed/medicam_20261104T161143750368Z/medicam_atc3.parquet"
medicam = pd.read_parquet(chemin_medicam)
medicam["mois"] = pd.to_datetime(medicam.mois)
boites = medicam.pivot(index="mois", columns="atc3", values="nombre_boites").reindex(MOIS)
pollution = nationaux.moyenne_organismes.unstack("polluant").reindex(MOIS)
correlations = []
for retard in [0, 1, 3, 6]:
    for polluant in pollution:
        for atc3 in boites:
            for mode, x, y in [
                ("brut", pollution[polluant], boites[atc3]),
                ("difference_12_mois", pollution[polluant].diff(12), boites[atc3].diff(12)),
            ]:
                couples = (
                    pd.concat([x.shift(retard).rename("signal"), y.rename("boites")], axis=1)
                    .loc[CIBLE]
                    .dropna()
                )
                rho = (
                    couples.signal.rank().corr(couples.boites.rank())
                    if len(couples) >= 24
                    else np.nan
                )
                correlations.append(
                    dict(
                        polluant=polluant,
                        atc3=atc3,
                        retard_mois=retard,
                        mode=mode,
                        n=len(couples),
                        rho_spearman=rho,
                    )
                )
correlations = pd.DataFrame(correlations)
fig, axes = plt.subplots(2, 1, figsize=(13, 5))
for ax, mode in zip(axes, ["brut", "difference_12_mois"]):
    mat = correlations.loc[correlations.retard_mois.eq(0) & correlations["mode"].eq(mode)].pivot(
        index="polluant", columns="atc3", values="rho_spearman"
    )
    im = ax.imshow(mat, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(
        xticks=range(16),
        xticklabels=mat.columns,
        yticks=range(2),
        yticklabels=mat.index,
        title=mode,
    )
    fig.colorbar(im, ax=ax, label="ρ de Spearman")
graphique("09_relations_atc3")
respiratoires = correlations.loc[
    correlations.atc3.isin(["R01A", "R03A", "R03B", "R06A"]) & correlations.retard_mois.eq(0)
]
display(respiratoires[["polluant", "atc3", "mode", "n", "rho_spearman"]])

## Traçabilité et prévision

# Cellule 12
# Construire les signaux descriptifs sans inventer les dates de publication.
signaux = nationaux.reset_index().melt(
    id_vars=[
        "polluant",
        "periode",
        "stations",
        "organismes",
        "stations_groupes_constants",
        "organismes_groupes_constants",
    ],
    value_vars=["moyenne_organismes", "moyenne_stations", "groupes_constants"],
    var_name="agregation",
    value_name="valeur",
)
signaux["indicateur"] = "geodair | " + signaux.polluant + " | fond | " + signaux.agregation
fixe = signaux.agregation.eq("groupes_constants")
signaux.loc[fixe, "stations"] = (
    signaux.loc[fixe, "stations_groupes_constants"].fillna(0).astype(int)
)
signaux.loc[fixe, "organismes"] = (
    signaux.loc[fixe, "organismes_groupes_constants"].fillna(0).astype(int)
)
signaux["source"] = "Geod’air / AASQA / LCSQA"
signaux["unite"] = "ug/m3"
signaux["territoire"] = "France_metropolitaine_panel_stations_fond"
signaux["available_at"] = pd.NaT
signaux["snapshot_seen_at"] = MAINTENANT
signaux["available_at_quality"] = "unknown_historical_publication"
signaux["qualite"] = np.where(
    signaux.valeur.notna(), "validated_descriptive_proxy", "missing_or_partial"
)
signaux["couverture_min_station_mois"] = COUVERTURE_MOIS_MIN
signaux["organismes_attendus_panel_fixe"] = signaux.polluant.map(attendus)
display(signaux[["polluant", "periode", "valeur", "unite"]].head())

## Résultats enregistrés

# Cellule 13
# Relier chaque moyenne de station à ses jours sources retenus.
recap = (
    signaux.loc[signaux.periode.isin(CIBLE)]
    .groupby(["indicateur", "polluant", "agregation"])
    .agg(mois_valides=("valeur", "count"), mois_cible=("periode", "size"))
    .reset_index()
)
recap["eda"] = np.where(recap.mois_valides.gt(0), "proxy descriptif", "aucun mois complet")
recap["gru_consolide"] = "bloqué : publication historique inconnue"
provenance = q[
    ["station", "polluant", "periode", "date", "source_id", "fichier_source", "ligne_source"]
].drop_duplicates()
tables = {
    "inventaire_sources": inventaire,
    "audit_fichiers": audit,
    "referentiel_stations": referentiel_stations,
    "observations_frequence_origine": natifs,
    "observations_quotidiennes": quotidien,
    "valeurs_contradictoires": conflits,
    "valeurs_extremes_a_verifier": quarantaine,
    "codes_qualite": qualite,
    "stations": station_resume,
    "couverture_annuelle": annuel,
    "stations_mensuelles": stations_mois,
    "organismes_mensuels": organismes_mois,
    "indicateurs_nationaux": nationaux.reset_index(),
    "sensibilite_couverture": sensibilite,
    "influences_mensuelles": influences,
    "groupes_fixes_reference": groupes_fixes,
    "profil_saisonnier": profil.reset_index(),
    "moyennes_annuelles": annuel_proxy.reset_index(),
    "geographie_reference": geographie.reset_index(),
    "indicateurs_quotidiens": jours_nationaux,
    "episodes_statistiques": episodes,
    "correlations_atc3": correlations,
    "signaux_mensuels": signaux,
    "exploitabilite_gru": recap,
    "provenance_station_jour": provenance,
}
for nom, table in tables.items():
    table.to_parquet(SORTIE / (nom + ".parquet"), index=False)
    if nom not in [
        "observations_frequence_origine",
        "observations_quotidiennes",
        "provenance_station_jour",
    ]:
        table.to_csv(SORTIE / (nom + ".csv"), index=False, encoding="utf-8-sig")
limites = [
    "2012 absent ; année 2026 partielle ; aucun remplissage des jours ou mois manquants.",
    "Proxy métropolitain de stations fixes de fond, non pondéré population/surface et non officiel.",
    "Composition du réseau variable ; les groupes constants ne stabilisent pas les stations internes.",
    "Couverture quotidienne >=75 %, mensuelle >=90 % : règles de préparation avec sensibilité 75/90/100 %.",
    "Valeurs négatives conservées, exclues du proxy sans troncature à zéro ; valeurs >500 µg/m³ mises en quarantaine exploratoire, sans correction ni assimilation à un seuil sanitaire.",
    "P95 statistique non assimilé à un seuil sanitaire ou une alerte réglementaire.",
    "Corrélations exploratoires ; aucune causalité ni performance prédictive revendiquée.",
    "Publication historique inconnue ; qualité de mesure distincte de disponibilité temporelle.",
]
manifest = {
    "cree_le": MAINTENANT.isoformat(),
    "notebook": "07_eda_geodair.ipynb",
    "sources": inventaire.to_dict("records"),
    "documentation": "https://www.geodair.fr/themes/custom/geodair_gp_theme/images/Geodair_Description_exports.pdf",
    "medicam": {
        "fichier": str(chemin_medicam.relative_to(RACINE)),
        "sha256": empreinte(chemin_medicam),
    },
    "horizons_mois": HORIZONS_MOIS,
    "frequence_modele": "MS",
    "horizon_from_last_observed": "conservé, cible - dernière consommation disponible",
    "couverture_jour_min": COUVERTURE_JOUR_MIN,
    "couverture_mois_min": COUVERTURE_MOIS_MIN,
    "limites": limites,
    "entrainement": False,
}
(SORTIE / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
display(recap)
## Concentrations et couverture

