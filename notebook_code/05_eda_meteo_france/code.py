

# Températures et saisons
## Données et paramètres

# Cellule 1
# Importer les bibliothèques de traitement et de visualisation.
from pathlib import Path
import hashlib, json, re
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
SORTIE = RACINE / "data/processed" / ("meteo_eda_" + MAINTENANT.strftime("%Y%m%dT%H%M%S%fZ"))
SORTIE.mkdir(parents=True, exist_ok=False)
(SORTIE / "figures").mkdir()
plt.rcParams.update({"figure.figsize": (12, 4), "axes.grid": True, "grid.alpha": 0.25})


def empreinte(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def graphique(nom):
    plt.tight_layout()
    plt.savefig(SORTIE / "figures" / (nom + ".png"), dpi=140, bbox_inches="tight")
    plt.show()
    plt.close("all")


print("Cible Medic’AM :", len(CIBLE), "mois")

## Sources et unités

# Cellule 2
# Inventorier les fichiers et conserver leurs empreintes.
fichiers = sorted(
    (
        p
        for nom in ["meteo", "meteo_france"]
        for p in (RACINE / "data/raw" / nom).rglob("*")
        if p.is_file()
    )
)
ancien = RACINE / "data/processed/sentinel_histories_20261104T191359448911Z/meteo_sources.json"
preuves = (
    {Path(p["path"]).name: p for p in json.loads(ancien.read_text(encoding="utf-8"))}
    if ancien.exists()
    else {}
)
catalogue = json.loads(
    (RACINE / "data/raw/meteo_france/catalogue_dataset.json").read_text(encoding="utf-8")
)
inventaire = []
for p in fichiers:
    sha = empreinte(p)
    preuve = preuves.get(p.name, {})
    connu = preuve.get("sha256") == sha
    res = next(
        (
            r
            for r in catalogue.get("resources", [])
            if p.name.startswith(r.get("id", "INCONNU")[:10])
        ),
        {},
    )
    inventaire.append(
        dict(
            source_id=sha,
            fichier=str(p.relative_to(RACINE)),
            octets=p.stat().st_size,
            sha256=sha,
            premier_constat=preuve.get("first_seen") if connu else MAINTENANT.isoformat(),
            preuve_constat="journal_local_empreinte_identique" if connu else "lecture_locale",
            url=res.get("url"),
            modification_catalogue=res.get("last_modified"),
            publication_historique=None,
        )
    )
inventaire = pd.DataFrame(inventaire)
compresses = [p for p in fichiers if p.name.endswith(".csv.gz")]
print(len(fichiers), "fichiers dont", len(compresses), "CSV compressés")
print("Autres fichiers :", [p.name for p in fichiers if p not in compresses])
display(inventaire[["fichier", "octets", "preuve_constat"]].head())
display(
    pd.read_csv(compresses[0], sep=";", nrows=5, dtype=str)[
        ["NUM_POSTE", "NOM_USUEL", "LAT", "LON", "ALTI", "AAAAMMJJ", "TM", "QTM", "TN", "TX"]
    ]
)

## Nettoyage et qualité

# Cellule 3
# Lire les fichiers puis agréger chaque station et chaque mois.
colonnes = [
    "NUM_POSTE",
    "NOM_USUEL",
    "LAT",
    "LON",
    "ALTI",
    "AAAAMMJJ",
    "TM",
    "QTM",
    "TN",
    "QTN",
    "TX",
    "QTX",
]
mensuels, audits, exemples, qualites = ([], [], [], [])
for numero, p in enumerate(compresses, 1):
    dep = re.search("departement_(\\w+)_periode", p.name).group(1)
    preuve = inventaire.loc[inventaire.fichier.eq(str(p.relative_to(RACINE)))].iloc[0]
    compte = dict(
        fichier=str(p.relative_to(RACINE)),
        source_id=preuve.source_id,
        departement=dep,
        lignes_brutes=0,
        lignes_periode=0,
        dates_invalides=0,
        tm_absentes=0,
        tm_rejetees=0,
        hors_bornes=0,
        ordre_incoherent=0,
        geo_invalide=0,
    )
    morceaux, cles_vues = ([], set())
    debut, fin = (None, None)
    for bloc in pd.read_csv(p, sep=";", usecols=colonnes, dtype=str, chunksize=250000):
        compte["lignes_brutes"] += len(bloc)
        dates = pd.to_datetime(bloc.AAAAMMJJ, format="%Y%m%d", errors="coerce")
        compte["dates_invalides"] += int(dates.isna().sum())
        if dates.notna().any():
            debut = min(debut, dates.min()) if debut is not None else dates.min()
            fin = max(fin, dates.max()) if fin is not None else dates.max()
        d = bloc.loc[dates.between("2012-01-01", "2026-12-31")].copy()
        if d.empty:
            continue
        d["date"] = dates.loc[d.index]
        compte["lignes_periode"] += len(d)
        cles = list(zip(d.NUM_POSTE, d.AAAAMMJJ))
        cles_vues.update(cles)
        for v in ["LAT", "LON", "ALTI", "TM", "TN", "TX"]:
            d[v] = pd.to_numeric(d[v], errors="coerce")
        geo = d.LAT.between(41, 52) & d.LON.between(-6, 10) & d.ALTI.between(-100, 5000)
        compte["geo_invalide"] += int((~geo).sum())
        for v in ["TM", "TN", "TX"]:
            qualites.extend(
                (
                    dict(source_id=preuve.source_id, variable=v, code=str(k), lignes=int(n))
                    for k, n in d["Q" + v].fillna("absent").value_counts().items()
                )
            )
            d[v + "_ok"] = d[v].where(d["Q" + v].isin(["0", "1"]) & d[v].between(-60, 60) & geo)
        hors = d[["TM", "TN", "TX"]].notna() & ~d[["TM", "TN", "TX"]].apply(
            lambda s: s.between(-60, 60)
        )
        ordre = (d.TN_ok > d.TX_ok) | (d.TM_ok < d.TN_ok - 0.2) | (d.TM_ok > d.TX_ok + 0.2)
        compte["hors_bornes"] += int(hors.any(axis=1).sum())
        compte["ordre_incoherent"] += int(ordre.sum())
        compte["tm_absentes"] += int(d.TM.isna().sum())
        d.loc[ordre, ["TM_ok", "TN_ok", "TX_ok"]] = np.nan
        compte["tm_rejetees"] += int((d.TM.notna() & d.TM_ok.isna()).sum())
        mauvais = (
            d.loc[ordre | hors.any(axis=1) | ~geo, ["NUM_POSTE", "date", "TM", "TN", "TX"]]
            .head(5)
            .copy()
        )
        mauvais["source_id"] = preuve.source_id
        if not mauvais.empty:
            exemples.append(mauvais)
        d["periode"] = d.date.dt.to_period("M").dt.to_timestamp()
        d["gel"] = (d.TN_ok < 0).astype(float).where(d.TN_ok.notna())
        d["chaleur"] = (d.TX_ok >= 30).astype(float).where(d.TX_ok.notna())
        morceaux.append(d)
    compte.update(debut=str(debut), fin=str(fin))
    audits.append(compte)
    if morceaux:
        d = pd.concat(morceaux, ignore_index=True)
        m = (
            d.groupby(["NUM_POSTE", "periode"])
            .agg(
                nom=("NOM_USUEL", "first"),
                latitude=("LAT", "first"),
                longitude=("LON", "first"),
                altitude=("ALTI", "first"),
                lat_variantes=("LAT", "nunique"),
                lon_variantes=("LON", "nunique"),
                alti_variantes=("ALTI", "nunique"),
                jours_observes=("date", "nunique"),
                tm_jours=("TM_ok", "count"),
                tm_moyenne=("TM_ok", "mean"),
                tm_min=("TM_ok", "min"),
                tm_max=("TM_ok", "max"),
                tn_jours=("TN_ok", "count"),
                tn_moyenne=("TN_ok", "mean"),
                tx_jours=("TX_ok", "count"),
                tx_moyenne=("TX_ok", "mean"),
                gel_jours=("gel", "sum"),
                chaleur_jours=("chaleur", "sum"),
            )
            .reset_index()
        )
        m["departement"] = dep
        m["source_id"] = preuve.source_id
        m["snapshot_seen_at"] = preuve.premier_constat
        mensuels.append(m)
audit = pd.DataFrame(audits)
stations_mois = pd.concat(mensuels, ignore_index=True)
qualite_codes = pd.DataFrame(qualites)
anomalies = (
    pd.concat(exemples, ignore_index=True)
    if exemples
    else pd.DataFrame(columns=["NUM_POSTE", "date", "TM", "TN", "TX", "source_id"])
)
stations_mois["jours_attendus"] = stations_mois.periode.dt.days_in_month
termine = stations_mois.periode + pd.offsets.MonthBegin(1) <= MAINTENANT.tz_localize(None)
for v in ["tm", "tn", "tx"]:
    stations_mois[v + "_complet"] = (
        stations_mois[v + "_jours"].eq(stations_mois.jours_attendus) & termine
    )
    stations_mois.loc[~stations_mois[v + "_complet"], v + "_moyenne"] = np.nan
stations_mois.loc[~stations_mois.tn_complet, "gel_jours"] = np.nan
stations_mois.loc[~stations_mois.tx_complet, "chaleur_jours"] = np.nan
display(audit.select_dtypes("number").sum().to_frame("effectif"))
display(qualite_codes.groupby(["variable", "code"]).lignes.sum().unstack(fill_value=0))
display(anomalies.head())

## Couverture historique

# Cellule 4
# Décrire les stations et la couverture des groupes départementaux.
station_resume = stations_mois.groupby("NUM_POSTE").agg(
    nom=("nom", "first"),
    departement=("departement", "first"),
    latitude=("latitude", "first"),
    longitude=("longitude", "first"),
    altitude=("altitude", "first"),
    debut=("periode", "min"),
    fin=("periode", "max"),
    mois_observes=("periode", "size"),
    mois_tm_complets=("tm_complet", "sum"),
    lat_min=("latitude", "min"),
    lat_max=("latitude", "max"),
    lon_min=("longitude", "min"),
    lon_max=("longitude", "max"),
    alti_min=("altitude", "min"),
    alti_max=("altitude", "max"),
)
station_resume["localisation_variable"] = (
    (station_resume.lat_min != station_resume.lat_max)
    | (station_resume.lon_min != station_resume.lon_max)
    | (station_resume.alti_min != station_resume.alti_max)
)
val = stations_mois.loc[stations_mois.tm_complet].copy()
DEPARTEMENTS = sorted(audit.departement.unique())
couverture = (
    val.groupby(["departement", "periode"])
    .size()
    .unstack()
    .reindex(index=DEPARTEMENTS, columns=MOIS)
    .fillna(0)
)
display(audit[["departement", "debut", "fin", "lignes_periode"]].head())
display(station_resume[["mois_observes", "mois_tm_complets", "altitude"]].describe())
bilan_mesures = pd.DataFrame(
    [
        dict(
            variable=v.upper(),
            jours_observes=int(stations_mois.jours_observes.sum()),
            jours_valides=int(stations_mois[v + "_jours"].sum()),
            jours_absents_ou_ecartes=int(
                stations_mois.jours_observes.sum() - stations_mois[v + "_jours"].sum()
            ),
            stations_mois_complets=int(stations_mois[v + "_complet"].sum()),
        )
        for v in ["tm", "tn", "tx"]
    ]
)
display(bilan_mesures)
fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})
axes[0].imshow(
    couverture.gt(0), aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=1
)
axes[0].set(
    yticks=np.arange(0, len(DEPARTEMENTS), 5),
    yticklabels=DEPARTEMENTS[::5],
    ylabel="Groupe départemental",
    title="Présence d’au moins une station TM complète",
)
axes[0].set_xticks(np.arange(0, 180, 12), MOIS[::12].year)
axes[1].plot(MOIS, couverture.sum())
axes[1].set(xlabel="Mois", ylabel="Stations", title="Nombre de stations complètes")
graphique("01_couverture")

## Indicateur mensuel national

# Cellule 5
# Calculer les températures par groupe puis les proxys métropolitains.
departements_mois = (
    val.groupby(["departement", "periode"])
    .agg(
        tm=("tm_moyenne", "mean"),
        stations=("NUM_POSTE", "nunique"),
        tn=("tn_moyenne", "mean"),
        tx=("tx_moyenne", "mean"),
        jours_gel=("gel_jours", "mean"),
        jours_chaleur=("chaleur_jours", "mean"),
    )
    .reset_index()
)
national = (
    departements_mois.groupby("periode")
    .agg(tm_groupes=("tm", "mean"), groupes=("departement", "nunique"))
    .reindex(MOIS)
)
national.index.name = "periode"
national["groupes"] = national.groupes.fillna(0).astype(int)
national["couverture_groupes"] = national.groupes / len(DEPARTEMENTS)
national["tm_stations"] = val.groupby("periode").tm_moyenne.mean()
national["tm_integrale"] = national.tm_groupes.where(national.groupes.eq(len(DEPARTEMENTS)))
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
axes[0].plot(national.index, national.tm_groupes, label="Groupes équipondérés, panel variable")
axes[0].plot(national.index, national.tm_stations, label="Stations équipondérées", alpha=0.7)
axes[0].set(ylabel="Température (°C)", title="Sensibilité à la pondération")
axes[0].legend()
axes[1].plot(national.index, national.groupes)
axes[1].axhline(len(DEPARTEMENTS), color="grey", ls="--")
axes[1].set(ylabel="Groupes présents", xlabel="Mois")
graphique("02_agregations")
display(national.describe())

## Panel fixe

# Cellule 6
# Fixer le panel sans sélectionner les stations sur les années futures.
reference = stations_mois.loc[stations_mois.periode.between("2012-01-01", "2019-12-01")]
stabilite = reference.groupby("NUM_POSTE").agg(
    lat=("latitude", "nunique"),
    lon=("longitude", "nunique"),
    alt=("altitude", "nunique"),
    lat_interne=("lat_variantes", "max"),
    lon_interne=("lon_variantes", "max"),
    alt_interne=("alti_variantes", "max"),
)
stables = stabilite.index[stabilite.le(1).all(axis=1)]
selection = (
    reference.loc[reference.NUM_POSTE.isin(stables)]
    .groupby(["departement", "NUM_POSTE"])
    .tm_complet.sum()
    .reset_index(name="mois_reference")
)
selection = (
    selection.loc[selection.mois_reference.ge(90)]
    .sort_values(["departement", "mois_reference", "NUM_POSTE"], ascending=[True, False, True])
    .drop_duplicates("departement")
)
fixe = val.merge(selection[["departement", "NUM_POSTE"]], on=["departement", "NUM_POSTE"])
coords = reference.groupby("NUM_POSTE")[["latitude", "longitude", "altitude"]].first()
fixe = fixe.join(coords, on="NUM_POSTE", suffixes=("", "_ref"))
fixe = fixe.loc[
    (fixe.latitude == fixe.latitude_ref)
    & (fixe.longitude == fixe.longitude_ref)
    & (fixe.altitude == fixe.altitude_ref)
]
fixe_mois = fixe.groupby("periode").agg(
    tm=("tm_moyenne", "mean"), stations=("NUM_POSTE", "nunique")
)
national["tm_panel_fixe"] = fixe_mois.tm.where(fixe_mois.stations.eq(len(selection)))
national.loc[national.index < "2020-01-01", "tm_panel_fixe"] = np.nan
national["stations_panel_fixe"] = fixe_mois.stations.reindex(MOIS).fillna(0)
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(national.index, national.tm_groupes, label="Groupes, stations disponibles")
ax.plot(national.index, national.tm_panel_fixe, label=f"Panel fixe ({len(selection)} groupes)")
ax.set(
    xlabel="Mois",
    ylabel="Température (°C)",
    title="Sensibilité à la composition du panel depuis 2020",
)
ax.legend()
if national.tm_panel_fixe.notna().sum() == 0:
    ax.text(
        0.02,
        0.95,
        "Panel fixe : aucun mois simultanément complet",
        transform=ax.transAxes,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.9},
    )
graphique("03_panel_fixe")
display(selection.head())

## Saisonnalité

# Cellule 7
# Comparer les profils mensuels et les différences entre années.
serie = national.loc["2012":"2025", "tm_groupes"]
profils = pd.DataFrame({"temperature": serie, "mois": serie.index.month, "annee": serie.index.year})
profil = profils.groupby("mois").temperature.agg(["mean", "min", "max", "count"])
matrice = profils.pivot(index="annee", columns="mois", values="temperature")
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(profil.index, profil["mean"], marker="o")
axes[0].fill_between(
    profil.index, profil["min"], profil["max"], alpha=0.2, label="Min–max entre années"
)
axes[0].set(xlabel="Mois", ylabel="Température (°C)", title="Cycle saisonnier du proxy")
axes[0].legend()
im = axes[1].imshow(matrice, aspect="auto", cmap="coolwarm")
axes[1].set(
    xticks=range(12),
    xticklabels=range(1, 13),
    yticks=range(len(matrice)),
    yticklabels=matrice.index,
    xlabel="Mois",
    ylabel="Année",
    title="Températures mensuelles (°C)",
)
fig.colorbar(im, ax=axes[1], label="°C")
graphique("04_saisonnalite")
annuel = profils.assign(jours=profils.index.days_in_month)
annuel["somme_ponderee"] = annuel.temperature * annuel.jours
annuel = annuel.groupby("annee").agg(
    somme=("somme_ponderee", "sum"), jours=("jours", "sum"), mois=("temperature", "count")
)
annuel["tm_annuelle"] = (annuel.somme / annuel.jours).where(annuel.mois.eq(12))
display(annuel[["tm_annuelle", "mois"]])

## Variations géographiques

# Cellule 8
# Comparer seulement les groupes présents sur les 96 mois de référence.
geographie = (
    departements_mois.loc[departements_mois.periode.between("2012-01-01", "2019-12-01")]
    .groupby("departement")
    .agg(tm=("tm", "mean"), mois=("tm", "count"))
)
geo_complete = geographie.loc[geographie.mois.eq(96)].sort_values("tm")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
nuage = axes[0].scatter(
    station_resume.longitude,
    station_resume.latitude,
    c=station_resume.altitude,
    s=9,
    cmap="viridis",
    alpha=0.7,
)
axes[0].set(
    xlabel="Longitude (°)", ylabel="Latitude (°)", title="Localisation et altitude des stations"
)
fig.colorbar(nuage, ax=axes[0], label="Altitude (m)")
choix = pd.concat([geo_complete.head(6), geo_complete.tail(6)]).drop_duplicates()
axes[1].barh(choix.index, choix.tm)
axes[1].set(
    xlabel="Température moyenne (°C)",
    ylabel="Groupe",
    title="Groupes froids et chauds, couverture 96 mois",
)
graphique("05_geographie")
display(geo_complete.head())
display(geo_complete.tail())

## Écarts saisonniers, gel et chaleur

# Cellule 9
# Calculer les écarts au profil passé et les jours de gel/chaleur.
base = (
    national.loc["2012":"2019", "tm_groupes"]
    .groupby(national.loc["2012":"2019"].index.month)
    .agg(["mean", "std", "count"])
)
national["tm_ecart_reference"] = national.tm_groupes - national.index.month.map(base["mean"])
national.loc[national.index < "2020-01-01", "tm_ecart_reference"] = np.nan
extremes = stations_mois.groupby("periode").agg(
    gel=("gel_jours", "mean"),
    chaleur=("chaleur_jours", "mean"),
    stations_tn=("tn_complet", "sum"),
    stations_tx=("tx_complet", "sum"),
)
fig, axes = plt.subplots(2, 1, figsize=(13, 7))
axes[0].bar(national.index, national.tm_ecart_reference, width=25)
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set(ylabel="Écart (°C)", title="Écart au profil 2012–2019 depuis 2020")
axes[1].plot(extremes.index, extremes.gel, label="TN < 0 °C")
axes[1].plot(extremes.index, extremes.chaleur, label="TX ≥ 30 °C")
axes[1].set(
    xlabel="Mois",
    ylabel="Jours moyens par station",
    title="Indicateurs descriptifs à panels variables",
)
axes[1].legend()
graphique("06_anomalies_extremes")
tries = national[["tm_ecart_reference", "groupes"]].dropna().sort_values("tm_ecart_reference")
display(pd.concat([tries.head(3), tries.tail(3)]))
display(extremes[["stations_tn", "stations_tx"]].describe())

## Traçabilité temporelle

# Cellule 10
# Préparer les signaux sans inventer les dates de publication.
variantes = {
    "tm_groupes": "meteo_tm_groupes_panel_variable",
    "tm_integrale": "meteo_tm_groupes_couverture_integrale",
    "tm_panel_fixe": "meteo_tm_panel_fixe_2012_2019",
    "tm_ecart_reference": "meteo_tm_ecart_reference_2012_2019",
}
signaux = (
    national[list(variantes)]
    .rename(columns=variantes)
    .reset_index()
    .melt(id_vars="periode", var_name="indicateur", value_name="valeur")
)
signaux["source"] = "Météo-France — climatologie quotidienne"
signaux["available_at"] = pd.NaT
signaux["snapshot_seen_at"] = pd.to_datetime(inventaire.premier_constat, utc=True).max()
signaux["available_at_quality"] = "unknown_historical_publication"
signaux["qualite"] = np.where(signaux.valeur.notna(), "validated_descriptive_proxy", "missing")
signaux["unite"] = "degC"
signaux["territoire"] = "France_metropolitaine_panel_stations_Corse_groupe_20"
signaux = signaux.merge(
    national[["groupes", "couverture_groupes", "stations_panel_fixe"]].reset_index(),
    on="periode",
    how="left",
)
signaux["groupes_panel_attendus"] = np.where(
    signaux.indicateur.eq("meteo_tm_panel_fixe_2012_2019"), len(selection), len(DEPARTEMENTS)
)
display(signaux[["indicateur", "periode", "valeur", "unite"]].head())

# Cellule 11
# Présenter le bilan chiffré et les limites pour validation.
tables = {
    "inventaire_sources": inventaire,
    "audit_fichiers": audit,
    "codes_qualite": qualite_codes,
    "exemples_anomalies": anomalies,
    "bilan_mesures": bilan_mesures,
    "stations": station_resume.reset_index(),
    "stations_mensuelles": stations_mois,
    "departements_mensuels": departements_mois,
    "panel_fixe_selection": selection,
    "indicateurs_nationaux": national.reset_index(),
    "signaux_mensuels": signaux,
    "extremes_descriptifs": extremes.reset_index(),
    "profil_saisonnier": profil.reset_index(),
    "reference_2012_2019": base.reset_index(),
    "moyennes_annuelles": annuel.reset_index(),
}
for nom, table in tables.items():
    table.to_parquet(SORTIE / (nom + ".parquet"), index=False)
    table.to_csv(SORTIE / (nom + ".csv"), index=False, encoding="utf-8-sig")
recap = (
    signaux.loc[signaux.periode.isin(CIBLE)]
    .groupby("indicateur")
    .agg(mois_valides=("valeur", "count"), mois_cible=("periode", "size"))
)
recap["eda"] = np.where(
    recap.mois_valides.gt(0), "oui, proxy descriptif", "non : aucun mois complet"
)
recap["backtest_strict"] = "non : publication historique inconnue"
recap.to_csv(SORTIE / "exploitabilite_gru.csv", encoding="utf-8-sig")
limites = [
    "Proxy métropolitain non officiel, sans pondération population/surface.",
    "Corse regroupée en 20 ; outre-mer absent : vérifier la cohérence territoriale avec Medic’AM.",
    "Panel variable ; mois incomplets non imputés ; valeurs douteuses exclues.",
    "Panel fixe : aucun mois commun complet ; variante non exploitable en l’état. Référence saisonnière 2012–2019 appliquée depuis 2020.",
    "Publication historique inconnue ; fichiers susceptibles de révisions.",
    "Gel/chaleur exploratoires à dénominateurs propres, non exportés comme signaux nationaux validés.",
]
manifest = {
    "cree_le": MAINTENANT.isoformat(),
    "notebook": "05_eda_meteo_france.ipynb",
    "qualites_retenues": ["0", "1"],
    "agregation": "moyenne des jours -> stations complètes -> groupes équipondérés -> moyenne groupes",
    "sources": inventaire.to_dict("records"),
    "limites": limites,
    "entrainement": False,
    "exports": {p.name: empreinte(p) for p in SORTIE.iterdir() if p.is_file()},
}
(SORTIE / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
display(recap)
resume = f"**Données :** {len(compresses)} fichiers, {stations_mois.NUM_POSTE.nunique()} stations et {len(DEPARTEMENTS)} groupes.\n\n**Cible Medic’AM :** {national.loc[CIBLE].tm_groupes.notna().sum()}/175 mois à couverture variable ; {national.loc[CIBLE].tm_integrale.notna().sum()}/175 à couverture intégrale.\n\n**Panel fixe :** {national.tm_panel_fixe.notna().sum()} mois simultanément complets ; variante non exploitable en l’état.\n\n**Saisonnalité :** amplitude moyenne de {profil['mean'].max() - profil['mean'].min():.1f} °C entre le mois le plus froid et le plus chaud.\n\n**Agrégation :** groupes équipondérés, comparés aux stations équipondérées et au panel fixe choisi dans le passé.\n\n**Usage :** séries prêtes pour l’analyse descriptive. Un protocole de disponibilité documenté et une décision sur la couverture territoriale restent nécessaires avant les GRU.\n\n**Limites :**\n{chr(10).join(('- ' + s for s in limites))}\n\n**Suite :** validation de cette préparation avant la source suivante. Aucun entraînement.\n"
(SORTIE / "synthese.md").write_text(
    "# Météo-France — résultats" + chr(10) * 2 + resume, encoding="utf-8"
)
manifest["exports"] = {
    str(p.relative_to(SORTIE)): empreinte(p)
    for p in SORTIE.rglob("*")
    if p.is_file() and p.name not in ["manifest.json", "execution_verifiee.json"]
}
(SORTIE / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)

print("Les résultats sont enregistrés.")
## Résultats enregistrés
## Température et couverture

