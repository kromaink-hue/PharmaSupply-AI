

# Pollens et moisissures RNSA
## Données et paramètres

# Cellule 1
# Importer les outils de lecture et de visualisation.
from pathlib import Path
import hashlib, json, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
BRUT = RACINE / "data/raw/pollens"
MAINTENANT = pd.Timestamp.now(tz="UTC")
MOIS = pd.date_range("2012-01-01", "2026-12-01", freq="MS").as_unit("ns")
CIBLE = MOIS[MOIS <= "2026-07-01"]
TAXONS = {
    "GRAMINEE": "Graminées",
    "BETULA": "Bouleau",
    "AMBROSIA": "Ambroisie",
    "ALTERNAR": "Alternaria",
    "CLADOSPO": "Cladosporium",
}
HORIZONS = [1, 3, 6]
SORTIE = RACINE / "data/processed" / ("rnsa_eda_csv_" + MAINTENANT.strftime("%Y%m%dT%H%M%S%fZ"))
SORTIE.mkdir(parents=True, exist_ok=False)
for dossier in ["figures", "frequence_origine_csv"]:
    (SORTIE / dossier).mkdir()
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.2})


def empreinte(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def graphique(nom):
    plt.tight_layout()
    plt.savefig(SORTIE / "figures" / (nom + ".png"), dpi=140, bbox_inches="tight")
    plt.show()
    plt.close("all")

## Structure des CSV

# Cellule 2
# Repérer uniquement les CSV locaux et afficher leur structure.
fichiers = sorted(p for p in BRUT.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
inventaire = pd.DataFrame(
    [
        dict(
            fichier=str(p.relative_to(RACINE)),
            source_id=empreinte(p),
            octets=p.stat().st_size,
            format="csv",
            annee_nom=int(m[1]) if (m := re.search(r"_(19\d{2}|20\d{2})", p.name)) else None,
        )
        for p in fichiers
    ]
)
inventaire["copie_binaire"] = inventaire.duplicated("source_id")
display(inventaire[["fichier", "octets", "annee_nom"]].head())
p_csv = next(BRUT.rglob("Annual_File_AGEN_2012.csv"))
display(pd.read_csv(p_csv, sep=";", nrows=5))
creneaux_csv = pd.DataFrame(
    [
        dict(
            code_source=f"{centre:02d}00",
            debut_heure=centre - 1,
            fin_heure=centre + 1,
            duree_heures=2,
            intervalle=f"{centre - 1:02d} h–{centre + 1:02d} h",
            unite="nombre_compte",
            definition="Comptage sur cet intervalle de deux heures",
        )
        for centre in range(1, 24, 2)
    ]
)
display(creneaux_csv[["code_source", "intervalle", "unite"]])
print(len(inventaire), "CSV présents")

## Totaux quotidiens

# Cellule 3
# Lire les CSV sans remplacer les blancs par zéro.
observations, statistiques, audits, qualite_totaux, dates_invalides = [], [], [], [], []
for ligne in inventaire.itertuples():
    p = RACINE / ligne.fichier
    if ligne.copie_binaire:
        audits.append(
            dict(fichier=ligne.fichier, source_id=ligne.source_id, statut="copie_binaire", lignes=0)
        )
        continue
    try:
        d = pd.read_csv(p, sep=";", encoding="utf-8-sig", dtype=str)
    except pd.errors.EmptyDataError:
        audits.append(
            dict(fichier=ligne.fichier, source_id=ligne.source_id, statut="fichier_vide", lignes=0)
        )
        continue
    if d.empty:
        audits.append(
            dict(
                fichier=ligne.fichier,
                source_id=ligne.source_id,
                statut="sans_observation",
                lignes=0,
            )
        )
        continue
    entete = list(d.columns)
    if entete[3:] != creneaux_csv.code_source.tolist() + ["Total"]:
        raise ValueError(f"Colonnes CSV inattendues dans {p.name}")
    d = d.rename(columns={entete[0]: "date_source", entete[1]: "station", entete[2]: "taxon"})
    d["date"] = pd.to_datetime(d.date_source, format="%d/%m/%Y", errors="coerce").astype(
        "datetime64[ns]"
    )
    d["station"] = d.station.str.strip().str.upper()
    d["taxon"] = d.taxon.str.strip().str.upper()
    d["source_id"] = ligne.source_id
    d["ligne_source"] = np.arange(len(d)) + 2
    if d.date.isna().any():
        dates_invalides.append(
            d.loc[
                d.date.isna(),
                ["source_id", "ligne_source", "date_source", "station", "taxon", "Total"],
            ]
        )
    retenu = d.date.between("2012-01-01", "2026-12-31")
    audits.append(
        dict(
            fichier=ligne.fichier,
            source_id=ligne.source_id,
            statut="lu_csv" if retenu.any() else "hors_periode",
            lignes=len(d),
            lignes_periode=int(retenu.sum()),
            debut=d.date.min(),
            fin=d.date.max(),
            dates_invalides=int(d.date.isna().sum()),
            taxons=d.taxon.nunique(),
        )
    )
    d = d.loc[retenu].copy()
    if d.empty:
        continue
    # Garder les créneaux et le Total d'origine dans les observations natives.
    d.to_parquet(SORTIE / "frequence_origine_csv" / (ligne.source_id + ".parquet"), index=False)
    total_brut = d.Total.str.strip()
    total = pd.to_numeric(total_brut, errors="coerce")
    absent = total_brut.isna() | total_brut.eq("")
    illisible = ~absent & total.isna()
    non_fini = total.notna() & ~np.isfinite(total)
    qualite_totaux.append(
        dict(
            source_id=ligne.source_id,
            lignes=len(d),
            totaux_absents=int(absent.sum()),
            totaux_illisibles=int(illisible.sum()),
            totaux_non_finis=int(non_fini.sum()),
            totaux_negatifs=int(total.lt(0).sum()),
        )
    )
    d["total_numerique"] = total.mask(non_fini)
    for taxon, g in d.groupby("taxon"):
        v = g.total_numerique
        statistiques.append(
            dict(
                source_id=ligne.source_id,
                format="csv",
                station=g.station.iloc[0],
                taxon=taxon,
                cellules_presentes=len(g),
                valeurs_renseignees=int(v.notna().sum()),
                valeurs_negatives=int(v.lt(0).sum()),
                maximum=v.max(),
                somme=v.sum(min_count=1),
            )
        )
    z = d.loc[
        d.taxon.isin(TAXONS), ["date", "station", "taxon", "source_id", "ligne_source"]
    ].copy()
    z["valeur_source"] = d.loc[z.index, "Total"]
    z["valeur"] = d.loc[z.index, "total_numerique"]
    z["format_source"] = "csv_total_fourni"
    z["total_illisible"] = illisible.loc[z.index] | non_fini.loc[z.index]
    observations.append(z)
obs = pd.concat(observations, ignore_index=True)
obs["negatif"] = obs.valeur.lt(0)
obs["unite_source"] = "nombre_compte_total_quotidien_fourni"
obs["definition_source"] = (
    "Total quotidien fourni dans le CSV ; créneaux de deux heures, 0100 = 00 h–02 h"
)
audit = pd.DataFrame(audits)
stats_taxons = pd.DataFrame(statistiques)
controle_totaux = pd.DataFrame(qualite_totaux)
lignes_dates_invalides = (
    pd.concat(dates_invalides, ignore_index=True)
    if dates_invalides
    else pd.DataFrame(
        columns=["source_id", "ligne_source", "date_source", "station", "taxon", "Total"]
    )
)
display(audit.groupby("statut").agg(fichiers=("fichier", "size"), lignes=("lignes", "sum")))
display(controle_totaux.drop(columns="source_id").sum().to_frame("effectif"))

## Jours renseignés et manquants

# Cellule 4
# Réunir les observations d'une même journée sans additionner les doublons.
cles = ["station", "date", "taxon"]
groupes = obs.groupby(cles, sort=False)
jours = groupes.agg(
    valeur=("valeur", "first"),
    sources=("source_id", "nunique"),
    lignes_sources=("source_id", "size"),
    negatif=("negatif", "any"),
    total_illisible=("total_illisible", "any"),
)
jours["valeurs_distinctes"] = groupes.valeur.nunique(dropna=False)
jours["conflit"] = jours.valeurs_distinctes.gt(1)
jours["jour_en_fichier"] = True
jours.loc[jours.conflit | jours.negatif | jours.total_illisible, "valeur"] = np.nan
conflits = obs.merge(jours.loc[jours.conflit].reset_index()[cles], on=cles, how="inner")

# Ajouter uniquement les dates et les taxons : aucune valeur de comptage n'est inventée.
calendrier = pd.date_range("2012-01-01", "2026-12-31", freq="D").as_unit("ns")
index_quotidien = pd.MultiIndex.from_product(
    [sorted(obs.station.dropna().unique()), calendrier, list(TAXONS)], names=cles
)
quotidien = jours.reindex(index_quotidien).reset_index()
for c in ["jour_en_fichier", "conflit", "negatif", "total_illisible"]:
    quotidien[c] = quotidien[c].fillna(False).astype(bool)
for c in ["sources", "lignes_sources", "valeurs_distinctes"]:
    quotidien[c] = quotidien[c].fillna(0).astype(int)
quotidien["qualite"] = np.select(
    [
        ~quotidien.jour_en_fichier,
        quotidien.conflit,
        quotidien.negatif,
        quotidien.total_illisible,
        quotidien.valeur.isna(),
    ],
    [
        "absent_from_csv",
        "conflicting_csv_totals",
        "invalid_negative",
        "invalid_total",
        "missing_total",
    ],
    default="csv_total_fourni",
)
display(quotidien.groupby(["taxon", "qualite"]).size().unstack(fill_value=0))

## Couverture

# Cellule 5
# Distinguer la présence de fichiers de la présence de comptages utilisables.
quotidien["annee"] = quotidien.date.dt.year
quotidien["station_renseignee"] = quotidien.station.where(quotidien.valeur.notna())
couverture = (
    quotidien.groupby(["taxon", "annee"])
    .agg(
        stations=("station_renseignee", "nunique"),
        jours_stations=("jour_en_fichier", "sum"),
        jours_renseignes=("valeur", "count"),
    )
    .reset_index()
)
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for taxon, g in couverture.groupby("taxon"):
    axes[0].plot(g.annee, g.stations, marker="o", label=TAXONS[taxon])
    axes[1].plot(g.annee, g.jours_renseignes, label=TAXONS[taxon])
axes[0].set(ylabel="Stations renseignées", title="Stations avec au moins un Total utilisable")
axes[0].legend(ncol=3)
axes[1].set(
    xlabel="Année", ylabel="Jours-stations renseignés", title="Couverture effective des totaux CSV"
)
graphique("01_couverture")
display(couverture)
station_resume = (
    quotidien.groupby(["station", "taxon"])
    .agg(
        jours_presents=("jour_en_fichier", "sum"),
        jours_renseignes=("valeur", "count"),
        maximum=("valeur", "max"),
    )
    .reset_index()
)
dates_presentes = (
    quotidien.loc[quotidien.jour_en_fichier]
    .groupby(["station", "taxon"])
    .date.agg(debut="min", fin="max")
)
station_resume = station_resume.merge(dates_presentes, on=["station", "taxon"], how="left")
display(station_resume.head())

## Agrégation mensuelle

# Cellule 6
# Préparer les moyennes par station et les masques de couverture.
quotidien["periode"] = quotidien.date.dt.to_period("M").dt.to_timestamp().astype("datetime64[ns]")
station_mois = (
    quotidien.groupby(["station", "taxon", "periode"])
    .agg(
        moyenne_renseignee=("valeur", "mean"),
        jours_renseignes=("valeur", "count"),
        jours_en_fichier=("jour_en_fichier", "sum"),
        maximum=("valeur", "max"),
    )
    .reset_index()
)
station_mois["jours_absents_du_csv"] = (
    station_mois.periode.dt.days_in_month - station_mois.jours_en_fichier
)
station_mois["totaux_non_utilisables"] = (
    station_mois.jours_en_fichier - station_mois.jours_renseignes
)
station_mois["jours_attendus"] = station_mois.periode.dt.days_in_month
station_mois["part_renseignee"] = station_mois.jours_renseignes / station_mois.jours_attendus
station_mois["mois_termine"] = station_mois.periode + pd.offsets.MonthBegin(
    1
) <= MAINTENANT.tz_localize(None)
station_mois["moyenne_90"] = station_mois.moyenne_renseignee.where(
    station_mois.part_renseignee.ge(0.9) & station_mois.mois_termine
)
obs["periode"] = obs.date.dt.to_period("M").dt.to_timestamp().astype("datetime64[ns]")
provenance_station_mois = (
    obs.groupby(["station", "taxon", "periode", "source_id"])
    .size()
    .reset_index(name="lignes_sources")
)
index = pd.MultiIndex.from_product([list(TAXONS), MOIS], names=["taxon", "periode"])
nationaux = (
    station_mois.groupby(["taxon", "periode"])
    .agg(
        moyenne_jours_renseignes=("moyenne_renseignee", "mean"),
        moyenne_90=("moyenne_90", "mean"),
        stations_renseignees=("moyenne_renseignee", "count"),
        stations_90=("moyenne_90", "count"),
    )
    .reindex(index)
)
for c in ["stations_renseignees", "stations_90"]:
    nationaux[c] = nationaux[c].fillna(0).astype(int)
sensibilite = []
for seuil in [0.75, 0.9, 1.0]:
    g = station_mois.loc[station_mois.part_renseignee.ge(seuil) & station_mois.mois_termine]
    z = g.groupby(["taxon", "periode"]).moyenne_renseignee.agg(["mean", "count"]).reset_index()
    z["seuil_jours_renseignes"] = seuil
    sensibilite.append(z)
sensibilite = pd.concat(sensibilite, ignore_index=True)
fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for ax, taxon in zip(axes, ["GRAMINEE", "BETULA", "AMBROSIA"]):
    g = nationaux.loc[taxon]
    ax.plot(g.index, g.moyenne_jours_renseignes, label="Jours renseignés")
    ax.plot(g.index, g.moyenne_90, label="Couverture station ≥90 %")
    ax.set(title=TAXONS[taxon], ylabel="Comptage quotidien\nmoyen (CSV)")
    ax.legend()
axes[-1].set_xlabel("Mois")
graphique("02_series_mensuelles")
display(
    nationaux.reset_index()
    .loc[lambda d: d.periode.isin(CIBLE)]
    .groupby("taxon")
    .agg(mois_descriptifs=("moyenne_jours_renseignes", "count"), mois_90=("moyenne_90", "count"))
)
display(sensibilite.groupby(["taxon", "seuil_jours_renseignes"])["mean"].count())

## Saisonnalité

# Cellule 7
# Comparer les profils saisonniers sans mélanger les taxons.
saison = nationaux.reset_index()
saison = saison.loc[saison.periode.between("2012-01-01", "2025-12-01")].copy()
saison["mois"] = saison.periode.dt.month
profil = saison.groupby(["taxon", "mois"]).moyenne_jours_renseignes.agg(
    ["median", "min", "max", "count"]
)
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
for ax, taxon in zip(axes.flat, TAXONS):
    g = profil.loc[taxon]
    ax.plot(g.index, g["median"], marker="o")
    ax.fill_between(g.index, g["min"], g["max"], alpha=0.2)
    ax.set(title=TAXONS[taxon], xlabel="Mois", ylabel="Comptage quotidien moyen (CSV)")
axes.flat[-1].axis("off")
graphique("03_saisonnalite")
pics = (
    profil.reset_index()
    .sort_values("median")
    .groupby("taxon")
    .tail(1)[["taxon", "mois", "median", "count"]]
)
display(pics)

## Différences entre stations

# Cellule 8
# Comparer les stations sur la référence 2012–2019.
spatial = (
    station_mois.loc[station_mois.periode.between("2012-01-01", "2019-12-01")]
    .groupby(["taxon", "station"])
    .agg(
        moyenne=("moyenne_renseignee", "mean"),
        mois_renseignes=("moyenne_renseignee", "count"),
        mois_90=("moyenne_90", "count"),
    )
    .reset_index()
)
fig, axes = plt.subplots(3, 1, figsize=(13, 10))
for ax, taxon in zip(axes, ["GRAMINEE", "BETULA", "AMBROSIA"]):
    g = (
        spatial.loc[spatial.taxon.eq(taxon) & spatial.mois_renseignes.ge(24)]
        .sort_values("moyenne")
        .tail(12)
    )
    ax.barh(g.station, g.moyenne)
    ax.set(
        title=TAXONS[taxon] + " — sites avec au moins 24 mois renseignés",
        xlabel="Comptage quotidien moyen (CSV)",
    )
graphique("04_stations")
display(spatial.sort_values("moyenne", ascending=False).groupby("taxon").head(5))

## Relations avec Medic’AM

# Cellule 9
# Charger le lot Medic’AM conservé par les notebooks précédents.
chemin_medicam = RACINE / "data/processed/medicam_20261104T161143750368Z/medicam_atc3.parquet"
medicam = pd.read_parquet(chemin_medicam)
medicam["mois"] = pd.to_datetime(medicam.mois)
boites = medicam.pivot(index="mois", columns="atc3", values="nombre_boites").reindex(MOIS)
comptages = nationaux.moyenne_jours_renseignes.unstack("taxon").reindex(MOIS)
correlations = []
for retard in [0, 1, 3, 6]:
    for taxon in TAXONS:
        for atc3 in boites:
            for mode, x, y in [
                ("brut", comptages[taxon], boites[atc3]),
                ("difference_12_mois", comptages[taxon].diff(12), boites[atc3].diff(12)),
            ]:
                couples = (
                    pd.concat([x.shift(retard).rename("pollen"), y.rename("boites")], axis=1)
                    .loc[CIBLE]
                    .dropna()
                )
                rho = (
                    couples.pollen.rank().corr(couples.boites.rank())
                    if len(couples) >= 24
                    else np.nan
                )
                correlations.append(
                    dict(
                        taxon=taxon,
                        atc3=atc3,
                        retard_mois=retard,
                        mode=mode,
                        n=len(couples),
                        rho_spearman=rho,
                    )
                )
correlations = pd.DataFrame(correlations)
fig, axes = plt.subplots(2, 1, figsize=(13, 7))
for ax, mode in zip(axes, ["brut", "difference_12_mois"]):
    mat = correlations.loc[correlations.retard_mois.eq(0) & correlations["mode"].eq(mode)].pivot(
        index="taxon", columns="atc3", values="rho_spearman"
    )
    im = ax.imshow(mat, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(
        xticks=range(len(mat.columns)),
        xticklabels=mat.columns,
        yticks=range(len(mat)),
        yticklabels=[TAXONS[t] for t in mat.index],
        title=mode,
    )
    fig.colorbar(im, ax=ax, label="ρ de Spearman")
graphique("05_relations_atc3")
display(
    correlations.loc[
        correlations.atc3.isin(["R06A", "R01A", "S01G"]) & correlations.retard_mois.eq(0)
    ]
)

## Unités et disponibilité

# Cellule 10
# Préparer le schéma commun avec les réserves explicites.
signaux = nationaux.reset_index().melt(
    id_vars=["taxon", "periode", "stations_renseignees", "stations_90"],
    value_vars=["moyenne_jours_renseignes", "moyenne_90"],
    var_name="methode",
    value_name="valeur",
)
signaux["indicateur"] = "rnsa | " + signaux.taxon + " | " + signaux.methode
signaux["source"] = "RNSA / CSV locaux ; Total quotidien fourni"
signaux["unite"] = "nombre_compte_par_jour"
signaux["territoire"] = "reseau_stations_archive_non_pondere_geographie_non_documentee"
signaux["definition"] = (
    "Moyenne des stations des totaux quotidiens CSV renseignés ; sans imputation ; méthode et couverture identifiées séparément."
)
signaux["available_at"] = pd.Series(pd.NaT, index=signaux.index, dtype="datetime64[ns, UTC]")
signaux["snapshot_seen_at"] = MAINTENANT
signaux["available_at_quality"] = "unknown_historical_publication"
signaux["qualite"] = np.where(
    signaux.valeur.notna(), "csv_counts_publication_and_representativity_to_document", "missing"
)
signaux["horizons_mois"] = "1,3,6"
recap = (
    signaux.loc[signaux.periode.isin(CIBLE)]
    .groupby(["taxon", "methode"])
    .agg(mois_valides=("valeur", "count"), mois_cible=("periode", "size"))
    .reset_index()
)
recap["eda"] = "descriptif sous réserve de couverture"
recap["gru_consolide"] = "candidat CSV ; couverture, représentativité et publication à documenter"
display(recap)

# Cellule 11
# Enregistrer les comptages, leur couverture et leur provenance.
tables = {
    "creneaux_comptage_csv": creneaux_csv,
    "inventaire_sources": inventaire,
    "audit_fichiers": audit,
    "statistiques_taxons_sources": stats_taxons,
    "controle_totaux_sources": controle_totaux,
    "lignes_dates_invalides": lignes_dates_invalides,
    "observations_sources_taxons_cibles": obs,
    "observations_quotidiennes": quotidien.drop(columns="station_renseignee"),
    "valeurs_contradictoires": conflits,
    "couverture_annuelle": couverture,
    "stations": station_resume,
    "stations_mensuelles": station_mois,
    "provenance_station_mois": provenance_station_mois,
    "indicateurs_nationaux": nationaux.reset_index(),
    "sensibilite_couverture": sensibilite,
    "profil_saisonnier": profil.reset_index(),
    "comparaison_stations_reference": spatial,
    "correlations_atc3": correlations,
    "signaux_mensuels": signaux,
    "exploitabilite_gru": recap,
}
for nom, table in tables.items():
    t = table.copy()
    t.columns.name = None
    for c in t:
        if pd.api.types.is_datetime64_any_dtype(t[c]):
            t[c] = t[c].astype(
                "datetime64[ns, UTC]"
                if isinstance(t[c].dtype, pd.DatetimeTZDtype)
                else "datetime64[ns]"
            )
    t.to_parquet(SORTIE / (nom + ".parquet"), index=False)
    if nom not in ["observations_sources_taxons_cibles", "observations_quotidiennes"]:
        t.to_csv(SORTIE / (nom + ".csv"), index=False, encoding="utf-8-sig")
manifest = {
    "cree_le": MAINTENANT.isoformat(),
    "notebook": "08_eda_rnsa_pollens_moisissures.ipynb",
    "dossier_brut": str(BRUT.relative_to(RACINE)),
    "formats_utilises": ["csv"],
    "sources": inventaire.to_dict("records"),
    "taxons_detailles": TAXONS,
    "valeur_quotidienne": "Total fourni dans le CSV, sans recalcul à partir des créneaux",
    "unite_quotidienne": "nombre_compte_total_quotidien_fourni",
    "unite_mensuelle": "nombre_compte_par_jour",
    "creneaux": "12 intervalles de deux heures ; 0100 = 00 h–02 h",
    "blancs": "totaux manquants et jours absents conservés ; aucun remplacement par zéro",
    "doublons": "copies identiques dédupliquées ; totaux contradictoires laissés manquants",
    "agregation": "moyenne des totaux quotidiens renseignés par station, puis moyenne simple des stations",
    "couverture": "jours utilisables / jours calendaires ; variantes 75/90/100 % ; mois terminé requis pour les variantes filtrées",
    "geographie": "réseau non pondéré ; aucune pondération de population",
    "available_at": "publication historique inconnue ; snapshot local conservé séparément",
    "horizons_mois": HORIZONS,
    "frequence_gru": "mensuelle",
    "entrainement": False,
    "medicam_sha256": empreinte(chemin_medicam),
}
(SORTIE / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
# Indiquer explicitement le lot CSV à réutiliser pour les prochaines étapes.
reference = {
    "notebook": manifest["notebook"],
    "dossier": str(SORTIE.relative_to(RACINE)),
    "formats_utilises": ["csv"],
    "mesure": "Total quotidien fourni",
    "cree_le": MAINTENANT.isoformat(),
}
(RACINE / "data/metadata/rnsa_export_courant.json").write_text(
    json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8"
)
# Résumer la couverture des indicateurs du lot.
resume = recap.pivot(index="taxon", columns="methode", values="mois_valides")
lignes = [
    "# RNSA : totaux quotidiens CSV",
    "",
    "Indicateurs calculés uniquement à partir du Total fourni. Jours manquants conservés, aucun remplacement par zéro.",
    "",
    "| Taxon | Mois descriptifs / 175 | Couverture station ≥90 % |",
    "|---|---:|---:|",
]
for taxon, libelle in TAXONS.items():
    lignes.append(
        f"| {libelle} | {resume.loc[taxon, 'moyenne_jours_renseignes']} | {resume.loc[taxon, 'moyenne_90']} |"
    )
lignes.extend(
    [
        "",
        "Moyenne simple du réseau, sans pondération de population. Dates historiques de publication inconnues. Fréquence mensuelle ; horizons 1, 3 et 6 mois.",
    ]
)
(SORTIE / "synthese.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")

print("Les comptages CSV et les indicateurs mensuels sont enregistrés.")
## Résultats enregistrés
## Séries polliniques disponibles

