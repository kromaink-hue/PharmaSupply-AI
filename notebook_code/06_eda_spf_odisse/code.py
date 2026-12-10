

# Indicateurs SPF et Odissé
## Données et paramètres

# Cellule 1
# Importer les bibliothèques nécessaires à l’analyse.
from pathlib import Path
import hashlib, json, re, unicodedata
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
FENETRES_MOIS = [12, 24]
ALERTES_SEMAINES = [2, 4]
SORTIE = RACINE / "data/processed" / ("spf_odisse_eda_" + MAINTENANT.strftime("%Y%m%dT%H%M%S%fZ"))
SORTIE.mkdir(parents=True, exist_ok=False)
(SORTIE / "figures").mkdir()
plt.rcParams.update({"figure.figsize": (12, 4), "axes.grid": True, "grid.alpha": 0.25})


def empreinte(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def texte(s):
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


print("Cible :", len(CIBLE), "mois ; horizons :", HORIZONS_MOIS)

## Sources et unités

# Cellule 2
# Inventorier les fichiers et repérer les copies binaires.
fichiers = sorted(
    (
        p
        for base in ["spf", "odisse"]
        for p in (RACINE / "data/raw" / base).rglob("*")
        if p.is_file()
    )
)
inventaire = pd.DataFrame(
    [
        dict(
            fichier=str(p.relative_to(RACINE)),
            source_id=empreinte(p),
            octets=p.stat().st_size,
            extension="".join(p.suffixes),
            snapshot_seen_at=MAINTENANT.isoformat(),
        )
        for p in fichiers
    ]
)
inventaire["copie_binaire"] = inventaire.duplicated("source_id")
metas = []


def trouver_meta(x, chemin):
    if isinstance(x, dict):
        if "dataset_id" in x and "metas" in x:
            m = x["metas"]
            d = m.get("default", {})
            st = m.get("standard-insee", {})
            metas.append(
                dict(
                    dataset_id=x["dataset_id"],
                    fichier=chemin,
                    titre=d.get("title"),
                    description=re.sub("<[^>]+>", " ", d.get("description") or ""),
                    territoire=st.get("couverture-geographique") or d.get("territory"),
                    avertissement=st.get("avertissement"),
                    modification=d.get("modified"),
                    couverture_annoncee=m.get("dcat", {}).get("temporal"),
                    champs=x.get("fields", []),
                )
            )
        for v in x.values():
            if isinstance(v, (list, dict)):
                trouver_meta(v, chemin)
    elif isinstance(x, list):
        for v in x:
            trouver_meta(v, chemin)


for p in fichiers:
    if p.suffix.lower() == ".json":
        trouver_meta(json.loads(p.read_text(encoding="utf-8-sig")), str(p.relative_to(RACINE)))
metadonnees = pd.DataFrame(metas).drop_duplicates(["dataset_id", "fichier"])
alias = {}
for champs in metadonnees.champs:
    for f in champs:
        if f.get("label"):
            alias[f["label"]] = f["name"]
alias.update(
    {
        "1er jour de la semaine": "date_complet",
        "Classe d'âge": "sursaud_cl_age_gene",
        "Département Code": "dep",
        "Département": "libgeo",
        "Région Code": "reg",
        "Région": "reglib",
        "Semaine": "semaine",
    }
)
display(inventaire[["fichier", "octets", "copie_binaire"]].head(5))
display(
    metadonnees[["dataset_id", "titre", "couverture_annoncee"]]
    .drop_duplicates("dataset_id")
    .head(15)
)
print(
    "Fichiers :",
    len(inventaire),
    "; CSV :",
    inventaire.extension.eq(".csv").sum(),
    "; copies binaires :",
    inventaire.copie_binaire.sum(),
)

## Nettoyage

# Cellule 3
# Lire les CSV en détectant leur séparateur réel.
observations, audits, tableaux_bord, variantes = ([], [], [], [])
for p in fichiers:
    if p.suffix.lower() != ".csv":
        continue
    preuve = inventaire.loc[inventaire.fichier.eq(str(p.relative_to(RACINE)))].iloc[0]
    with p.open(encoding="utf-8-sig") as f:
        entete = f.readline()
    sep = ";" if entete.count(";") > entete.count(",") else ","
    d = pd.read_csv(p, sep=sep, encoding="utf-8-sig", dtype=str)
    d.columns = d.columns.str.replace("\ufeff", "", regex=False).str.strip()
    bas = texte(str(p.relative_to(RACINE)))
    role = ""
    if "week" in d and "inc100" in d or "sentinelles" in bas or "rusmg" in bas:
        role = "Réseau Sentinelles : séparé de cette EDA"
    elif "ma-region-" in bas:
        role = "Tableau de bord IRA arrondi : audit séparé"
        b = d.copy()
        b["source_id"] = preuve.source_id
        tableaux_bord.append(b)
    elif "variants" in bas:
        role = "Variants COVID : fréquence mensuelle, audit séparé"
        b = d.copy()
        b["source_id"] = preuve.source_id
        variantes.append(b)
    elif preuve.copie_binaire:
        role = "Copie binaire : provenance conservée"
    else:
        d = d.rename(
            columns={
                c: alias[c]
                for c in d
                if c in alias
                and (
                    str(alias[c]).startswith("taux_")
                    or c
                    in [
                        "1er jour de la semaine",
                        "Classe d'âge",
                        "Département Code",
                        "Département",
                        "Région Code",
                        "Région",
                        "Semaine",
                    ]
                )
            }
        )
        if "date_complet" in d:
            mesures = [c for c in d if c.startswith("taux_")]
            if not mesures:
                raise ValueError(
                    "Les données sources demandent une vérification avant ce traitement."
                )
            identifiants = ["date_complet", "semaine", "sursaud_cl_age_gene"]
            niveau = (
                "departement"
                if "dep" in d
                else "region"
                if "region" in d or "reg" in d
                else "national"
            )
            geo = (
                d["dep"]
                if niveau == "departement"
                else (d["region"] if "region" in d else d["reg"])
                if niveau == "region"
                else pd.Series("FR", index=d.index)
            )
            z = d[identifiants + mesures].copy()
            z["geo"] = geo
            z["niveau"] = niveau
            z = z.melt(
                id_vars=identifiants + ["geo", "niveau"],
                value_vars=mesures,
                var_name="champ",
                value_name="valeur_source",
            )
            parties = z.champ.str.extract("taux_(passages|hospit|actes)_(.+)_(sau|sos)")
            if not parties.notna().all().all():
                raise ValueError(
                    "Les données sources demandent une vérification avant ce traitement."
                )
            z["reseau"] = "SurSaUD"
            z["theme"] = parties[1]
            z["mesure"] = parties[0]
            z["age"] = z.sursaud_cl_age_gene
            z["date"] = z.date_complet
            z["semaine_source"] = z.semaine
            z["unite"] = z.mesure.map(
                {
                    "passages": "pour_100000_passages_codes",
                    "hospit": "pour_100000_hospitalisations_apres_urgences_codees",
                    "actes": "pour_100000_actes_SOS_codes",
                }
            )
            role = "SurSaUD " + niveau
        elif {"theme", "valeur", "reg", "date"}.issubset(d):
            reseau = (
                "RENAL"
                if "renal" in bas
                else "RELAB"
                if "relab" in bas
                else "CepiDc"
                if "deces" in bas
                else None
            )
            z = pd.DataFrame(
                dict(
                    reseau=reseau,
                    theme=d.theme,
                    mesure=d.indicateur.map(texte),
                    age=d.categorie,
                    date=d.date,
                    semaine_source=d.date_lib,
                    geo=d.reg,
                    niveau=np.where(d.reg.eq("99"), "national", "region"),
                    unite=d.unite,
                    valeur_source=d.valeur,
                )
            )
            role = reseau + " virologie/décès"
        else:
            raise ValueError("Schéma non reconnu : " + str(p))
        z["source_id"] = preuve.source_id
        z["fichier"] = preuve.fichier
        if "champ" in z:
            z["ligne_source"] = np.tile(np.arange(len(d)) + 2, len(mesures))
        else:
            z["ligne_source"] = np.arange(len(d)) + 2
        observations.append(
            z[
                [
                    "reseau",
                    "theme",
                    "mesure",
                    "age",
                    "date",
                    "semaine_source",
                    "geo",
                    "niveau",
                    "unite",
                    "valeur_source",
                    "source_id",
                    "fichier",
                    "ligne_source",
                ]
            ]
        )
    col_date = next(
        (
            c
            for c in ["date_complet", "1er jour de la semaine", "date", "Date", "date_lib"]
            if c in d
        ),
        None,
    )
    dates = (
        pd.to_datetime(d[col_date], errors="coerce")
        if col_date
        else pd.Series(pd.NaT, index=d.index)
    )
    audits.append(
        dict(
            fichier=preuve.fichier,
            source_id=preuve.source_id,
            lignes=len(d),
            colonnes=" | ".join(d.columns),
            role=role,
            debut=str(dates.min()),
            fin=str(dates.max()),
            valeurs_absentes=int(d.isna().sum().sum()),
        )
    )
audit = pd.DataFrame(audits)
obs = pd.concat(observations, ignore_index=True)
obs["date"] = pd.to_datetime(obs.date, errors="coerce")
obs["valeur"] = pd.to_numeric(obs.valeur_source.str.replace(",", ".", regex=False), errors="coerce")
obs["iso_attendue"] = (
    obs.date.dt.isocalendar().year.astype(str)
    + "-S"
    + obs.date.dt.isocalendar().week.astype(str).str.zfill(2)
)
obs["date_valide"] = (
    obs.date.notna() & obs.date.dt.day_of_week.eq(0) & obs.iso_attendue.eq(obs.semaine_source)
)
obs["valeur_invalide"] = (
    obs.valeur.lt(0)
    | (obs.unite == "%") & obs.valeur.gt(100)
    | obs.unite.str.startswith("pour_100000") & obs.valeur.gt(100000)
)
obs["texte_non_numerique"] = obs.valeur_source.notna() & obs.valeur.isna()
cles = ["reseau", "theme", "mesure", "age", "geo", "niveau", "unite", "date"]
comparaison = (
    obs.assign(signature=obs.valeur.fillna(-1)).groupby(cles, dropna=False).signature.nunique()
)
cles_conflit = comparaison[comparaison.gt(1)].reset_index()[cles]
obs = obs.merge(cles_conflit.assign(conflit=True), on=cles, how="left")
obs["conflit"] = obs.conflit.fillna(False).astype(bool)
conflits = obs.loc[obs.conflit].copy()
hebdo = obs.drop_duplicates(cles).copy()
hebdo["qualite"] = np.select(
    [hebdo.conflit, ~hebdo.date_valide, hebdo.valeur_invalide, hebdo.valeur.isna()],
    ["conflicting_versions", "invalid_date", "invalid_value", "missing"],
    default="validated_descriptive",
)
hebdo.loc[~hebdo.qualite.eq("validated_descriptive"), "valeur"] = np.nan
hebdo["serie_id"] = hebdo.reseau.astype(str)
for cle in ["theme", "mesure", "age", "geo", "unite"]:
    hebdo["serie_id"] = hebdo.serie_id + " | " + hebdo[cle].astype(str)
display(audit[["fichier", "lignes", "role", "debut", "fin"]])
display(hebdo.groupby(["reseau", "qualite"]).size().unstack(fill_value=0))
print(
    "Observations sources :",
    len(obs),
    "; observations uniques :",
    len(hebdo),
    "; clés contradictoires :",
    len(cles_conflit),
)

## Couverture historique

# Cellule 4
# Mesurer la couverture réelle de chaque série nationale.
national = hebdo.loc[
    hebdo.niveau.eq("national") & hebdo.date.between("2012-01-01", "2026-12-31")
].copy()
couverture = []
for identifiant, g in national.groupby("serie_id"):
    semaines = pd.date_range(g.date.min(), g.date.max(), freq="W-MON")
    couverture.append(
        dict(
            serie_id=identifiant,
            reseau=g.reseau.iloc[0],
            theme=g.theme.iloc[0],
            mesure=g.mesure.iloc[0],
            age=g.age.iloc[0],
            unite=g.unite.iloc[0],
            debut=g.date.min(),
            fin=g.date.max(),
            semaines_presentes=len(g),
            semaines_absentes=len(semaines.difference(g.date)),
            valeurs_manquantes=int(g.valeur.isna().sum()),
        )
    )
couverture = pd.DataFrame(couverture)
display(
    couverture.groupby(["reseau", "theme"]).agg(
        debut=("debut", "min"),
        fin=("fin", "max"),
        series=("serie_id", "size"),
        manquants=("valeurs_manquantes", "sum"),
    )
)
principales = national.loc[
    national.reseau.eq("SurSaUD")
    & national.mesure.eq("passages")
    & (national.age.eq("Tous âges") | national.theme.eq("bronchio"))
].copy()
matrice = principales.pivot(index="date", columns="theme", values="valeur").reindex(
    pd.date_range("2012-01-02", "2026-12-28", freq="W-MON")
)
fig, ax = plt.subplots(figsize=(13, 4))
ax.imshow(matrice.notna().T, aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
positions = [i for i, d in enumerate(matrice.index) if d.month == 1 and d.day <= 7]
ax.set(
    yticks=range(len(matrice.columns)),
    yticklabels=matrice.columns,
    xticks=positions,
    xticklabels=matrice.index[positions].year,
    xlabel="Année",
    ylabel="Indicateur",
    title="Présence des taux nationaux de passages aux urgences",
)
graphique("01_couverture")

## Grippe

# Cellule 5
# Tracer séparément chaque mesure SurSaUD de la grippe.
def tracer_sursaud(themes, nom):
    fig, axes = plt.subplots(len(themes), 1, figsize=(13, 3.2 * len(themes)), squeeze=False)
    for ax, theme in zip(axes[:, 0], themes):
        g = national.loc[
            national.reseau.eq("SurSaUD")
            & national.theme.eq(theme)
            & (national.age.eq("Tous âges") | national.theme.eq("bronchio"))
        ]
        for mesure, z in g.groupby("mesure"):
            ax.plot(z.sort_values("date").date, z.sort_values("date").valeur, label=mesure)
        age = g.age.iloc[0] if len(g) else "absent"
        ax.set(
            title=theme + " — " + age,
            xlabel="Semaine",
            ylabel="Taux pour 100 000\n(dénominateurs distincts)",
        )
        ax.legend()
    graphique(nom)


tracer_sursaud(["grippe"], "02_grippe")
display(
    principales.loc[principales.theme.eq("grippe")].nlargest(5, "valeur")[
        ["date", "age", "valeur", "unite"]
    ]
)

## Bronchiolite et VRS

# Cellule 6
# Comparer la bronchiolite clinique et les pourcentages de positivité VRS.
tracer_sursaud(["bronchio"], "03_bronchiolite")
fig, ax = plt.subplots(figsize=(13, 4))
for reseau, g in national.loc[
    national.reseau.isin(["RENAL", "RELAB"]) & national.theme.eq("VRS") & national.unite.eq("%")
].groupby("reseau"):
    g = g.sort_values("date")
    ax.plot(g.date, g.valeur, label=reseau)
ax.set(xlabel="Semaine", ylabel="Positivité (%)", title="VRS : réseaux de laboratoires séparés")
ax.legend()
graphique("04_vrs_virologie")

## COVID-19

# Cellule 7
# Afficher les recours aux soins et la virologie COVID séparément.
tracer_sursaud(["covid"], "05_covid_sursaud")
fig, ax = plt.subplots(figsize=(13, 4))
for reseau, g in national.loc[
    national.reseau.isin(["RENAL", "RELAB"])
    & national.theme.eq("SARS-CoV-2")
    & national.unite.eq("%")
].groupby("reseau"):
    g = g.sort_values("date")
    ax.plot(g.date, g.valeur, label=reseau)
ax.set(xlabel="Semaine", ylabel="Positivité (%)", title="SARS-CoV-2 : positivité par réseau")
ax.legend()
graphique("06_covid_virologie")

## Autres signaux

# Cellule 8
# Comparer les autres taux nationaux de passages aux urgences.
tracer_sursaud(["ira", "bronchite", "pneumopathie", "gastro"], "07_autres_signaux")
deces = national.loc[national.reseau.eq("CepiDc") & national.age.eq("Tous âges")].sort_values(
    "date"
)
fig, ax = plt.subplots(figsize=(13, 3))
ax.plot(deces.date, deces.valeur)
ax.set(
    xlabel="Semaine",
    ylabel="Certificats avec mention grippe (%)",
    title="Décès certifiés électroniquement : signal distinct",
)
graphique("08_deces")
variants = pd.concat(variantes, ignore_index=True) if variantes else pd.DataFrame()
display(variants.head())
if not variants.empty:
    variants["date_mois"] = pd.to_datetime(variants.date_lib, errors="coerce")
    variants["valeur_numerique"] = pd.to_numeric(variants.valeur, errors="coerce")
    display(
        variants.groupby(["indicateur", "unite"]).agg(
            debut=("date_mois", "min"), fin=("date_mois", "max"), lignes=("valeur", "size")
        )
    )
bord = pd.concat(tableaux_bord, ignore_index=True)
print("Tableau de bord IRA audité séparément :", len(bord), "lignes")

## Séries mensuelles

# Cellule 9
# Répartir les semaines sur les jours qu’elles couvrent, sans imputation.
jours = national.loc[national.date_valide].copy()
jours = jours.loc[jours.index.repeat(7)].copy()
jours["jour"] = jours.date + pd.to_timedelta(np.tile(np.arange(7), len(jours) // 7), unit="D")
jours["periode"] = jours.jour.dt.to_period("M").dt.to_timestamp()
jours = jours.loc[jours.periode.isin(MOIS)]
mensuels = (
    jours.groupby(["serie_id", "periode"])
    .agg(
        valeur=("valeur", "mean"),
        jours_valides=("valeur", "count"),
        jours_presentes=("jour", "nunique"),
        reseau=("reseau", "first"),
        theme=("theme", "first"),
        mesure=("mesure", "first"),
        age=("age", "first"),
        geo=("geo", "first"),
        unite_source=("unite", "first"),
    )
    .reset_index()
)
index = pd.MultiIndex.from_product(
    [national.serie_id.unique(), MOIS], names=["serie_id", "periode"]
)
mensuels = mensuels.set_index(["serie_id", "periode"]).reindex(index).reset_index()
descriptions = national.drop_duplicates("serie_id").set_index("serie_id")
for c in ["reseau", "theme", "mesure", "age", "geo"]:
    mensuels[c] = mensuels.serie_id.map(descriptions[c])
mensuels["unite_source"] = mensuels.serie_id.map(descriptions.unite)
mensuels["jours_attendus"] = mensuels.periode.dt.days_in_month
mensuels["complet"] = mensuels.jours_valides.eq(mensuels.jours_attendus) & (
    mensuels.periode + pd.offsets.MonthBegin(1) <= MAINTENANT.tz_localize(None)
)
mensuels.loc[~mensuels.complet, "valeur"] = np.nan
mensuels["unite"] = mensuels.unite_source.where(
    ~mensuels.unite_source.eq("Nombre"), "nombre_hebdomadaire_moyen"
)
mensuels["methode"] = "moyenne_hebdomadaire_ponderee_jours"
liens = jours[
    ["serie_id", "periode", "date", "source_id", "fichier", "ligne_source"]
].drop_duplicates()
principal_mois = mensuels.loc[
    mensuels.reseau.eq("SurSaUD")
    & mensuels.mesure.eq("passages")
    & (mensuels.age.eq("Tous âges") | mensuels.theme.eq("bronchio"))
].copy()
bilan = (
    principal_mois.loc[principal_mois.periode.isin(CIBLE)]
    .groupby(["theme", "age", "unite"])
    .agg(mois_valides=("valeur", "count"), mois_cible=("periode", "size"), debut=("periode", "min"))
)
display(bilan)
print("Lignes mensuelles :", len(mensuels), "; liens de provenance :", len(liens))

## Saisonnalité

# Cellule 10
# Tracer les médianes mensuelles et les quartiles interannuels.
saison = principal_mois.loc[principal_mois.periode.between("2021-01-01", "2025-12-01")].copy()
saison["mois"] = saison.periode.dt.month
profil = (
    saison.groupby(["theme", "mois"])
    .valeur.agg(
        ["median", "min", "max", "count", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)]
    )
    .rename(columns={"<lambda_0>": "q25", "<lambda_1>": "q75"})
)
fig, axes = plt.subplots(4, 2, figsize=(13, 12))
for ax, (theme, g) in zip(axes.flat, profil.groupby(level=0)):
    g = g.droplevel(0)
    ax.plot(g.index, g["median"], marker="o")
    ax.fill_between(g.index, g.q25, g.q75, alpha=0.2)
    ax.set(title=theme, xlabel="Mois", ylabel="Taux pour 100 000 passages codés")
for ax in axes.flat[len(profil.index.get_level_values(0).unique()) :]:
    ax.axis("off")
graphique("09_saisonnalite")
pics = (
    profil.reset_index().sort_values("median").groupby("theme").tail(1)[["theme", "mois", "median"]]
)
display(pics)

## Relations avec Medic’AM

# Cellule 11
# Charger le lot Medic’AM validé sans modifier ses données.
chemin_medicam = RACINE / "data/processed/medicam_20261104T161143750368Z/medicam_atc3.parquet"
medicam = pd.read_parquet(chemin_medicam)
medicam["mois"] = pd.to_datetime(medicam.mois)
consommations = medicam.pivot(index="mois", columns="atc3", values="nombre_boites").reindex(MOIS)
soins = principal_mois.pivot(index="periode", columns="theme", values="valeur").reindex(MOIS)
correlations = []
for retard in [0, 1, 3, 6]:
    for theme in soins:
        for atc3 in consommations:
            x = soins[theme].shift(retard).loc[CIBLE]
            y = consommations[atc3].loc[CIBLE]
            for mode, a, b in [
                ("brut", x, y),
                (
                    "difference_12_mois",
                    soins[theme].diff(12).shift(retard).loc[CIBLE],
                    consommations[atc3].diff(12).loc[CIBLE],
                ),
            ]:
                couples = pd.concat([a.rename("signal"), b.rename("boites")], axis=1).dropna()
                rho = (
                    couples.signal.rank().corr(couples.boites.rank())
                    if len(couples) >= 24
                    else np.nan
                )
                correlations.append(
                    dict(
                        theme=theme,
                        atc3=atc3,
                        retard_mois=retard,
                        mode=mode,
                        n=len(couples),
                        rho_spearman=rho,
                    )
                )
correlations = pd.DataFrame(correlations)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, mode in zip(axes, ["brut", "difference_12_mois"]):
    mat = correlations.loc[correlations.retard_mois.eq(0) & correlations["mode"].eq(mode)].pivot(
        index="theme", columns="atc3", values="rho_spearman"
    )
    im = ax.imshow(mat, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(
        xticks=range(len(mat.columns)),
        xticklabels=mat.columns,
        yticks=range(len(mat)),
        yticklabels=mat.index,
        title=mode + " — mois communs",
    )
    ax.tick_params(axis="x", rotation=90)
fig.subplots_adjust(right=0.9, wspace=0.35)
couleur = fig.add_axes([0.93, 0.16, 0.014, 0.68])
fig.colorbar(im, cax=couleur, label="Corrélation de Spearman")
plt.savefig(SORTIE / "figures/10_relations_atc3.png", dpi=140, bbox_inches="tight")
plt.show()
plt.close("all")
interet = correlations.loc[
    correlations.retard_mois.eq(0) & correlations["mode"].eq("difference_12_mois")
].copy()
interet["association_absolue"] = interet.rho_spearman.abs()
interet = (
    interet.sort_values("association_absolue", ascending=False)
    .drop_duplicates("atc3")
    .sort_values("atc3")
)
interet["interpretation"] = "association exploratoire ; apport au GRU non évalué"
display(interet[["atc3", "theme", "rho_spearman", "n", "interpretation"]])

## Traçabilité et prévision

# Cellule 12
# Préparer l’interface commune et bloquer les jointures historiques non prouvées.
signaux = mensuels.copy()
signaux["indicateur"] = "spf | " + signaux.serie_id
signaux["source"] = "Santé publique France / Odissé"
signaux["territoire"] = np.where(
    signaux.reseau.eq("SurSaUD"), "France_agregat_SurSaUD", "France_agregat_reseau_code_99"
)
signaux["available_at"] = pd.NaT
signaux["snapshot_seen_at"] = MAINTENANT
signaux["available_at_quality"] = "unknown_historical_publication"
signaux["qualite"] = np.where(signaux.complet, "validated_descriptive", "missing_or_partial")


def delai_reel(dernier_mois, cible):
    return pd.Period(cible, freq="M").ordinal - pd.Period(dernier_mois, freq="M").ordinal


exemples_horizons = pd.DataFrame(
    [
        dict(
            origine="2026-09",
            dernier_mois_observe="2026-07",
            horizon_annonce=h,
            mois_cible=str(pd.Period("2026-09", freq="M") + h),
            horizon_from_last_observed=delai_reel(
                "2026-07", str(pd.Period("2026-09", freq="M") + h)
            ),
        )
        for h in HORIZONS_MOIS
    ]
)
exemples_horizons["statut"] = "exemple de calendrier, pas une prévision"
display(exemples_horizons)

# Cellule 13
# Exporter les données et leur provenance sans modifier les bruts.
recap = (
    signaux.loc[signaux.periode.isin(CIBLE)]
    .groupby(["serie_id", "reseau", "theme", "mesure", "age", "unite"])
    .agg(mois_valides=("valeur", "count"), mois_cible=("periode", "size"))
    .reset_index()
)
recap["eda"] = np.where(recap.mois_valides.gt(0), "exploitable descriptif", "aucun mois complet")
recap["gru_consolide"] = "bloqué : disponibilité historique inconnue"
recap["continu_2012_2026"] = recap.mois_valides.eq(len(CIBLE))
meta_export = metadonnees.copy()
meta_export["champs"] = meta_export.champs.map(lambda x: json.dumps(x, ensure_ascii=False))
meta_export["territoire"] = meta_export.territoire.map(
    lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else x
)
tables = {
    "inventaire_sources": inventaire,
    "audit_fichiers": audit,
    "metadonnees": meta_export,
    "observations_sources": obs,
    "observations_hebdomadaires": hebdo,
    "valeurs_contradictoires": conflits,
    "couverture_hebdomadaire": couverture,
    "series_mensuelles": mensuels,
    "signaux_mensuels": signaux,
    "provenance_mensuelle": liens,
    "profil_saisonnier": profil.reset_index(),
    "correlations_atc3": correlations,
    "interet_exploratoire_atc3": interet,
    "exploitabilite_gru": recap,
    "exemples_horizons": exemples_horizons,
}
if not variants.empty:
    tables["variants_mensuels_source"] = variants
for nom, table in tables.items():
    table.to_parquet(SORTIE / (nom + ".parquet"), index=False)
    if nom not in ["observations_sources", "observations_hebdomadaires", "provenance_mensuelle"]:
        table.to_csv(SORTIE / (nom + ".csv"), index=False, encoding="utf-8-sig")
limites = [
    "Historiques locaux incomplets sur 2012–2026 ; aucune imputation.",
    "Taux SurSaUD : dénominateurs d’activité, pas population ; recours aux soins, pas domicile.",
    "Résumé mensuel de mesures hebdomadaires, non ratio mensuel officiel.",
    "Réseaux, âges et territoires séparés ; pas de reconstruction nationale par moyenne de taux territoriaux.",
    "Panels de surveillance et de tests évolutifs ; certificats électroniques non exhaustifs.",
    "RENAL/RELAB : métadonnées signalant une validation CNR-VIR pour recherche/publication.",
    "Associations ATC3 exploratoires, sans causalité ni gain prédictif démontré.",
    "Publication historique inconnue ; versions actuelles insuffisantes pour un backtest strict.",
]
manifest = {
    "cree_le": MAINTENANT.isoformat(),
    "notebook": "06_eda_spf_odisse.ipynb",
    "sources": inventaire.to_dict("records"),
    "medicam": {
        "fichier": str(chemin_medicam.relative_to(RACINE)),
        "sha256": empreinte(chemin_medicam),
    },
    "horizons_mois": HORIZONS_MOIS,
    "fenetres_mois": FENETRES_MOIS,
    "alertes_semaines": ALERTES_SEMAINES,
    "horizon_from_last_observed": "différence en mois cible - dernière consommation disponible",
    "available_at": "publication historique inconnue, aucune date inférée du nom de dossier ou du mtime",
    "limites": limites,
    "entrainement": False,
}
(SORTIE / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
display(
    recap.groupby("reseau").agg(
        series=("serie_id", "size"),
        mois_min=("mois_valides", "min"),
        mois_max=("mois_valides", "max"),
    )
)
## Indicateurs sanitaires retenus

