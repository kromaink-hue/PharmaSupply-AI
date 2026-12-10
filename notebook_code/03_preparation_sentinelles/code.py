

# Indicateurs Sentinelles
## Données et paramètres

# Cellule 1
from pathlib import Path
from datetime import date, datetime, timezone
import hashlib, html, io, json, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RACINE = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()))
BRUT = RACINE / "data/raw/sentinelles"
CONSTATE_LE = datetime.now(timezone.utc).isoformat()
SORTIE = (
    RACINE
    / "data/processed"
    / ("sentinelles_preparation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
)
SORTIE.mkdir(parents=True, exist_ok=False)
(SORTIE / "figures").mkdir()
MOIS = pd.period_range("2012-01", "2026-12", freq="M")
LIBELLES = {
    "3": "Syndromes grippaux",
    "6": "Diarrhée aiguë",
    "25": "Infections respiratoires aiguës",
}
NOMS = {
    "3": "sentinelles_syndromes_grippaux",
    "6": "sentinelles_diarrhee_aigue",
    "25": "sentinelles_ira",
}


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
# Rechercher les fichiers bruts dans les sous-dossiers concernés.
fichiers = sorted((p for p in BRUT.rglob("*") if p.is_file()))
inventaire = pd.DataFrame(
    [
        dict(
            fichier=str(p.relative_to(RACINE)),
            nom=p.name,
            extension=p.suffix.lower(),
            octets=p.stat().st_size,
            sha256=sha256(p),
        )
        for p in fichiers
    ]
)
display(inventaire[["fichier", "extension", "octets"]].head(5))
print(inventaire.groupby("extension").size())
inventaire.to_csv(SORTIE / "inventaire_sources.csv", index=False, encoding="utf-8-sig")

## Indicateurs et unités

# Cellule 3
# Repérer le catalogue décrivant les indicateurs Sentinelles.
catalogues = [p for p in fichiers if p.name == "indicators.json"]
catalogue = json.loads(catalogues[0].read_text(encoding="utf-8-sig"))
definitions = {str(d["id"]): d for d in catalogue if str(d["id"]) in NOMS}
display(
    pd.DataFrame(
        [
            dict(
                code=k,
                indicateur=LIBELLES[k],
                definition=html.unescape(d["case_definition"]),
                variantes=",".join(sorted({x["datasource"] for x in d["datasets"]})),
            )
            for k, d in definitions.items()
        ]
    )
)
aperçus = {}
for path in [p for p in fichiers if p.suffix.lower() == ".csv"]:
    texte = path.read_text(encoding="utf-8-sig")
    d = pd.read_csv(io.StringIO(texte), comment="#", dtype=str)
    aperçus[path] = (texte, d)
display(next(iter(aperçus.values()))[1].head())

## Harmonisation

# Cellule 4
# Définir les colonnes attendues dans les fichiers Sentinelles.
colonnes = [
    "week",
    "indicator",
    "inc",
    "inc_low",
    "inc_up",
    "inc100",
    "inc100_low",
    "inc100_up",
    "geo_insee",
    "geo_name",
]
numeriques = ["inc", "inc_low", "inc_up", "inc100", "inc100_low", "inc100_up"]
observations, manifestes, audits = ([], [], [])
for path, (texte, d) in aperçus.items():
    meta = json.loads(texte.splitlines()[0][2:]) if texte.startswith("# ") else None
    sidecar = path.with_name(path.name + ".source.json")
    preuve = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.exists() else None
    documentee = bool(preuve and meta)
    if documentee:
        code_ind = str(meta["meta"]["indicator"])
        ds_id = re.search("[?&]id=([^&]+)", preuve["url"])[1]
        ds = next((x for x in definitions[code_ind]["datasets"] if x["id"] == ds_id))
        if (ds["datasource"], ds["time_scale"], ds["geo"]) != ("rs", "week", "PAY"):
            raise ValueError(f"Définition de surveillance inattendue : {path.name}")
    if set(d.columns) != set(colonnes):
        raise ValueError(f"Colonnes inattendues dans {path.name}")
    d = d.copy()
    for c in numeriques:
        brut = d[c].str.strip()
        valeurs = pd.to_numeric(brut.mask(brut.isin(["", "-", "NA", "NaN"])), errors="coerce")
        inconnu = valeurs.isna() & brut.notna() & ~brut.isin(["", "-", "NA", "NaN"])
        if inconnu.any():
            raise ValueError(f"Valeur numérique illisible : {path.name}, {c}")
        d[c] = valeurs.mask(valeurs.eq(-1))
        if (d[c].dropna() < 0).any() or not np.isfinite(d[c].dropna()).all():
            raise ValueError(f"Taux ou effectif hors domaine : {path.name}, {c}")
    d["fichier_source"] = str(path.relative_to(RACINE))
    d["source_hash"] = sha256(path)
    d["source_url"] = preuve["url"] if preuve else "CSV local ; URL précise non fournie"
    d["available_at"] = preuve["retrieved_at"] if preuve else CONSTATE_LE
    d["available_at_quality"] = "snapshot_first_seen"
    d["provenance_documentee"] = documentee
    d["variante"] = "rs" if documentee else "non_documentee"
    d["bundle"] = str(meta.get("bundle", "")) if meta else ""
    d["territoire"] = np.where(d.geo_insee.eq("FR"), "FR-metropole", "FR-region-" + d.geo_insee)
    observations.append(d)
    manifestes.append(
        dict(
            fichier=str(path.relative_to(RACINE)),
            sha256=sha256(path),
            available_at=d.available_at.iloc[0],
            origine_disponibilite="preuve_collecte" if preuve else "constat_local",
            url=d.source_url.iloc[0],
            metadata_entete=meta,
        )
    )
    audits.append(
        dict(
            fichier=path.name,
            lignes=len(d),
            debut_semaine=d.week.min(),
            fin_semaine=d.week.max(),
            territoires=d.geo_insee.nunique(),
            inc100_absentes=int(d.inc100.isna().sum()),
            preuve_collecte=bool(preuve),
            variante_documentee=documentee,
        )
    )
observations = pd.concat(observations, ignore_index=True)
display(pd.DataFrame(audits))
display(
    observations.groupby(["indicator", "territoire"]).size().to_frame("lignes_sources").head(20)
)

## Doublons et cohérence

# Cellule 5
# Retrouver le lundi correspondant à une semaine ISO valide.
def debut_iso(semaine):
    return pd.Timestamp(date.fromisocalendar(int(str(semaine)[:4]), int(str(semaine)[4:]), 1))


observations["debut"] = observations.week.map(debut_iso)
observations["fin"] = observations.debut + pd.Timedelta(days=7)
for centre, bas, haut in [("inc100", "inc100_low", "inc100_up"), ("inc", "inc_low", "inc_up")]:
    renseignes = observations[[centre, bas, haut]].notna().all(axis=1)
    valeurs = observations.loc[renseignes, [bas, centre, haut]]
    if ((valeurs[bas] > valeurs[centre]) | (valeurs[centre] > valeurs[haut])).any():
        raise ValueError(f"Bornes d’incertitude incohérentes pour {centre}")
cles = ["indicator", "geo_insee", "week"]
variations = observations.groupby(cles)[numeriques].nunique(dropna=False)
conflits = variations[variations.gt(1).any(axis=1)]
conflits.to_csv(SORTIE / "conflits_sources.csv")
if not conflits.empty:
    raise ValueError("Les données sources demandent une vérification avant ce traitement.")
observations["observation_id"] = [
    hashlib.sha256(
        (r.source_hash + "|" + r.indicator + "|" + r.geo_insee + "|" + r.week).encode()
    ).hexdigest()
    for r in observations.itertuples()
]
observations["disponible_utc"] = pd.to_datetime(observations.available_at, utc=True)
hebdo = (
    observations.sort_values(
        ["provenance_documentee", "disponible_utc", "fichier_source"], ascending=[False, True, True]
    )
    .drop_duplicates(cles)
    .copy()
)
hebdo["qualite"] = np.where(
    hebdo.inc100.isna(),
    "missing",
    np.where(hebdo.provenance_documentee, "verified_snapshot", "needs_review"),
)
print(
    "Lignes sources :",
    len(observations),
    " ; semaines uniques :",
    len(hebdo),
    " ; copies identiques écartées :",
    len(observations) - len(hebdo),
)
display(hebdo.groupby(["indicator", "qualite"]).size().to_frame("observations"))

## Couverture hebdomadaire

# Cellule 6
couvertures = []
for (ind, geo), g in hebdo.groupby(["indicator", "geo_insee"]):
    attendues = pd.date_range(g.debut.min(), g.debut.max(), freq="7D")
    couvertures.append(
        dict(
            indicateur=LIBELLES[ind],
            code=ind,
            territoire=g.territoire.iloc[0],
            debut=g.debut.min(),
            fin_exclusive=g.fin.max(),
            semaines_lignes=len(g),
            semaines_attendues=len(attendues),
            semaines_absentes=len(attendues.difference(g.debut)),
            valeurs_absentes=int(g.inc100.isna().sum()),
            variante=g.variante.iloc[0],
        )
    )
couverture_hebdo = pd.DataFrame(couvertures)
display(couverture_hebdo.head(5))
national = hebdo[hebdo.geo_insee.eq("FR")].copy()
stats = national.groupby("indicator").inc100.describe().rename(index=LIBELLES)
display(stats)
print("Valeurs absentes nationales :")
display(national[national.inc100.isna()][["indicator", "week", "inc100", "fichier_source"]])

## Évolution et période COVID

# Cellule 7
# Créer la figure et ses axes pour présenter les résultats.
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
for ax, ind in zip(axes, ["3", "6", "25"]):
    g = national[national.indicator.eq(ind)].set_index("debut").sort_index().inc100
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="7D"))
    ax.plot(g.index, g.values, linewidth=0.8)
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2023-01-01"), alpha=0.12, color="gray")
    ax.set_title(LIBELLES[ind])
    ax.set_ylabel("Taux hebdo / 100 000")
    ax.grid(alpha=0.2)
montrer("01_evolution_nationale")
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for ax, ind in zip(axes, ["3", "6", "25"]):
    g = national[
        national.indicator.eq(ind) & national.debut.between("2018-01-01", "2023-12-31")
    ].sort_values("debut")
    ax.plot(g.debut, g.inc100, linewidth=0.9)
    ax.set_title(LIBELLES[ind])
    ax.set_ylabel("Taux / 100 000")
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2023-01-01"), alpha=0.12, color="gray")
montrer("02_zoom_2018_2023")

## Saisonnalité

# Cellule 8
# Sélectionner la période réservée à l’exploration descriptive.
exploration = national[national.debut.between("2012-01-01", "2025-12-31")].copy()
exploration["semaine_iso"] = exploration.debut.dt.isocalendar().week.astype(int)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, ind in zip(axes, ["3", "6", "25"]):
    g = exploration[exploration.indicator.eq(ind)].groupby("semaine_iso").inc100
    med, q1, q3 = (g.median(), g.quantile(0.25), g.quantile(0.75))
    ax.plot(med.index, med, label="Médiane")
    ax.fill_between(med.index, q1, q3, alpha=0.2, label="Quartiles")
    ax.set_title(LIBELLES[ind])
    ax.set_xlabel("Semaine ISO")
    ax.set_ylabel("Taux / 100 000")
    ax.legend()
montrer("03_saisonnalite_hebdomadaire")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, ind in zip(axes, ["3", "6", "25"]):
    ax.boxplot(exploration[exploration.indicator.eq(ind)].inc100.dropna(), showfliers=True)
    ax.set_title(LIBELLES[ind])
    ax.set_ylabel("Taux / 100 000")
montrer("04_dispersion_et_extremes")
display(
    exploration.nlargest(10, "inc100")[["indicator", "week", "inc100"]].replace(
        {"indicator": LIBELLES}
    )
)

## Comparaison régionale

# Cellule 9
# Sélectionner les séries régionales et conserver leurs territoires.
regions = hebdo[~hebdo.geo_insee.eq("FR")].copy()
display(
    regions.groupby(["indicator", "geo_insee", "geo_name"]).agg(
        semaines=("week", "size"),
        debut=("debut", "min"),
        fin=("fin", "max"),
        absentes=("inc100", lambda s: s.isna().sum()),
    )
)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, ind in zip(axes, ["3", "6"]):
    g = regions[regions.indicator.eq(ind) & regions.debut.ge("2012-01-01")]
    g.groupby("geo_name").inc100.median().sort_values().plot.barh(ax=ax)
    ax.set_title(LIBELLES[ind] + " — médiane historique")
    ax.set_xlabel("Taux hebdo / 100 000")
montrer("05_regions_exploration")

## Variables mensuelles

# Cellule 10
# Calculer un résumé mensuel uniquement lorsque tous les jours sont couverts.
def moyenne_mensuelle_complete(semaine):
    base = semaine[["debut", "inc100", "observation_id", "available_at", "qualite"]].reset_index(
        drop=True
    )
    jours = base.loc[base.index.repeat(7)].reset_index(drop=True).rename(columns={"inc100": "taux"})
    jours["jour"] = jours.debut + pd.to_timedelta(np.tile(np.arange(7), len(base)), unit="D")
    jours = jours[jours.jour.between("2012-01-01", "2026-12-31")].copy()
    jours["mois"] = jours.jour.dt.strftime("%Y-%m")
    resultats = []
    for mois in MOIS:
        g = jours[jours.mois.eq(str(mois))]
        couverts = int(g.loc[g.taux.notna(), "jour"].nunique())
        termine = (mois + 1).start_time.tz_localize("Europe/Paris").tz_convert(
            "UTC"
        ) <= pd.Timestamp(CONSTATE_LE)
        complet = couverts == mois.days_in_month and termine
        resultats.append(
            dict(
                periode=str(mois),
                valeur=float(g.taux.mean()) if complet else None,
                jours_couverts=couverts,
                jours_attendus=mois.days_in_month,
                mois_termine=bool(termine),
                qualite=(
                    "needs_review" if g.qualite.eq("needs_review").any() else "verified_snapshot"
                )
                if complet
                else "incomplete",
                available_at=pd.to_datetime(g.available_at, utc=True).max().isoformat()
                if not g.empty
                else None,
                observations_sources=sorted(g.observation_id.unique().tolist()),
            )
        )
    return pd.DataFrame(resultats)


mensuels = []
for (ind, geo), g in hebdo.groupby(["indicator", "geo_insee"]):
    m = moyenne_mensuelle_complete(g)
    m["indicator"], m["indicateur"], m["territoire"] = (
        ind,
        NOMS[ind] + "_moyenne_hebdo_ponderee_jours",
        g.territoire.iloc[0],
    )
    m["geo_insee"], m["geo_name"] = (geo, g.geo_name.iloc[0])
    m["unite"] = "moyenne_taux_hebdomadaire_pour_100000_habitants"
    m["source"] = "Reseau Sentinelles ; sources locales tracees par observation_id"
    m["available_at_quality"] = "snapshot_first_seen"
    m["definition"] = html.unescape(definitions[ind]["case_definition"])
    mensuels.append(m)
mensuels = pd.concat(mensuels, ignore_index=True)
display(
    mensuels[mensuels.geo_insee.eq("FR") & mensuels.periode.ge("2026-07")][
        ["indicateur", "periode", "valeur", "jours_couverts", "jours_attendus", "qualite"]
    ]
)

## Couverture mensuelle

# Cellule 11
# Résumer la couverture des séries mensuelles.
bilan_mensuel = (
    mensuels.groupby(["indicator", "indicateur", "territoire", "geo_name"])
    .apply(
        lambda g: pd.Series(
            dict(
                mois_numeriques=int(g.valeur.notna().sum()),
                debut=g.loc[g.valeur.notna(), "periode"].min(),
                fin=g.loc[g.valeur.notna(), "periode"].max(),
                mois_cible_medicam=int(g[g.periode.le("2026-07")].valeur.notna().sum()),
                mois_incomplets=int(g.valeur.isna().sum()),
                qualites=",".join(sorted(g.loc[g.valeur.notna(), "qualite"].unique())),
            )
        ),
        include_groups=False,
    )
    .reset_index()
)
display(bilan_mensuel)
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
for ax, ind in zip(axes, ["3", "6", "25"]):
    g = mensuels[mensuels.geo_insee.eq("FR") & mensuels.indicator.eq(ind)].sort_values("periode")
    ax.plot(pd.to_datetime(g.periode), g.valeur, linewidth=1)
    ax.set_title(LIBELLES[ind] + " — résumé mensuel")
    ax.set_ylabel("Moyenne taux hebdo / 100 000")
montrer("06_series_mensuelles")
carte = (
    mensuels.assign(serie=mensuels.indicateur + " | " + mensuels.territoire)
    .pivot(index="serie", columns="periode", values="valeur")
    .notna()
)
fig, ax = plt.subplots(figsize=(15, 9))
ax.imshow(carte.to_numpy(dtype=int), aspect="auto", cmap="Greens", vmin=0, vmax=1)
ax.set_yticks(range(len(carte)), carte.index, fontsize=6)
pos = list(range(0, len(carte.columns), 12))
ax.set_xticks(pos, carte.columns[pos], rotation=45)
ax.set_title(
    "Présence mensuelle : vert = valeur complète, clair = absence ; qualité à consulter séparément"
)
montrer("07_couverture_mensuelle")

## Séries mensuelles enregistrées

# Cellule 12
# Enregistrer les résultats dans le dossier de sortie.
observations.to_parquet(SORTIE / "observations_sources.parquet", index=False)
hebdo.to_parquet(SORTIE / "sentinelles_hebdomadaire.parquet", index=False)
hebdo.to_csv(SORTIE / "sentinelles_hebdomadaire.csv", index=False, encoding="utf-8-sig")
mensuels.to_parquet(SORTIE / "sentinelles_mensuel.parquet", index=False)
mensuels.to_csv(SORTIE / "sentinelles_mensuel.csv", index=False, encoding="utf-8-sig")
matrice = mensuels[mensuels.geo_insee.eq("FR")].pivot(
    index="periode", columns="indicateur", values="valeur"
)
matrice.to_parquet(SORTIE / "matrice_nationale_descriptive.parquet")
matrice.to_csv(SORTIE / "matrice_nationale_descriptive.csv", encoding="utf-8-sig")
matrice.isna().to_csv(SORTIE / "masque_absences_national.csv")
couverture_hebdo.to_csv(SORTIE / "qualite_hebdomadaire.csv", index=False, encoding="utf-8-sig")
bilan_mensuel.to_csv(SORTIE / "couverture_mensuelle.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(audits).to_csv(SORTIE / "audit_par_fichier.csv", index=False, encoding="utf-8-sig")
stats.to_csv(SORTIE / "statistiques_nationales.csv", encoding="utf-8-sig")
(SORTIE / "source_manifest.json").write_text(
    json.dumps(manifestes, ensure_ascii=False, indent=2), encoding="utf-8"
)
(SORTIE / "definitions.json").write_text(
    json.dumps(definitions, ensure_ascii=False, indent=2), encoding="utf-8"
)
qualite = dict(
    status="complete",
    source="Sentinelles uniquement",
    created_at=CONSTATE_LE,
    csv_sources=len(aperçus),
    observations_sources=len(observations),
    semaines_uniques=len(hebdo),
    series_mensuelles=len(bilan_mensuel),
    lignes_mensuelles=len(mensuels),
    methode="moyenne des taux hebdomadaires ponderee par jours ; mois complet et termine requis",
    missing_policy="null ; aucune imputation",
    available_at_policy="snapshot_first_seen ; jamais publication historique presumee",
    variantes_regionales="non documentees : needs_review",
    training_executed=False,
    autres_sources_traitees=False,
)
(SORTIE / "quality.json").write_text(
    json.dumps(qualite, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("Les résultats sont enregistrés.")
## Séries mensuelles retenues

