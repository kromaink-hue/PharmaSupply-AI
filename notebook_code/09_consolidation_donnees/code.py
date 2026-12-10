

# Sources mensuelles consolidées
## Références des sources

# Cellule 1
# Charger les références et préparer la période commune.
from pathlib import Path
import json, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
REGISTRE = json.loads(
    (RACINE / "data/metadata/consolidation_sources_autorisees.json").read_text(encoding="utf-8")
)
REFERENCES = {r["code"]: r for r in REGISTRE["sources"]}
MOIS = pd.date_range("2012-01-01", "2026-07-01", freq="MS").as_unit("ns")
HORIZONS, FENETRES = [1, 3, 6], [12, 24]
MAINTENANT = pd.Timestamp.now(tz="UTC")
SORTIE = RACINE / "data/processed" / ("consolidation_09_" + MAINTENANT.strftime("%Y%m%dT%H%M%S%fZ"))
(SORTIE / "figures").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.2})


def charger(code):
    return pd.read_parquet(RACINE / REFERENCES[code]["fichier"])


def annexe(cle):
    return pd.read_parquet(RACINE / REGISTRE["complementaires"][cle]["fichier"])


def identifiant(texte):
    texte = unicodedata.normalize("NFKD", str(texte)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", texte).strip("_")


def graphique(nom):
    plt.tight_layout()
    plt.savefig(SORTIE / "figures" / (nom + ".png"), dpi=140, bbox_inches="tight")
    plt.show()
    plt.close("all")


sources_retenues = pd.DataFrame(REGISTRE["sources"])
display(sources_retenues[["source", "lot"]])

## Définitions et unités

# Cellule 2
# Harmoniser les mois sans changer les valeurs des exports.
medicam = charger("medicam").rename(columns={"mois": "periode"})
medicam["periode"] = pd.to_datetime(medicam.periode).astype("datetime64[ns]")
medicam = medicam.loc[medicam.periode.isin(MOIS)].copy()
parties = []


def ajouter(table, code):
    t = table.copy()
    t["ligne_export"] = np.arange(len(t))
    t["periode"] = pd.to_datetime(t.periode).astype("datetime64[ns]")
    t = t.loc[t.periode.isin(MOIS)].copy()
    t["famille"] = REFERENCES[code]["source"]
    t["fichier_export"] = REFERENCES[code]["fichier"]
    t["sha256_export"] = REFERENCES[code]["sha256"]
    if "nature" not in t:
        t["nature"] = "historique_observe"
    parties.append(t)


sentinelles = charger("sentinelles")
noms = {"3": "grippe", "6": "diarrhee_aigue", "25": "ira"}
sentinelles["variable"] = (
    "sentinelles__" + sentinelles.indicator.map(noms) + "__" + sentinelles.geo_insee.str.lower()
)
ajouter(sentinelles, "sentinelles")
meteo = charger("meteo")
meteo["variable"] = meteo.indicateur
meteo["definition"] = meteo.indicateur.map(
    {
        "meteo_tm_groupes_panel_variable": "TM : moyenne des jours validés par station complète, puis des stations par groupe et des groupes disponibles ; poids égaux entre groupes.",
        "meteo_tm_groupes_couverture_integrale": "Même agrégation TM, uniquement lorsque les 95 groupes sont présents.",
        "meteo_tm_panel_fixe_2012_2019": "TM du panel choisi sur 2012–2019 ; présence simultanée de toutes les stations requise depuis 2020.",
        "meteo_tm_ecart_reference_2012_2019": "Écart au profil mensuel TM 2012–2019, fourni seulement depuis 2020 ; référence déjà calculée dans le notebook 05.",
    }
)
ajouter(meteo, "meteo")
spf = charger("spf")
spf["variable"] = "spf__" + spf.serie_id.map(identifiant)
spf["definition"] = (
    "Moyenne hebdomadaire pondérée par les jours ; "
    + spf.reseau
    + " ; "
    + spf.theme
    + " ; "
    + spf.mesure
    + " ; "
    + spf.age
    + " ; unité : "
    + spf.unite
)
ajouter(spf, "spf")
geodair = charger("geodair")
geodair["variable"] = "geodair__" + geodair.polluant.map(identifiant) + "__" + geodair.agregation
geodair["definition"] = (
    "Concentration de fond, stations fixes métropolitaines ; "
    + geodair.agregation
    + "; station-mois ≥90 % de jours valides ; valeurs suspectes de Guipry écartées comme dans le notebook 07."
)
ajouter(geodair, "geodair")
rnsa = charger("rnsa")
rnsa["variable"] = "rnsa__" + rnsa.taxon.str.lower() + "__" + rnsa.methode
ajouter(rnsa, "rnsa")

## Variables calendaires

# Cellule 3
# Conserver les variables calendaires et leurs dates de constat.
calendrier = charger("vacances")
definitions_cal = {
    "jours_mois": "Nombre de jours calendaires du mois.",
    "jours_weekend": "Nombre de samedis et dimanches du mois.",
    "jours_feries": "Jours fériés du régime commun de métropole ; régimes locaux distincts non représentés.",
    "jours_feries_hors_weekend": "Jours fériés du régime commun tombant du lundi au vendredi.",
    "jours_lundi_vendredi_hors_feries": "Jours du lundi au vendredi moins les jours fériés de semaine.",
    "vacances_jours_moyenne_abc": "Moyenne simple du nombre de jours de vacances des trois zones, sans pondération de population.",
    "vacances_fraction_moyenne_abc": "Moyenne simple des fractions mensuelles de vacances des trois zones.",
    "ponts_source_jours_moyenne_abc": "Jours de pont selon la source, moyenne simple des zones.",
    "vacances_ou_pont_jours_moyenne_abc": "Union des jours de vacances et de pont ; moyenne des zones.",
    "feries_et_vacances_moyenne_abc": "Jours à la fois fériés et en vacances ; moyenne des zones.",
    "mois_sin": "Sinus de 2π × numéro du mois / 12, comme dans le notebook 04.",
    "mois_cos": "Cosinus de 2π × numéro du mois / 12, comme dans le notebook 04.",
}
for zone in "abc":
    definitions_cal["vacances_jours_" + zone] = (
        f"Jours de vacances de la zone {zone.upper()}, selon le zonage historique."
    )
    definitions_cal["vacances_fraction_" + zone] = (
        f"Fraction du mois en vacances pour la zone {zone.upper()}."
    )
deterministes = {"jours_mois", "jours_weekend", "mois_sin", "mois_cos"}
for colonne, definition in definitions_cal.items():
    vacances = colonne.startswith(("vacances", "ponts", "feries_et_vacances"))
    code_source = "vacances" if vacances else "feries"
    t = (
        calendrier[["mois", "zonage_historique", "vacances_available_at", "feries_available_at"]]
        .rename(columns={"mois": "periode"})
        .copy()
    )
    t["variable"], t["indicateur"], t["valeur"] = "cal__" + colonne, colonne, calendrier[colonne]
    t["definition"] = definition
    t["unite"] = (
        "fraction"
        if "fraction" in colonne
        else "sans_unite"
        if colonne in {"mois_sin", "mois_cos"}
        else "jours_moyens_zones"
        if "moyenne_abc" in colonne
        else "jours"
    )
    zone = colonne[-1].upper() if colonne.endswith(("_a", "_b", "_c")) else "ABC_equiponderees"
    t["territoire"] = (
        ("Zone_" + zone + "__" + t.zonage_historique) if vacances else "metropole_regime_commun"
    )
    t["source"] = "Calendrier quotidien du notebook 04 ; " + REFERENCES[code_source]["source"]
    t["qualite"] = "exact_calendar_date" if colonne in deterministes else "verified_snapshot"
    t["available_at"] = (
        pd.NaT
        if colonne in deterministes
        else calendrier["vacances_available_at" if vacances else "feries_available_at"]
    )
    t["available_at_quality"] = (
        "deterministic_date_rule" if colonne in deterministes else "snapshot_first_seen"
    )
    t["nature"] = "calcul_date" if colonne in deterministes else "calendrier_planifie"
    ajouter(t, code_source)
signaux = pd.concat(parties, ignore_index=True)
signaux["valeur_originale"] = signaux.valeur
signaux["valeur_imputee"] = False
signaux["correction_appliquee"] = False
for colonne in ["available_at", "snapshot_seen_at"]:
    signaux[colonne] = pd.to_datetime(signaux.get(colonne), utc=True, format="mixed")
# Une date de collecte ne devient jamais une publication historique.
instantane = signaux.available_at_quality.eq("snapshot_first_seen")
signaux.loc[instantane, "snapshot_seen_at"] = signaux.loc[instantane, "available_at"]
signaux["publication_historique_documentee"] = False
signaux["regle_disponibilite_resolue"] = signaux.nature.eq("calcul_date")

## Table mensuelle commune

# Cellule 4
# Une ligne par mois et ATC3, sans additionner les indicateurs externes.
variables_mensuelles = signaux.pivot(index="periode", columns="variable", values="valeur").reindex(
    MOIS
)
variables_mensuelles.index.name = "periode"
base = medicam.merge(
    variables_mensuelles.reset_index(), on="periode", how="left", validate="many_to_one"
)
base = base.sort_values(["periode", "atc3"]).reset_index(drop=True)
exemples = [
    "periode",
    "atc3",
    "nombre_boites",
    "cal__vacances_fraction_a",
    "meteo_tm_groupes_panel_variable",
    "geodair__pm2_5__moyenne_organismes",
    "rnsa__graminee__moyenne_90",
]
display(base[exemples].head())
print(
    f"{len(base):,} lignes, {base.periode.nunique()} mois, {base.atc3.nunique()} classes et {variables_mensuelles.shape[1]} indicateurs externes."
)

## Couvertures et lacunes

# Cellule 5
# Distinguer les absences structurelles des lacunes internes.
def lacunes(serie):
    connu = serie.notna().to_numpy()

    def bloc_maximum(masque):
        z = pd.Series(masque)
        return int(z.groupby(z.ne(z.shift()).cumsum()).sum().max())

    if not connu.any():
        return dict(
            mois_valides=0,
            premier_mois=None,
            dernier_mois=None,
            plus_long_bloc_observe=0,
            manque_debut=0,
            manque_fin=0,
            manque_interne=0,
            entierement_absent=175,
            plus_long_trou_interne=0,
        )
    debut, fin = np.flatnonzero(connu)[[0, -1]]
    trou = ~connu[debut : fin + 1]
    return dict(
        mois_valides=int(connu.sum()),
        premier_mois=serie.index[debut].strftime("%Y-%m"),
        dernier_mois=serie.index[fin].strftime("%Y-%m"),
        plus_long_bloc_observe=bloc_maximum(connu),
        manque_debut=int(debut),
        manque_fin=int(174 - fin),
        manque_interne=int(trou.sum()),
        entierement_absent=0,
        plus_long_trou_interne=bloc_maximum(trou),
    )


couverture = (
    pd.DataFrame({v: lacunes(variables_mensuelles[v]) for v in variables_mensuelles})
    .T.rename_axis("variable")
    .reset_index()
)
metadonnees = (
    signaux.groupby("variable")
    .agg(
        famille=("famille", "first"),
        indicateur=("indicateur", "first"),
        unite=("unite", "first"),
        definition=("definition", "first"),
        nature=("nature", "first"),
        territoires=("territoire", lambda s: " | ".join(sorted(s.dropna().unique()))),
        fichier_export=("fichier_export", "first"),
        sha256_export=("sha256_export", "first"),
    )
    .reset_index()
)
dictionnaire = metadonnees.merge(couverture, on="variable", validate="one_to_one")
dictionnaire["role"] = "indicateur_externe"
regional = dictionnaire.variable.str.startswith(
    "sentinelles__"
) & ~dictionnaire.variable.str.endswith("__fr")
dictionnaire["candidat_socle_historique"] = dictionnaire.mois_valides.gt(0) & ~regional
dictionnaire["candidat_gru_base"] = dictionnaire.candidat_socle_historique
dictionnaire["candidat_gru_consolide"] = dictionnaire.candidat_socle_historique

dictionnaire["reserve"] = np.select(
    [regional, dictionnaire.mois_valides.eq(0)],
    [
        "Série régionale descriptive ; correspondance avec la cible nationale à documenter",
        "Aucune observation sur la période",
    ],
    default="Candidate ; disponibilité, redondances et utilité à évaluer",
)
dictionnaire.loc[
    dictionnaire.plus_long_bloc_observe.lt(12) & dictionnaire.mois_valides.gt(0), "reserve"
] += "; aucun bloc de 12 mois complets"
couverture = dictionnaire[
    [
        "variable",
        "famille",
        "mois_valides",
        "manque_debut",
        "manque_fin",
        "manque_interne",
        "entierement_absent",
        "plus_long_trou_interne",
        "premier_mois",
        "dernier_mois",
        "plus_long_bloc_observe",
    ]
].copy()
bilan_sources = dictionnaire.groupby("famille").agg(
    variables=("variable", "size"),
    mois_min=("mois_valides", "min"),
    mois_max=("mois_valides", "max"),
    series_completes=("mois_valides", lambda s: s.eq(175).sum()),
    candidates_socle_historique=("candidat_socle_historique", "sum"),
)
bilan_sources.loc["Medic’AM"] = [1, 175, 175, 1, 1]
display(bilan_sources)
ordre = dictionnaire.sort_values(["famille", "variable"]).variable
fig, ax = plt.subplots(figsize=(13, 7))
ax.imshow(
    variables_mensuelles[ordre].notna().T,
    aspect="auto",
    interpolation="nearest",
    cmap="Blues",
    vmin=0,
    vmax=1,
)
positions = (
    dictionnaire.set_index("variable")
    .loc[ordre]
    .reset_index()
    .groupby("famille", sort=False)
    .apply(lambda g: np.mean(g.index.to_numpy()), include_groups=False)
)
ax.set(
    yticks=positions.values,
    yticklabels=positions.index,
    xticks=np.arange(0, 175, 24),
    xticklabels=[MOIS[i].strftime("%Y-%m") for i in range(0, 175, 24)],
    xlabel="Mois",
    ylabel="Sources ; une ligne par variable",
    title="Présence d’une valeur mensuelle — blanc : manquant",
)
graphique("01_couverture")

## Anomalies et masques

# Cellule 6
# Décrire les distributions sans correction automatique.
statistiques = variables_mensuelles.agg(["count", "min", "max", "std", "skew"]).T.rename(
    columns={
        "count": "observations",
        "min": "minimum",
        "max": "maximum",
        "std": "dispersion",
        "skew": "asymetrie",
    }
)
q1, q3 = variables_mensuelles.quantile(0.25), variables_mensuelles.quantile(0.75)
iqr = q3 - q1
extremes = (
    variables_mensuelles.lt(q1 - 1.5 * iqr) | variables_mensuelles.gt(q3 + 1.5 * iqr)
) & iqr.gt(0)
statistiques["points_eloignes_iqr"] = extremes.sum()
statistiques = statistiques.rename_axis("variable").reset_index()
dictionnaire = dictionnaire.merge(statistiques, on="variable", validate="one_to_one")
signes_admis = dictionnaire.variable.str.startswith("meteo_") | dictionnaire.variable.isin(
    ["cal__mois_sin", "cal__mois_cos"]
)
variables_non_negatives = dictionnaire.loc[~signes_admis, "variable"]
negatifs_impossibles = variables_mensuelles[variables_non_negatives].lt(0).sum()
display(
    pd.Series(
        {
            "valeurs_externes_négatives_hors_domaine": int(negatifs_impossibles.sum()),
            "cibles_MedicAM_absentes": int(base.nombre_boites.isna().sum()),
            "cibles_MedicAM_négatives": int(base.nombre_boites.lt(0).sum()),
            "points_éloignés_du_repère_IQR_conservés": int(extremes.to_numpy().sum()),
        },
        name="effectif",
    ).to_frame()
)
points_eloignes = (
    variables_mensuelles.where(extremes).stack().dropna().rename("valeur_originale").reset_index()
)
points_eloignes["decision"] = (
    "Conservée ; valeur inhabituelle à interpréter, pas une erreur démontrée"
)
quarantaine_geodair = annexe("geodair_quarantaine")
quarantaine_geodair["decision_consolidation"] = (
    "Exclusion héritée du notebook 07 ; aucune correction numérique"
)
# Garder les erreurs de domaine déjà écartées par SPF, sans les réintroduire.
hebdo_spf = annexe("spf_hebdomadaire")
anomalies_spf = hebdo_spf.loc[hebdo_spf.valeur_invalide].copy()
del hebdo_spf

statistiques_cible = (
    medicam.groupby("atc3").nombre_boites.agg(["count", "min", "max", "std", "skew"]).reset_index()
)

## Échelles des variables

# Cellule 7
# Comparer des distributions représentatives, dans leurs unités propres.
variable_grippe = spf.loc[
    spf.theme.eq("grippe") & spf.mesure.eq("passages") & spf.age.str.contains("Tous", case=False),
    "variable",
].iloc[0]
exemples = [
    ("R06A", medicam.loc[medicam.atc3.eq("R06A"), "nombre_boites"], "Boîtes / mois"),
    ("Vacances — zone A", variables_mensuelles["cal__vacances_fraction_a"], "Fraction du mois"),
    ("Jours fériés", variables_mensuelles["cal__jours_feries"], "Jours / mois"),
    (
        "Sentinelles — grippe",
        variables_mensuelles["sentinelles__grippe__fr"],
        "Moyenne taux hebdo / 100 000 habitants",
    ),
    ("Météo — TM", variables_mensuelles["meteo_tm_groupes_panel_variable"], "°C"),
    (
        "SPF — urgences grippe",
        variables_mensuelles[variable_grippe],
        "Moyenne taux hebdo / 100 000 passages codés",
    ),
    ("Geod’air — PM2.5", variables_mensuelles["geodair__pm2_5__moyenne_organismes"], "µg/m³"),
    (
        "RNSA — graminées, couverture ≥90 %",
        variables_mensuelles["rnsa__graminee__moyenne_90"],
        "Comptage quotidien moyen",
    ),
]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (titre, valeurs, unite) in zip(axes.flat, exemples):
    ax.hist(valeurs.dropna(), bins=18, color="steelblue", edgecolor="white")
    ax.set(title=f"{titre} (n={valeurs.notna().sum()})", xlabel=unite, ylabel="Mois")
graphique("02_distributions")

## Transformations et valeurs manquantes

# Cellule 8
# Décrire les choix à comparer après la séparation chronologique.
dictionnaire["imputation_proposee"] = np.where(
    dictionnaire.mois_valides.eq(175),
    "Aucune imputation nécessaire",
    "Conserver les absences structurelles ; étudier seulement les lacunes internes courtes après découpage",
)
qualite_restrictive = dictionnaire.variable.str.contains(
    "moyenne_90|couverture_integrale|panel_fixe", regex=True
)
dictionnaire.loc[qualite_restrictive, "imputation_proposee"] = (
    "Conserver les absences dues au seuil de qualité ; ne pas contourner la règle de couverture"
)
dictionnaire.loc[dictionnaire.nature.eq("calcul_date"), "imputation_proposee"] = (
    "Recalcul exact à partir de la date ; pas de statistique apprise"
)
bornes_naturelles = dictionnaire.variable.str.contains("fraction") | dictionnaire.variable.isin(
    ["cal__mois_sin", "cal__mois_cos"]
)
log_pertinent = (
    dictionnaire.minimum.ge(0)
    & dictionnaire.asymetrie.gt(1)
    & ~dictionnaire.variable.str.startswith("cal__")
)
dictionnaire["transformation_proposee"] = np.select(
    [bornes_naturelles, log_pertinent, dictionnaire.points_eloignes_iqr.gt(10)],
    [
        "Aucune ; échelle naturellement bornée",
        "log1p puis RobustScaler à comparer à StandardScaler",
        "RobustScaler à comparer à StandardScaler",
    ],
    default="StandardScaler à évaluer",
)
dictionnaire.loc[dictionnaire.mois_valides.eq(0), "transformation_proposee"] = (
    "Aucune : série indisponible"
)
dictionnaire["ajustement"] = (
    "Entraînement uniquement, puis application sans réajustement ; recommencer dans chaque fenêtre de backtest"
)
cible = pd.DataFrame(
    [
        dict(
            variable="nombre_boites",
            famille="Medic’AM",
            indicateur="Nombre mensuel de boîtes remboursées, par ATC3",
            unite="boites",
            definition="Cible pour les 16 classes ; historique décalé seulement en entrée, jamais consommation future.",
            nature="historique_observe",
            territoires="Tous régimes couverts par les classeurs Medic’AM ; correspondance avec les réseaux externes à documenter",
            fichier_export=REFERENCES["medicam"]["fichier"],
            sha256_export=REFERENCES["medicam"]["sha256"],
            role="cible_et_historique_de_consommation",
            mois_valides=175,
            premier_mois="2012-01",
            dernier_mois="2026-07",
            plus_long_bloc_observe=175,
            candidat_socle_historique=True,
            candidat_gru_base=True,
            candidat_gru_consolide=True,
            reserve="Date historique de publication inconnue",
            imputation_proposee="Jamais imputer la cible",
            transformation_proposee="log1p et StandardScaler à comparer ; ajustement sur entraînement seulement, en tenant compte des différences entre ATC3",
            ajustement="Entraînement uniquement ; aucune transformation ajustée ici",
        )
    ]
)
dictionnaire = pd.concat([cible, dictionnaire], ignore_index=True)
strategies = pd.DataFrame(
    [
        [
            "Conserver les valeurs manquantes",
            "Absences longues, débuts/fins de séries et exclusions de qualité",
            "Prévoir un masque et choisir une période réellement couverte",
        ],
        [
            "Dernière observation connue",
            "Éventuelle lacune interne courte",
            "Passé publié uniquement ; durée maximale limitée ; aucun remplissage prolongé",
        ],
        [
            "Médiane historique",
            "Référence simple à comparer après découpage",
            "Entraînement seulement ; risque d’effacer les saisons",
        ],
        [
            "Référence saisonnière",
            "Signal à cycle annuel et historique suffisant",
            "Mois homologues passés et publiés ; entraînement seulement, jamais validation/test",
        ],
    ],
    columns=["strategie", "usage_envisage", "precaution"],
)
display(strategies)
display(
    dictionnaire.groupby(["famille", "transformation_proposee"])
    .size()
    .rename("variables")
    .to_frame()
)

# Cellule 9
# Conserver les masques séparément des valeurs.
masque_manquant = variables_mensuelles.isna()
qualite_mensuelle = signaux[
    [
        "variable",
        "periode",
        "famille",
        "territoire",
        "qualite",
        "available_at",
        "available_at_quality",
        "snapshot_seen_at",
        "nature",
        "publication_historique_documentee",
        "regle_disponibilite_resolue",
        "valeur_imputee",
        "correction_appliquee",
    ]
].copy()
regles_disponibilite = dictionnaire[
    [
        "variable",
        "famille",
        "nature",
        "candidat_socle_historique",
        "candidat_gru_base",
        "candidat_gru_consolide",
    ]
].copy()
regles_disponibilite["regle"] = np.select(
    [
        regles_disponibilite.nature.eq("calcul_date"),
        regles_disponibilite.nature.eq("calendrier_planifie"),
    ],
    [
        "Calculable pour le mois futur à partir des dates",
        "Connu à l’avance en principe ; version du calendrier et publication historique à documenter",
    ],
    default="Valeur passée seulement, après publication ; retard ou disponibilité historique à documenter",
)
candidates = dictionnaire.groupby("famille").agg(
    base=("candidat_gru_base", "sum"), consolide=("candidat_gru_consolide", "sum")
)
display(candidates)
parametres = {
    "frequence": "mensuelle",
    "horizons_mois": HORIZONS,
    "fenetres_mois": FENETRES,
    "alertes_semaines": [2, 4],
    "horizon_from_last_observed": "Mois cible moins dernier mois Medic’AM réellement disponible à l’origine",
    "separation_chronologique": "À réaliser avant tout ajustement d’imputer, de scaler ou de modèle",
    "imputation_executee": False,
    "scaler_ajuste": False,
    "entrainement": False,
    "backtesting": False,
}

# Un mois commun ne garantit pas encore une fenêtre complète de 12 ou 24 mois.
commun_exemple = [
    "sentinelles__grippe__fr",
    "meteo_tm_groupes_panel_variable",
    "geodair__no2__moyenne_organismes",
    "geodair__pm2_5__moyenne_organismes",
    "rnsa__graminee__moyenne_90",
]
ensembles = {
    "Calendrier — repère de couverture": [
        v for v in variables_mensuelles.columns if v.startswith("cal__")
    ],
    "Exemple : grippe Sentinelles, TM, NO2, PM2.5, graminées": commun_exemple,
    "Même exemple avec urgences grippe SPF": commun_exemple + [variable_grippe],
    "Socle historique commun — toutes les candidates": dictionnaire.loc[
        dictionnaire.role.eq("indicateur_externe") & dictionnaire.candidat_socle_historique,
        "variable",
    ].tolist(),
}
couverture_commune = []
for nom, colonnes in ensembles.items():
    presents = variables_mensuelles[colonnes].notna().all(axis=1)
    blocs = presents.groupby(presents.ne(presents.shift()).cumsum()).sum()
    couverture_commune.append(
        dict(
            ensemble=nom,
            variables=len(colonnes),
            mois_communs=int(presents.sum()),
            plus_long_bloc_commun=int(blocs.max()),
        )
    )
couverture_commune = pd.DataFrame(couverture_commune)
display(couverture_commune)

# Garder un catalogue unique des entrées historiques candidates.
variables_socle_historique = dictionnaire.loc[dictionnaire.candidat_socle_historique].copy()
colonnes_socle_historique = variables_socle_historique.loc[
    variables_socle_historique.role.eq("indicateur_externe"), "variable"
].tolist()
architecture = {
    "version": 2,
    "date_decision": "2026-11-07",
    "socle_historique": "identique pour GRU de base et GRU consolidé",
    "gru_base": "historique Medic’AM et tous les indicateurs historiques validés, sous les mêmes règles de disponibilité",
    "gru_consolide": "même socle historique, complété par les signaux récents quantifiés et vérifiés du module 2",
    "ponderation": "importance apprise et évaluée par le modèle ; aucun coefficient imposé par Gemma",
    "gemma_rag": "extraction documentaire et veille ; aucune création de valeur manquante ni attribution de poids prédictif",
    "comparaison_future": "mêmes variables historiques, périodes, origines et règles de préparation pour les deux GRU",
    "mecanisme_ponderation_implemente": False,
}
parametres["architecture"] = architecture

## Canal documentaire distinct

# Cellule 10
# Définir la structure des futurs signaux numériques, sans créer d'observation.
champs_signaux = {
    "indicateur": ("string", "Nom stable de l’indicateur quantifié."),
    "periode": (
        "string",
        "Période de la mesure : AAAA-MM ou AAAA-Wss dans le contrat numérique existant.",
    ),
    "valeur": (
        "float64",
        "Mesure numérique finie issue d’une source vérifiable ; aucune valeur inventée par Gemma.",
    ),
    "source": ("string", "Producteur de la donnée ou source documentaire exacte."),
    "available_at": (
        "datetime64[ns, UTC]",
        "Premier instant démontré où le signal vérifié est utilisable ; ne pas antidater sa vérification.",
    ),
    "qualite": (
        "string",
        "verified_snapshot, missing, incomplete ou needs_review ; seuls les signaux vérifiés seront admissibles.",
    ),
    "unite": (
        "string",
        "Unité explicite de la mesure ; pas de mélange de taux, nombres ou concentrations.",
    ),
    "territoire": (
        "string",
        "Territoire exact de la mesure ; aucune assimilation implicite au national.",
    ),
    "periode_debut": ("string", "Début inclus de la période, au format AAAA-MM-JJ."),
    "periode_fin": ("string", "Fin exclusive de la période, au format AAAA-MM-JJ."),
    "retrieved_at": (
        "datetime64[ns, UTC]",
        "Date de collecte de cette version ; ne prouve pas une publication historique.",
    ),
    "source_hash": ("string", "SHA-256 de la source quantitative ou documentaire conservée."),
    "source_version": ("string", "Version ou instantané de la source ; conserver les révisions."),
    "definition": ("string", "Définition de l’indicateur et méthode de quantification documentée."),
    "available_at_quality": (
        "string",
        "documented, snapshot_first_seen ou unknown ; distinguer publication et premier constat.",
    ),
}
# Relier chaque signal à ses preuves et, si nécessaire, à une variable du socle.
champs_provenance = {
    k: champs_signaux[k]
    for k in [
        "indicateur",
        "periode",
        "territoire",
        "source_hash",
        "source_version",
        "available_at",
    ]
}
champs_provenance.update(
    {
        "theme": ("string", "Grippe, COVID-19, VRS ou autre thème sanitaire documenté."),
        "type_signal": (
            "string",
            "Mesure récente ou événement quantifié ; définition explicite requise.",
        ),
        "frequence_origine": (
            "string",
            "Fréquence réellement publiée ; aucune conversion implicite vers le mois.",
        ),
        "variable_historique_liee": (
            "string",
            "Variable du socle concernée, si elle existe ; vide pour un indicateur nouveau.",
        ),
        "relation_au_socle": (
            "string",
            "Actualisation, révision ou événement complémentaire ; éviter le double comptage.",
        ),
        "source_url": ("string", "Lien exact de la source, lorsqu’il existe."),
        "reference_document": (
            "string",
            "Fichier, page, tableau ou passage permettant de retrouver la valeur.",
        ),
        "publication_at": (
            "datetime64[ns, UTC]",
            "Date de publication si elle est documentée ; conserver le manque sinon.",
        ),
        "verified_at": (
            "datetime64[ns, UTC]",
            "Instant où la valeur et ses preuves ont été vérifiées.",
        ),
        "verification_statut": (
            "string",
            "verified, pending ou rejected ; aucune admission sans vérification.",
        ),
        "verification_methode": (
            "string",
            "Comment la valeur, l’unité, le territoire et la période ont été confirmés.",
        ),
        "verification_reference": (
            "string",
            "Preuve ou référence de la vérification de la valeur.",
        ),
        "verification_par": (
            "string",
            "Personne ou procédure traçable ayant effectué la vérification.",
        ),
        "extraction_methode": (
            "string",
            "Lecture structurée ou extraction documentaire ; une extraction Gemma/RAG reste à vérifier.",
        ),
        "definition_version": ("string", "Version de la définition utilisée pour cette mesure."),
    }
)
signaux_module2 = pd.DataFrame(
    {c: pd.Series(dtype=type_champ) for c, (type_champ, _) in champs_signaux.items()}
)
provenance_module2 = pd.DataFrame(
    {c: pd.Series(dtype=type_champ) for c, (type_champ, _) in champs_provenance.items()}
)
dictionnaire_module2 = pd.DataFrame(
    [
        dict(table=nom, champ=champ, type=type_champ, description=description)
        for nom, champs in [
            ("signaux_module2", champs_signaux),
            ("provenance_signaux_module2", champs_provenance),
        ]
        for champ, (type_champ, description) in champs.items()
    ]
)
contrat_module2 = {
    "version": 1,
    "role": "Canal récent complémentaire du GRU consolidé ; jamais un remplacement des historiques sanitaires communs",
    "schema_numerique_compatible": "pharmasupply.schemas.signals.SignalNumerique",
    "champs_signaux": {c: {"type": t, "description": d} for c, (t, d) in champs_signaux.items()},
    "champs_provenance": {
        c: {"type": t, "description": d} for c, (t, d) in champs_provenance.items()
    },
    "cle_lien_preuves": [
        "indicateur",
        "periode",
        "territoire",
        "source_hash",
        "source_version",
        "available_at",
    ],
    "admission_future": [
        "Valeur quantifiée, définition, unité et territoire compatibles avec le schéma du modèle",
        "qualite = verified_snapshot et verification_statut = verified, avec preuves traçables",
        "available_at et verified_at connus, au plus tard à l’origine de prévision ; available_at n’antidate pas verified_at",
        "Période de mesure terminée à l’origine ; versions et révisions admissibles connues à cette date seulement",
        "Les absences restent manquantes ; une alerte qualitative seule ne devient pas un nombre",
    ],
    "horodatages": "Instants explicites avec fuseau ; UTC pour disponibilité et vérification ; bornes de période interprétées en Europe/Paris",
    "frequences": "Conserver la fréquence originale ; le contrat actuel prévoit semaine/mois. Tout autre format nécessite un contrat explicite avant admission, sans conversion silencieuse.",
    "double_comptage": "Documenter le lien avec le socle, la période et la version ; ne pas recopier un historique ni additionner deux versions d’une même mesure",
    "schema_modele": "Les indicateurs et leur adaptation au GRU mensuel seront figés avec les futurs entraînements",
    "ponderation": "Apprise et évaluée par le modèle ; aucun poids ou coefficient de Gemma",
    "etat": "Structure vide à alimenter par des données réelles ; aucun signal récent simulé",
    "nombre_signaux": len(signaux_module2),
}
entrees_modeles = pd.DataFrame(
    [
        dict(
            modele="GRU de base",
            socle="base_historique_commune.parquet",
            indicateurs_historiques_candidats=len(colonnes_socle_historique),
            historique_cible="Medic’AM décalé et disponible",
            canal_recent="Aucun canal supplémentaire",
        ),
        dict(
            modele="GRU consolidé",
            socle="base_historique_commune.parquet",
            indicateurs_historiques_candidats=len(colonnes_socle_historique),
            historique_cible="Medic’AM décalé et disponible",
            canal_recent="PharmaSentinel quantifié et vérifié ; structure vide",
        ),
    ]
)
display(entrees_modeles)
print(f"{len(signaux_module2)} signal récent enregistré ; aucune valeur simulée.")

## Historique commun aux modèles

# Cellule 11
# Exporter les valeurs et les informations nécessaires à leur réutilisation.
tables = {
    "base_historique_commune": base,
    "base_mensuelle_consolidee": base,
    "variables_socle_historique": variables_socle_historique,
    "signaux_module2": signaux_module2,
    "provenance_signaux_module2": provenance_module2,
    "dictionnaire_signaux_module2": dictionnaire_module2,
    "entrees_modeles": entrees_modeles,
    "variables_externes_mensuelles": variables_mensuelles.reset_index(),
    "observations_externes_mensuelles": signaux,
    "dictionnaire_variables": dictionnaire,
    "couverture_variables": couverture,
    "couverture_sources": bilan_sources.rename_axis("famille").reset_index(),
    "masques_valeurs_manquantes": masque_manquant.reset_index(),
    "qualite_mensuelle": qualite_mensuelle,
    "regles_disponibilite": regles_disponibilite,
    "statistiques_distributions": statistiques,
    "statistiques_cible_par_atc3": statistiques_cible,
    "couverture_commune": couverture_commune,
    "recommandations_preparation": dictionnaire[
        ["variable", "famille", "imputation_proposee", "transformation_proposee", "ajustement"]
    ],
    "strategies_imputation": strategies,
    "points_eloignes_conserves": points_eloignes,
    "quarantaine_geodair_heritee": quarantaine_geodair,
    "anomalies_spf_heritees": anomalies_spf,
    "annexe_spf_variants_mensuels": annexe("spf_variants_annexe"),
    "annexe_meteo_gel_chaleur": annexe("meteo_extremes_annexe"),
}
for nom, t in tables.items():
    t.to_parquet(SORTIE / (nom + ".parquet"), index=False)
    if nom not in ["observations_externes_mensuelles", "qualite_mensuelle"]:
        t.to_csv(SORTIE / (nom + ".csv"), index=False, encoding="utf-8-sig")
manifeste = {
    "cree_le": MAINTENANT.isoformat(),
    "notebook": "09_consolidation_donnees.ipynb",
    "registre": REGISTRE,
    "manifestes_amont": {
        r["code"]: json.loads((RACINE / r["manifeste"]).read_text(encoding="utf-8"))
        for r in REGISTRE["sources"]
    },
    "parametres": parametres,
    "architecture": architecture,
    "contrat_module2": contrat_module2,
    "jointure": "gauche sur le mois ; plusieurs ATC3 pour un seul vecteur externe mensuel",
    "mesure_RNSA": "Totaux quotidiens fournis dans les seuls CSV, selon notebook 08",
    "annexes": "Variants SPF mensuels source et gel/chaleur météo descriptifs ; hors variables du modèle",
    "statistiques": "Diagnostics descriptifs seulement ; aucun paramètre d’imputation ou de scaler estimé",
    "corrections_nouvelles": 0,
    "definitions_des_variables": dictionnaire[
        ["variable", "definition", "unite", "nature"]
    ].to_dict("records"),
}
(SORTIE / "manifeste_provenance.json").write_text(
    json.dumps(manifeste, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
(SORTIE / "parametres_projet.json").write_text(
    json.dumps(parametres, ensure_ascii=False, indent=2), encoding="utf-8"
)
rapport = {
    "lignes": len(base),
    "mois": base.periode.nunique(),
    "classes_ATC3": base.atc3.nunique(),
    "variables_externes": variables_mensuelles.shape[1],
    "cibles_absentes": int(base.nombre_boites.isna().sum()),
    "doublons_mois_ATC3": int(base.duplicated(["periode", "atc3"]).sum()),
    "valeurs_externes_absentes": int(masque_manquant.to_numpy().sum()),
    "negatifs_hors_domaine_signales": int(negatifs_impossibles.sum()),
    "couverture_commune": couverture_commune.to_dict("records"),
    "quarantaine_geodair_preservee": len(quarantaine_geodair),
    "anomalies_spf_preservees": len(anomalies_spf),
    "imputation": "aucune",
    "socle_historique_identique_pour_les_deux_gru": True,
    "signaux_module2_recents": len(signaux_module2),
    "ponderation_implementee": False,
    "transformations_ajustees": "aucune",
    "publication_historique": "inconnue, sauf règles calculables directement à partir des dates",
    "limites": [
        "Territoires et représentativité différents selon les sources",
        "RNSA 2025–2026 absent ; Geod’air 2012 absent",
        "Évolution des réseaux et définitions ; régional et national séparés",
        "Versions historiques et retards à documenter avant backtest",
    ],
}
(SORTIE / "rapport_qualite.json").write_text(
    json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8"
)
reference = {
    "notebook": "09_consolidation_donnees.ipynb",
    "dossier": str(SORTIE.relative_to(RACINE)),
    "cree_le": MAINTENANT.isoformat(),
    "fichier_socle_historique": "base_historique_commune.parquet",
    "signaux_module2": "signaux_module2.parquet",
}
(RACINE / "data/metadata/consolidation_export_courant.json").write_text(
    json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8"
)
# Écarter explicitement les colonnes de provenance des futures entrées numériques.
schema_base = {
    "cles": ["periode", "atc3"],
    "cible": "nombre_boites",
    "variables_externes": variables_mensuelles.columns.tolist(),
    "colonnes_provenance_hors_entrees_modele": [
        c for c in medicam.columns if c not in ["periode", "atc3", "nombre_boites"]
    ],
    "regle_entrees": "Socle historique identique pour les deux GRU ; historique de la cible décalé et disponible seulement",
    "fichier_socle_historique": "base_historique_commune.parquet",
    "alias_compatibilite": "base_mensuelle_consolidee.parquet",
    "variables_historiques_candidates_communes": colonnes_socle_historique,
    "historique_cible": "nombre_boites, décalé selon l’origine ; jamais la cible future en entrée",
    "modeles": {
        "gru_base": {
            "socle": "base_historique_commune.parquet",
            "variables_historiques_candidates": colonnes_socle_historique,
            "signaux_module2": None,
        },
        "gru_consolide": {
            "socle": "base_historique_commune.parquet",
            "variables_historiques_candidates": colonnes_socle_historique,
            "signaux_module2": "signaux_module2.parquet",
            "provenance_module2": "provenance_signaux_module2.parquet",
        },
    },
}
(SORTIE / "schema_base.json").write_text(
    json.dumps(schema_base, ensure_ascii=False, indent=2), encoding="utf-8"
)

(SORTIE / "schema_signaux_module2.json").write_text(
    json.dumps(contrat_module2, ensure_ascii=False, indent=2), encoding="utf-8"
)
(SORTIE / "architecture_modeles.json").write_text(
    json.dumps(architecture, ensure_ascii=False, indent=2), encoding="utf-8"
)
resume = (
    "# Deux GRU, un même socle historique\n\n"
    + f"Socle commun : {len(base)} lignes et {variables_mensuelles.shape[1]} indicateurs externes, dont {len(colonnes_socle_historique)} candidats identiques pour les deux GRU.\n\n"
    + "GRU consolidé : ce même socle et un canal séparé pour les signaux récents quantifiés et vérifiés de PharmaSentinel. Aucun signal récent n’est créé ici.\n\nPondération à apprendre et évaluer par le modèle, sans coefficients de Gemma. Aucun entraînement, imputation, scaler ajusté ou mécanisme de pondération développé. Horizons 1/3/6 mois ; fenêtres 12/24 mois.\n"
)
(SORTIE / "synthese.md").write_text(resume, encoding="utf-8")
(RACINE / "data/metadata/architecture_modeles.json").write_text(
    json.dumps(architecture, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("Le socle historique commun et la structure distincte PharmaSentinel sont enregistrés.")
## Historique et canal documentaire
## Une base commune et deux canaux distincts

