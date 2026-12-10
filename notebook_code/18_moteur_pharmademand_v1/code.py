

# Moteur Chronos V1
## Modèle et données

# Cellule 2
from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

# Retrouver le projet depuis la racine ou le dossier notebooks.
RACINE = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(RACINE / "src"))

from pharmasupply.pharmademand.moteur import PharmaDemandEngine

moteur = PharmaDemandEngine(RACINE)
configuration = moteur.config.values

display(pd.Series({
    "Modèle de base": configuration["model_id"],
    "Adaptateur": configuration["adapter_version"],
    "Fenêtre historique": f'{configuration["context_length"]} mois',
    "Retard Medic’AM": f'{configuration["medicam_lag"]} mois',
    "Classes ATC3": len(configuration["atc3"]),
    "Indicateurs externes": len(configuration["covariates"]),
}, name="Configuration active").to_frame())

# Cellule 3
# Les tables ont été lues et harmonisées par ForecastData.
donnees = moteur.data.frame
calendrier = moteur.data.calendar
display(donnees[["periode", "atc3", "nombre_boites"]].head())

# Cellule 4
# Distinguer les variables connues dans le futur des mesures historiques.
variables = pd.DataFrame({
    "Variable entraînée": configuration["covariates"],
    "Utilisation": [
        "Historique et calendrier futur" if nom in configuration["known_future_covariates"]
        else "Historique disponible à l’origine"
        for nom in configuration["covariates"]
    ],
})
display(variables)

## Disponibilité et entrées Chronos

# Cellule 5
# Choisir une origine compatible ; None conserve les 16 classes.
ORIGINE = "2026-06"
HORIZONS = [1, 3, 6]
CLASSES = None
CLASSE_EXEMPLE = "R06A"

couverture = moteur.available_origins(classes=CLASSES, horizons=HORIZONS)
display(pd.Series({
    "Première origine possible": couverture["origine_min"],
    "Dernière origine possible": couverture["origine_max"],
    "Dernier mois Medic’AM dans les fichiers": couverture["dernier_mois_medicam_fichiers"],
    "Fin du calendrier disponible": couverture["fin_calendrier"],
}, name="Couverture pour les horizons choisis").to_frame())

# Cellule 6
# Construire les dates du contexte et des cibles à partir de l'origine.
origine_mois = pd.Period(ORIGINE, freq="M").start_time
dernier_mois_connu = origine_mois - pd.DateOffset(months=configuration["medicam_lag"])
mois_contexte = pd.date_range(end=origine_mois, periods=configuration["context_length"], freq="MS")
mois_futurs = pd.date_range(origine_mois + pd.offsets.MonthBegin(), periods=max(HORIZONS), freq="MS")

protocole = pd.DataFrame({
    "Horizon": HORIZONS,
    "Mois cible": [(origine_mois + pd.DateOffset(months=h)).strftime("%Y-%m") for h in HORIZONS],
    "Dernière consommation connue": dernier_mois_connu.strftime("%Y-%m"),
    "Distance depuis cette consommation (mois)": [h + configuration["medicam_lag"] for h in HORIZONS],
})
display(protocole)

# Cellule 7
# Extraire la fenêtre puis masquer les consommations indisponibles selon le retard Medic’AM.
contexte_exemple = moteur.data.series.loc[CLASSE_EXEMPLE].reindex(mois_contexte).copy()
contexte_exemple.loc[mois_contexte > dernier_mois_connu, "nombre_boites"] = float("nan")

# Reprendre uniquement le calendrier validé pour les mois du contexte.
calendrier_historique = moteur.data.calendar.reindex(mois_contexte)
contexte_exemple[configuration["known_future_covariates"]] = calendrier_historique
contexte_exemple = contexte_exemple.reset_index(names="periode")
contexte_exemple["atc3"] = CLASSE_EXEMPLE

apercu = contexte_exemple[["periode", "nombre_boites"]].copy()
apercu["periode"] = apercu.periode.dt.strftime("%Y-%m")
display(apercu.rename(columns={
    "periode": "Mois du contexte", "nombre_boites": "Consommation accessible (boîtes)"
}).style.format({"Consommation accessible (boîtes)": "{:,.0f}"}, na_rep="Indisponible", thousands=" "))

# Cellule 8
# Préparer les cinq variables calendaires des mois futurs, sans autre indicateur.
calendrier_futur = calendrier.reindex(mois_futurs)
display(calendrier_futur.rename_axis("Mois cible").round(3))

# Cellule 9
# Construire une entrée native : cible masquée, passé et calendrier futur.
entree_chronos = {
    "target": contexte_exemple.nombre_boites.to_numpy("float32"),
    "past_covariates": {
        nom: contexte_exemple[nom].to_numpy("float32")
        for nom in configuration["covariates"]
    },
    "future_covariates": {
        nom: calendrier_futur[nom].to_numpy("float32")
        for nom in configuration["known_future_covariates"]
    },
}

# Le moteur applique cette préparation aux 16 classes, avec le même schéma.
entrees = moteur.data.prepare(ORIGINE, classes=CLASSES, horizons=HORIZONS)
display(pd.DataFrame({
    "Entrée Chronos": ["target", "past_covariates", "future_covariates"],
    "Dimensions": [
        f'{len(entree_chronos["target"])} mois',
        f'{len(entree_chronos["past_covariates"])} variables × {len(mois_contexte)} mois',
        f'{len(entree_chronos["future_covariates"])} variables × {len(mois_futurs)} mois',
    ],
}))

# Cellule 10
# Afficher les mois réellement utilisés par la référence saisonnière.
reference = entrees.naive.loc[entrees.naive.atc3.eq(CLASSE_EXEMPLE),
    ["horizon", "cible_mois", "mois_reference_naive", "prevision_naive"]].copy()
for nom in ["cible_mois", "mois_reference_naive"]:
    reference[nom] = reference[nom].dt.strftime("%Y-%m")
display(reference.rename(columns={
    "horizon": "Horizon", "cible_mois": "Mois cible",
    "mois_reference_naive": "Mois repris", "prevision_naive": "Référence (boîtes)"
}).reset_index(drop=True))

## Moteur Chronos + LoRA sur CPU

# Cellule 11
# Charger une seule fois le checkpoint déjà entraîné sur le CPU.
pipeline = moteur.predictor.load()
trace = moteur.predictor.trace
display(pd.Series({
    "Modèle": trace["modele_base"],
    "Adaptateur chargé": configuration["adapter_version"],
    "Fenêtre de l'adaptateur": configuration["context_length"],
    "Périphérique": trace["device"],
    "Paramètres entraînables": trace["parametres_entrainables"],
}, name="Modèle chargé").to_frame())

# Cellule 12
# Charger Chronos + LoRA et produire les prévisions des classes retenues.
resultat = moteur.forecast(ORIGINE, classes=CLASSES, horizons=HORIZONS)
previsions = resultat.forecasts

display(previsions.groupby(["modele_utilise", "statut_inference"]).size().rename("Prévisions").to_frame())
trace_modele = resultat.provenance["modele"]
display(Markdown(
    f'**{len(previsions)} prévisions**, pour **{previsions.atc3.nunique()} classes ATC3**. '
    f'Adaptateur chargé : **{"oui" if trace_modele.get("adaptateur_verifie") else "non"}** ; '
    f'calcul sur **{trace_modele.get("device", "non renseigné")}**. '
    'Aucun entraînement pendant cette exécution.'
))

## Lecture des résultats

# Cellule 13
# Présenter les trois horizons pour R06A, en nombre de boîtes remboursées.
exemple = previsions.loc[previsions.atc3.eq(CLASSE_EXEMPLE)].sort_values("horizon").copy()
colonnes = ["mois_cible", "horizon", "prevision_boites", "p10", "p90", "prevision_naive", "statut_inference"]
tableau = exemple[colonnes].rename(columns={
    "mois_cible": "Mois cible", "horizon": "Horizon", "prevision_boites": "Prévision principale",
    "p10": "P10", "p90": "P90", "prevision_naive": "Naïve saisonnière", "statut_inference": "Statut",
})
display(tableau.reset_index(drop=True).style.format(
    {nom: "{:,.0f}" for nom in ["Prévision principale", "P10", "P90", "Naïve saisonnière"]},
    thousands=" ", na_rep="—",
))

# Cellule 14
# Situer les prévisions par rapport aux seules consommations connues à l'origine.
dates_cibles = pd.to_datetime(exemple.mois_cible)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(contexte_exemple.periode, contexte_exemple.nombre_boites / 1e6,
        color="#315A7D", marker="o", label="Medic’AM accessible à l’origine")
ax.axvspan(entrees.last_known + pd.offsets.MonthBegin(), entrees.origin_month + pd.offsets.MonthBegin(),
           color="#B8BFC7", alpha=.25, label="Consommations indisponibles à l’origine")
ax.axvline(entrees.origin_month + pd.offsets.MonthEnd(), color="#666666", linestyle=":", label="Origine de prévision")
ax.scatter(dates_cibles, exemple.prevision_boites / 1e6, color="#4F846B", s=55, zorder=3, label="Prévision principale")
ax.errorbar(dates_cibles, exemple.prevision_mediane / 1e6,
            yerr=[(exemple.prevision_mediane - exemple.p10) / 1e6, (exemple.p90 - exemple.prevision_mediane) / 1e6],
            fmt="none", color="#4F846B", capsize=6, label="P10–P90 Chronos, non calibrés")
ax.scatter(dates_cibles, exemple.prevision_naive / 1e6, color="#BA874D", marker="x", s=65, label="Naïve saisonnière")
ax.set(title=f"{CLASSE_EXEMPLE} — France — origine {ORIGINE}", xlabel="Mois", ylabel="Millions de boîtes remboursées")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax.grid(axis="y", alpha=.2)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False, fontsize=9)
fig.autofmt_xdate(rotation=30)
fig.tight_layout()
plt.show()

## Prévisions produites par le moteur

# Cellule 15
# Identifier les versions et les fichiers qui ont produit les prévisions.
display(pd.Series({
    "Moteur": configuration["engine_id"],
    "Version du moteur": configuration["engine_version"],
    "Révision du modèle": configuration["model_revision"],
    "Adaptateur": configuration["adapter_path"],
    "Historique": configuration["data_path"],
    "Calendrier": configuration["calendar_path"],
    "Disponibilité": configuration["availability_policy"],
}, name="Provenance du lot").to_frame())

# Cellule 16
# Créer un lot distinct à chaque exécution, sans écraser les sorties précédentes.
DOSSIER_SORTIE = RACINE / "data/processed" / ("pharmademand_v1_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
resultat.export(DOSSIER_SORTIE)
fig.savefig(DOSSIER_SORTIE / f"previsions_{CLASSE_EXEMPLE.lower()}.png", dpi=140, bbox_inches="tight")
display(Markdown(f'Exports enregistrés dans **`{DOSSIER_SORTIE.relative_to(RACINE).as_posix()}`**.'))
