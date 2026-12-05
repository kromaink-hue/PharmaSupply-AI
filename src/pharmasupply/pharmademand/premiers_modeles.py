"""Lecture et exports du notebook 11, sans toucher aux données préparées.

Les choix des modèles et la boucle d'apprentissage restent dans le notebook.
Ce module regroupe seulement la lecture des lots, l'alignement des identifiants
et l'enregistrement des résultats et de leur provenance.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch


def empreinte(fichier: Path) -> str:
    with fichier.open("rb") as flux:
        return hashlib.file_digest(flux, "sha256").hexdigest()


def charger_cas(dossier: Path, index: pd.DataFrame, metadonnees: pd.DataFrame, cas) -> dict:
    """Charger seulement train/validation et conserver l'ordre des sample_id."""
    selection = index.loc[
        index.configuration.eq(cas.configuration)
        & index.retard_medicam.eq(cas.retard_medicam)
        & index.fenetre.eq(cas.fenetre)
        & index.horizon.eq(cas.horizon)
    ]
    resultat = {"fichiers": {}}
    for jeu in ["train", "validation"]:
        lignes = selection.loc[selection.jeu.eq(jeu)]
        if len(lignes) != 1:
            raise ValueError(f"Un lot {jeu} unique est nécessaire")
        fichier = dossier / lignes.iloc[0].fichier
        lot = torch.load(fichier, map_location="cpu", weights_only=True)
        meta = metadonnees.set_index("sample_id").loc[lot["sample_id"].numpy()].reset_index()
        if not meta.jeu.eq(jeu).all():
            raise ValueError("Les identifiants ne correspondent pas à la période demandée")
        resultat[jeu], resultat["meta_" + jeu] = lot, meta
        resultat["fichiers"][jeu] = {"chemin": str(fichier.relative_to(dossier)), "sha256": empreinte(fichier)}
    return resultat


def retour_boites(prediction, ids, pretraitements) -> tuple[np.ndarray, np.ndarray]:
    """Inverser les transformations 10, puis appliquer la borne physique zéro.

    La prévision brute est conservée séparément. Aucun plafond ni arrondi
    n'est appliqué ; un débordement numérique interrompt l'export.
    """
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    ids = np.asarray(ids)
    if len(ids) != len(prediction) or not np.isin(ids, list(pretraitements["atc3_id"].values())).all():
        raise ValueError("Identifiants ATC3 absents ou non alignés avec les prévisions")
    brut = np.empty_like(prediction)
    for classe, identifiant in pretraitements["atc3_id"].items():
        masque = ids == identifiant
        if masque.any():
            scaler = pretraitements["scalers_y_par_atc3"][classe]
            brut[masque] = np.expm1(scaler.inverse_transform(prediction[masque, None]))[:, 0]
    if not np.isfinite(brut).all():
        raise ValueError("Prévision non finie après retour en boîtes")
    return np.maximum(brut, 0), brut


def enregistrer_cas(sortie: Path, cas, donnees: dict, ridge, mlp, historique: pd.DataFrame,
                    naive: pd.DataFrame, pred_ridge, pred_mlp, pretraitements: dict,
                    reglages: dict) -> tuple[pd.DataFrame, dict]:
    """Sauvegarder les deux modèles et trois prévisions sur les mêmes exemples."""
    identifiant = f"{cas.configuration}_w{cas.fenetre}_h{cas.horizon}_retard{cas.retard_medicam}"
    chemin_ridge = Path("modeles") / (identifiant + "_ridge.joblib")
    chemin_mlp = Path("modeles") / (identifiant + "_mlp.pt")
    joblib.dump(ridge, sortie / chemin_ridge)
    checkpoint = {
        "state_dict": mlp.state_dict(), "entrees": int(ridge.n_features_in_),
        "couches_cachees": [64, 32], "activation": "ReLU", "sortie": 1,
        "meilleure_epoque": int(historique.loc[historique.val_mse.idxmin(), "epoque"]),
        "graine": reglages["graine"],
    }
    torch.save(checkpoint, sortie / chemin_mlp)
    historique = historique.assign(cas_id=identifiant)
    historique.to_parquet(sortie / "apprentissages" / (identifiant + ".parquet"), index=False)
    meta = donnees["meta_validation"].copy()
    meta["configuration"] = cas.configuration
    meta["observe_boites"] = donnees["validation"]["y_boites"].numpy().ravel()
    meta["cas_id"] = identifiant
    morceaux = []
    for modele, prediction in [("Naïf saisonnier", None), ("Ridge", pred_ridge), ("MLP", pred_mlp)]:
        table = meta.copy()
        table["modele"] = modele
        if prediction is None:
            table["prediction_boites"] = naive.prediction_boites.to_numpy()
            table["prediction_brute_boites"] = table.prediction_boites
            table["mois_reference_naive"] = naive.mois_utilise.to_numpy()
            table["repli_naive"] = naive.repli.to_numpy()
            table["available_at_reference_naive"] = naive.available_at_reference.to_numpy()
        else:
            valeurs, brutes = retour_boites(prediction, table.atc3_id.to_numpy(), pretraitements)
            table["prediction_boites"], table["prediction_brute_boites"] = valeurs, brutes
            table["mois_reference_naive"] = pd.NaT
            table["repli_naive"] = False
            table["available_at_reference_naive"] = pd.NaT
        table["projection_zero"] = table.prediction_brute_boites.lt(0)
        morceaux.append(table)
    description = {
        "cas_id": identifiant, "configuration": cas.configuration,
        "fenetre": int(cas.fenetre), "horizon": int(cas.horizon),
        "retard_medicam": int(cas.retard_medicam), "entrees": int(ridge.n_features_in_),
        "n_train": len(donnees["meta_train"]), "n_validation": len(meta),
        "ridge": str(chemin_ridge), "mlp": str(chemin_mlp),
        "ridge_alpha": float(ridge.alpha), "epochs_effectuees": len(historique),
        "meilleure_epoque": checkpoint["meilleure_epoque"],
        "meilleure_val_mse": float(historique.val_mse.min()),
        "fichiers_entree": donnees["fichiers"],
        "dates_cibles_train": [str(donnees["meta_train"].cible_mois.min()), str(donnees["meta_train"].cible_mois.max())],
        "dates_cibles_validation": [str(meta.cible_mois.min()), str(meta.cible_mois.max())],
    }
    (sortie / "modeles" / (identifiant + ".json")).write_text(
        json.dumps(description, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return pd.concat(morceaux, ignore_index=True), description


def finaliser_exports(racine: Path, entree: Path, sortie: Path, previsions: pd.DataFrame,
                      globales: pd.DataFrame, par_classe: pd.DataFrame, comparatif: pd.DataFrame,
                      descriptions: list, reglages: dict, supports: list) -> dict:
    """Enregistrer les résultats, les réglages et les références nécessaires à l'inférence."""
    for nom, table in {
        "previsions_validation": previsions, "metriques_globales": globales,
        "metriques_par_atc3": par_classe, "comparatif_wape": comparatif,
        "index_modeles": pd.DataFrame([{k: v for k, v in r.items() if k != "fichiers_entree"} for r in descriptions]),
    }.items():
        table.to_parquet(sortie / (nom + ".parquet"), index=False)
        if nom != "previsions_validation":
            table.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    schema10 = json.loads((entree / "schema_tenseurs.json").read_text(encoding="utf-8"))
    param10 = json.loads((entree / "parametres_preparation.json").read_text(encoding="utf-8"))
    liste_entrees = {}
    for configuration, schema in schema10.items():
        for fenetre in param10["fenetres"]:
            noms = [f"t{t:+d}__{v}" for t in range(-fenetre + 1, 1) for v in schema["X"]]
            noms += ["cible__" + v for v in schema["future_calendar"]]
            noms += ["atc3__" + c for c in param10["atc3_id"]]
            noms += ["horizon", "horizon_from_last_observed"]
            liste_entrees[f"{configuration}_w{fenetre}"] = noms
    (sortie / "schema_entrees.json").write_text(json.dumps(liste_entrees, ensure_ascii=False, indent=2), encoding="utf-8")
    (sortie / "reglages.json").write_text(json.dumps(reglages, ensure_ascii=False, indent=2), encoding="utf-8")
    reference = json.loads((entree / "manifeste_preparation.json").read_text(encoding="utf-8"))
    cours = Path(r"~\Downloads\ai-dev-teaching-hub-main")
    references_alyra = [{"fichier": s, "sha256": empreinte(cours / s)} for s in supports]
    notebook = racine / "notebooks/11_premiers_modeles_prevision.ipynb"
    cellules = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cellules if c["cell_type"] == "code")
    manifeste = {
        "notebook": "11_premiers_modeles_prevision.ipynb", "source10": str(entree.relative_to(racine)),
        "manifeste10_sha256": empreinte(entree / "manifeste_preparation.json"),
        "pretraitements10_sha256": empreinte(entree / "pretraitements.joblib"),
        "code_notebook_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "module_exports_sha256": empreinte(Path(__file__)),
        "execute_le_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "reference_medicam_naive": reference["reference09"]["dossier"] + "/base_historique_commune.parquet",
        "reference_medicam_sha256": reference["entrees09"]["base_historique_commune.parquet"],
        "supports_alyra": references_alyra, "reglages": reglages, "cas": descriptions,
        "versions": {n: importlib.metadata.version(n) for n in ["numpy", "pandas", "torch", "scikit-learn", "joblib"]},
        "previsions_validation": len(previsions), "nombre_ridge": len(descriptions), "nombre_mlp": len(descriptions),
        "test_charge_pour_modeles": False, "test_evalue": False,
        "validation": "Périodes du notebook 10 conservées ; 12, 10, 7 mois cibles par horizon",
        "gel_train_conventionnel": param10["gel_train"],
        "gel_validation_conventionnel": param10["gel_validation"],
        "type_evaluation": "Validation historique pour sélection ; aucun backtest opérationnel point-in-time",
        "limites": [
            "Validation utilisée pour l'arrêt anticipé : scores de sélection, pas une estimation indépendante",
            "Un seul cycle annuel au mieux et seulement octobre-avril à horizon 6",
            "36 configurations évaluées avec une graine : classement exploratoire, sans preuve de supériorité générale",
            "Disponibilités conventionnelles, sans dates officielles ni révisions historiques reconstituées",
            "WAPE global pondéré par les volumes ; le WAPE moyen des 16 classes est fourni séparément",
        ],
        "projection": "Borne zéro prédéfinie pour Ridge et MLP ; prévisions brutes conservées ; aucun plafond",
        "gru_entraine": False, "chronos_entraine": False, "module2_developpe": False,
        "fichiers": {
            str(p.relative_to(sortie)): empreinte(p)
            for p in sorted(sortie.rglob("*"))
            if p.is_file() and p.name != "manifeste_modeles.json"
        },
    }
    (sortie / "manifeste_modeles.json").write_text(json.dumps(manifeste, ensure_ascii=False, indent=2), encoding="utf-8")
    pointeur = {"notebook": manifeste["notebook"], "dossier": str(sortie.relative_to(racine))}
    (racine / "data/metadata/premiers_modeles_export_courant.json").write_text(json.dumps(pointeur, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifeste
