"""Lecture des références et sauvegardes du notebook 12.

Le GRU, les DataLoader et l'apprentissage restent présentés dans le notebook.
Ces fonctions gèrent les fichiers, les identifiants et la traçabilité, sans
modifier les lots 10 et 11 ni charger de tenseurs du test final.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from pharmasupply.pharmademand.notebook10 import charger_preparation10
from pharmasupply.pharmademand.premiers_modeles import empreinte, retour_boites


def charger_references12(racine: Path) -> dict:
    """Retrouver les deux lots compatibles et les prévisions de validation 11."""
    preparation = charger_preparation10(racine)
    ref11 = json.loads((racine / "data/metadata/premiers_modeles_export_courant.json").read_text(encoding="utf-8"))
    source11 = racine / ref11["dossier"]
    manifeste11 = json.loads((source11 / "manifeste_modeles.json").read_text(encoding="utf-8"))
    if (racine / manifeste11["source10"]).resolve() != preparation["dossier"].resolve():
        raise ValueError("Les résultats 11 ne correspondent pas au lot 10 courant")
    previsions11 = pd.read_parquet(source11 / "previsions_validation.parquet")
    if not previsions11.jeu.eq("validation").all():
        raise ValueError("Seules les prévisions de validation sont admissibles")
    preparation.update({"source11": source11, "previsions11": previsions11})
    return preparation


def sauvegarder_gru(sortie: Path, cas, donnees: dict, modele, historique: pd.DataFrame,
                    prediction, pretraitements: dict, secondes: float, role: str) -> tuple[pd.DataFrame, dict]:
    """Enregistrer un GRU et ses prévisions, dans l'ordre des sample_id du lot 10."""
    cas_id = f"{cas.configuration}_w{cas.fenetre}_h{cas.horizon}_retard{cas.retard_medicam}"
    taille = int(modele.gru.hidden_size)
    modele_id = f"{cas_id}_gru{taille}"
    fichier = Path("modeles") / (modele_id + ".pt")
    meilleure_epoque = int(historique.loc[historique.val_mse.idxmin(), "epoque"])
    checkpoint = {
        "state_dict": modele.state_dict(), "input_size": int(modele.gru.input_size),
        "hidden_size": taille, "num_layers": 1, "batch_first": True,
        "calendrier_futur": 5, "classes_atc3": 16, "horizons": 2,
        "meilleure_epoque": meilleure_epoque, "graine": 42,
    }
    torch.save(checkpoint, sortie / fichier)
    historique.assign(modele_id=modele_id).to_parquet(
        sortie / "apprentissages" / (modele_id + ".parquet"), index=False
    )
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(historique.epoque, historique.train_mse, label="Entraînement")
    ax.plot(historique.epoque, historique.val_mse, label="Validation")
    ax.axvline(meilleure_epoque, color="grey", linestyle="--", label="Poids retenus")
    ax.set(xlabel="Époque", ylabel="MSE normalisée", title=modele_id)
    ax.legend()
    fig.tight_layout()
    fig.savefig(sortie / "apprentissages" / (modele_id + ".png"), dpi=120)
    plt.close(fig)
    meta = donnees["meta_validation"].copy()
    meta["cas_id"], meta["modele_id"] = cas_id, modele_id
    meta["configuration"], meta["modele"], meta["hidden_size"] = cas.configuration, "GRU", taille
    meta["observe_boites"] = donnees["validation"]["y_boites"].numpy().ravel()
    meta["prediction_boites"], meta["prediction_brute_boites"] = retour_boites(
        prediction, meta.atc3_id.to_numpy(), pretraitements
    )
    meta["projection_zero"] = meta.prediction_brute_boites.lt(0)
    description = {
        "cas_id": cas_id, "modele_id": modele_id, "role": role,
        "configuration": cas.configuration, "fenetre": int(cas.fenetre),
        "horizon": int(cas.horizon), "retard_medicam": int(cas.retard_medicam),
        "input_size": checkpoint["input_size"], "hidden_size": taille,
        "num_layers": 1, "parametres": sum(p.numel() for p in modele.parameters() if p.requires_grad),
        "epoque_retenue": meilleure_epoque, "epochs_effectuees": len(historique),
        "meilleure_val_mse": float(historique.val_mse.min()), "secondes": float(secondes),
        "n_train": len(donnees["meta_train"]), "n_validation": len(meta),
        "fichier": str(fichier), "fichiers_entree": donnees["fichiers"],
        "cibles_train": [str(donnees["meta_train"].cible_mois.min()), str(donnees["meta_train"].cible_mois.max())],
        "cibles_validation": [str(meta.cible_mois.min()), str(meta.cible_mois.max())],
    }
    (sortie / "modeles" / (modele_id + ".json")).write_text(
        json.dumps(description, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta, description


def verifier_cohortes(gru: pd.DataFrame, references11: pd.DataFrame) -> None:
    """Exiger les mêmes observations et cibles avant toute comparaison."""
    colonnes = ["cas_id", "sample_id", "atc3", "cible_mois", "observe_boites"]
    attendu = references11[colonnes].drop_duplicates().sort_values(["cas_id", "sample_id"]).reset_index(drop=True)
    observe = gru[colonnes].sort_values(["cas_id", "sample_id"]).reset_index(drop=True)
    if len(observe) != len(attendu) or not observe.eq(attendu).all().all():
        raise ValueError("Les cohortes GRU et références 11 diffèrent")


def finaliser_gru12(racine: Path, references: dict, sortie: Path, tables: dict,
                    modeles: list, architectures: list, reglages: dict, taille: int) -> dict:
    """Sauvegarder les comparaisons et les références nécessaires à la reproduction."""
    for nom, table in tables.items():
        table.to_parquet(sortie / (nom + ".parquet"), index=False)
        if not nom.startswith("previsions_"):
            table.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    for nom, lignes in [("index_modeles", modeles), ("index_architectures", architectures)]:
        table = pd.DataFrame([{k: v for k, v in r.items() if k != "fichiers_entree"} for r in lignes])
        table.to_parquet(sortie / (nom + ".parquet"), index=False)
        table.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    (sortie / "reglages.json").write_text(json.dumps(reglages, ensure_ascii=False, indent=2), encoding="utf-8")
    entree = references["dossier"]
    schema10 = json.loads((entree / "schema_tenseurs.json").read_text(encoding="utf-8"))
    schema = {
        "classe": "GRUBase", "hidden_size": int(taille), "num_layers": 1,
        "batch_first": True, "representation": "sorties[:, -1, :]",
        "entrees_historiques": {k: v["X"] for k, v in schema10.items()},
        "calendrier_futur": schema10["essentielle"]["future_calendar"],
        "atc3_id": references["pretraitements"]["atc3_id"],
        "horizons": ["horizon", "horizon_from_last_observed"],
        "concat_sortie": ["derniere_representation", "calendrier_futur", "atc3_one_hot", "horizons"],
        "tete": "nn.Linear(hidden_size + 5 + 16 + 2, 1)",
        "retour_boites": "inverse StandardScaler par ATC3, puis expm1 ; borne zéro identique au notebook 11",
        "pretraitements": str((entree / "pretraitements.joblib").relative_to(racine)),
        "canal_pharmasentinel": False,
    }
    (sortie / "schema_modele.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    cours = Path(r"~\Downloads\ai-dev-teaching-hub-main\Deep-Learning\Live_2\Alyra - RNN_LSTM_GRU_Series_Temporelles.ipynb")
    notebook = racine / "notebooks/12_entrainement_gru_base.ipynb"
    cellules = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cellules if c["cell_type"] == "code")
    reference11 = references["source11"]
    param10 = json.loads((entree / "parametres_preparation.json").read_text(encoding="utf-8"))
    manifeste = {
        "notebook": notebook.name, "execute_le_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source10": str(entree.relative_to(racine)), "source11": str(reference11.relative_to(racine)),
        "manifeste10_sha256": empreinte(entree / "manifeste_preparation.json"),
        "pretraitements10_sha256": empreinte(entree / "pretraitements.joblib"),
        "manifeste11_sha256": empreinte(reference11 / "manifeste_modeles.json"),
        "previsions11_sha256": empreinte(reference11 / "previsions_validation.parquet"),
        "code_notebook_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "module_exports_sha256": empreinte(Path(__file__)),
        "support_alyra": {"fichier": str(cours), "sha256": empreinte(cours),
                          "cellules": [9, 14, 39, 41, 43, 51],
                          "adaptation": "Progression séquences/GRU/Adam/MSE/early stopping/évaluation ; API Keras adaptée à PyTorch"},
        "reglages": reglages, "tailles_comparees": [16, 32, 64], "hidden_size_retenu": int(taille),
        "choix_architecture": "WAPE global du pilote essentiel, W12, H1, retard3 ; égalité départagée par paramètres puis durée",
        "architectures": architectures, "modeles_retenus": modeles,
        "nombre_cas_grille": len(modeles),
        "nombre_gru_uniques": len({m["fichier"] for m in modeles + architectures}),
        "pilote_reutilise": True, "test_charge": False, "test_evalue": False,
        "modeles11_reentraines": False, "pretraitements_reajustes": False,
        "gru_consolide_developpe": False, "pharmasentinel_developpe": False,
        "chronos_entraine": False, "type_evaluation": "Validation de sélection, sans backtest opérationnel point-in-time",
        "gel_train_conventionnel": param10["gel_train"],
        "gel_validation_conventionnel": param10["gel_validation"],
        "disponibilite": {k: param10[k] for k in ["disponibilite_exogenes", "disponibilite_medicam", "calendrier"]},
        "limites": [
            "Taille cachée sélectionnée sur un seul cas de validation puis figée pour la grille",
            "Validation de 12/10/7 mois également utilisée pour l'arrêt anticipé ; scores non indépendants",
            "Une seule graine et peu de cycles saisonniers ; différences non confirmées statistiquement",
            "Budgets d'apprentissage GRU et MLP différents : la comparaison ne mesure pas uniquement l'architecture",
            "Disponibilités conventionnelles, sans publications ni révisions historiques reconstituées",
            "WAPE global dominé par les classes les plus consommées ; WAPE moyen des classes fourni",
        ],
        "versions": {n: importlib.metadata.version(n) for n in ["numpy", "pandas", "torch", "scikit-learn"]},
        "fichiers": {str(p.relative_to(sortie)): empreinte(p) for p in sorted(sortie.rglob("*"))
                     if p.is_file() and p.name != "manifeste_gru_base.json"},
    }
    (sortie / "manifeste_gru_base.json").write_text(json.dumps(manifeste, ensure_ascii=False, indent=2), encoding="utf-8")
    pointeur = {"notebook": notebook.name, "dossier": str(sortie.relative_to(racine))}
    (racine / "data/metadata/gru_base_export_courant.json").write_text(json.dumps(pointeur, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifeste
