"""Lecture des résultats Colab validés, sans entraînement ni écriture d'export."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pharmasupply.pharmademand.chronos16 import CLES, MODELES, empreinte, metriques


def charger_resultats(dossier):
    d = Path(dossier)
    execution = d / "execution_gpu"
    manifeste = json.loads((execution / "manifeste.json").read_text(encoding="utf-8"))
    preparation = json.loads((d / "manifeste.json").read_text(encoding="utf-8"))
    attendu = {"fichiers": preparation["fichiers"], "versions": manifeste["versions"],
               "configuration": manifeste["configuration"]}
    if hashlib.sha256(json.dumps(attendu, sort_keys=True).encode()).hexdigest() != manifeste["signature"]:
        raise ValueError("Les résultats ne correspondent pas au paquet préparé")
    if not manifeste["finetuning_execute"] or not manifeste["checkpoint_recharge"] or manifeste["test_utilise"]:
        raise ValueError("Le manifeste ne confirme pas l'expérience attendue")
    for nom, h in manifeste["fichiers"].items():
        if empreinte(execution / nom) != h:
            raise ValueError("Résultat altéré : " + nom)
    previsions = pd.read_parquet(execution / "previsions_validation.parquet")
    references = pd.read_parquet(d / "references_validation.parquet").query(
        "configuration == 'essentielle' and retard_medicam == 3 and modele == 'GRU B16'")
    if not previsions.cible_mois.between("2022-05-01", "2023-04-01").all():
        raise ValueError("Une observation sort de la validation")
    for valeurs, table in previsions.groupby(CLES):
        selection = (references[CLES] == pd.Series(dict(zip(CLES, valeurs)))).all(axis=1)
        ref = references.loc[selection].set_index("sample_id").observe_boites.sort_index()
        if set(table.modele) != set(MODELES):
            raise ValueError("Les cinq modèles sont nécessaires")
        for _, groupe in table.groupby("modele"):
            y = groupe.set_index("sample_id").observe_boites.sort_index()
            if not y.index.is_unique or not y.index.equals(ref.index) or not np.array_equal(y, ref):
                raise ValueError("Les modèles ne portent pas sur les mêmes observations")
    scores, _ = metriques(previsions)
    anciens = pd.read_parquet(execution / "comparaisons.parquet")
    ordre = CLES + ["modele"]
    a, b = scores.set_index(ordre).sort_index(), anciens.set_index(ordre).sort_index()
    if not a.index.equals(b.index) or not np.allclose(a, b, rtol=1e-12, atol=1e-10):
        raise ValueError("Les métriques recalculées diffèrent des exports")
    erreurs_carrees = previsions.assign(MSE=(previsions.observe_boites - previsions.prediction_boites).pow(2))
    mse = erreurs_carrees.groupby(ordre).MSE.mean().reset_index()
    scores = scores.merge(mse, on=ordre, validate="one_to_one")
    config = manifeste["configuration"]
    parametres = []
    for w in [12, 24]:
        preuve = json.loads((execution / f"fenetre_{w}/preuve_lora.json").read_text(encoding="utf-8"))
        if not preuve["lora_mis_a_jour"] or not preuve["base_inchangee"] or preuve["steps"] != config["num_steps"]:
            raise ValueError("Preuve LoRA incomplète")
        parametres.append({"Fenêtre (mois)": w, "Pas": preuve["steps"],
            "Learning rate": f"{config['learning_rate']:.0e}", "Batch Chronos": config["batch_size"],
            "Rang LoRA": config["lora_config"]["r"], "Loss au pas 200": preuve["loss"][-1]["loss"]})
    return {"previsions": previsions, "scores": scores, "parametres": pd.DataFrame(parametres),
            "manifeste": manifeste, "versions": json.loads((execution / "versions.json").read_text(encoding="utf-8"))}


def tableau_performances(scores, fenetre):
    """Trois métriques par horizon, avec unités définies dans le notebook."""
    mesures = ["WAPE", "MSE", "RMSE"]
    t = scores.loc[scores.fenetre.eq(fenetre)].pivot(index="modele", columns="horizon", values=mesures)
    colonnes = pd.MultiIndex.from_product([[1, 3, 6], mesures], names=["Horizon (mois)", "Métrique"])
    t = t.swaplevel(axis=1).reindex(index=MODELES, columns=colonnes).rename_axis("Modèle")
    formats = {(h, m): "{:.2e}" if m == "MSE" else "{:,.0f}" if m == "RMSE" else "{:.2f}"
               for h, m in colonnes}
    return t.style.format(formats, thousands=" ")


def tableau_apport_lora(scores):
    """Gain zero-shot moins LoRA, calculé séparément pour chaque métrique."""
    t = scores.loc[scores.modele.isin(["Chronos zero-shot", "Chronos LoRA"])]
    tableaux, formats = {}, {}
    for m in ["WAPE", "MSE", "RMSE"]:
        v = t.pivot(index=["fenetre", "horizon"], columns="modele", values=m)
        v = v.rename(columns={"Chronos zero-shot": "Zero-shot", "Chronos LoRA": "LoRA"})
        v = v[["Zero-shot", "LoRA"]]
        v["Gain"] = v["Zero-shot"] - v["LoRA"]
        tableaux[m] = v
        for c in v.columns:
            formats[(m, c)] = ("{:+.2e}" if c == "Gain" else "{:.2e}") if m == "MSE" else (
                "{:+,.0f}" if c == "Gain" else "{:,.0f}") if m == "RMSE" else (
                "{:+.2f}" if c == "Gain" else "{:.2f}")
    return pd.concat(tableaux, axis=1).rename_axis(["Fenêtre (mois)", "Horizon (mois)"]).style.format(formats, thousands=" ")
