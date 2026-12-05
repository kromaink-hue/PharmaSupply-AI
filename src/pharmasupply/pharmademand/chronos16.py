"""Adaptation mensuelle native Chronos-2, avec disponibilité par origine."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CODE_REVISION = "1224fafa91e1ecd6674f5204066b159e40b5e4a1"
MODEL_REVISION = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
CLES = ["configuration", "fenetre", "horizon", "retard_medicam"]
MODELES = ["Naïve saisonnière", "MLP M1", "GRU B16", "Chronos zero-shot", "Chronos LoRA"]


def empreinte(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ecrire_json(p, valeur):
    p = Path(p)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(valeur, ensure_ascii=False, indent=2), encoding="utf-8")
    t.replace(p)


def mesures(t):
    erreur = t.observe_boites.to_numpy(float) - t.prediction_boites.to_numpy(float)
    return pd.Series({"MAE": np.abs(erreur).mean(), "RMSE": np.sqrt(np.square(erreur).mean()),
                      "WAPE": 100 * np.abs(erreur).sum() / t.observe_boites.sum()})


def metriques(previsions):
    cles = CLES + ["modele"]
    globales = previsions.groupby(cles).apply(mesures).reset_index()
    classes = previsions.groupby(cles + ["atc3"]).apply(mesures).reset_index()
    macro = classes.groupby(cles).WAPE.mean().rename("WAPE_moyen_classes").reset_index()
    return globales.merge(macro, on=cles), classes


def construire_entrees(dossier, configuration="essentielle", fenetre=12, retard=3, jeu="validation"):
    """Liste native de dictionnaires ; aucune valeur future observée dans les entrées."""
    d = Path(dossier)
    p = json.loads((d / "parametres.json").read_text(encoding="utf-8"))
    if configuration not in p["configurations"] or fenetre not in [12, 24] or retard not in [2, 3, 4] or jeu not in ["train", "validation"]:
        raise ValueError("Configuration ou période hors contrat")
    base = pd.read_parquet(d / "historique_autorise.parquet").set_index(["atc3", "periode"])
    meta = pd.read_parquet(d / "metadonnees_train_validation.parquet")
    meta = meta.loc[meta.fenetre.eq(fenetre) & meta.retard_medicam.eq(retard) & meta.jeu.eq(jeu)].copy()
    cal = p["calendrier_futur"]
    cov = p["configurations"][configuration]
    disponibilites = pd.read_parquet(d / "disponibilite_medicam.parquet")
    dispo = disponibilites.loc[disponibilites.retard_mois.eq(retard)].set_index("periode").available_at_convention
    if jeu == "train":
        meta = meta.loc[meta.horizon.eq(6)].copy()
    groupes = meta.groupby(["origine_mois", "atc3"], sort=True)
    entrees, descriptifs = [], []
    for (origine, atc3), g in groupes:
        m = g.iloc[0]
        futur = 6 if jeu == "train" else int(g.horizon.max())
        dates = pd.date_range(end=origine, periods=fenetre, freq="MS")
        dates_futures = pd.date_range(origine + pd.offsets.MonthBegin(), periods=futur, freq="MS")
        serie = base.loc[atc3]
        contexte = serie.reindex(dates)
        suite = serie.reindex(dates_futures)
        y = contexte.nombre_boites.to_numpy(float).copy()
        accessible = dispo.reindex(dates).le(m.origine).to_numpy()
        y[~accessible] = np.nan
        if int((~accessible).sum()) != retard or not np.isfinite(y[:-retard]).all():
            raise ValueError("Contexte Medic’AM incohérent avec le scénario")
        past = {k: contexte[k].to_numpy(float).copy() for k in cov}
        if jeu == "train":
            etiquettes = suite.nombre_boites.to_numpy(float)
            if dates_futures.max() > pd.Timestamp(p["fin_cibles_train"]) or not np.isfinite(etiquettes).all():
                raise ValueError("Étiquette d'entraînement absente ou hors entraînement")
            if not dispo.reindex(dates_futures).le(pd.Timestamp(p["gel_train"])).all():
                raise ValueError("Étiquette non disponible au gel de l'entraînement")
            y = np.r_[y, etiquettes]
            for k in cov:
                past[k] = np.r_[past[k], suite[k].to_numpy(float) if k in cal else np.full(futur, np.nan)]
            future = {k: None for k in cal}
        else:
            future = {k: suite[k].to_numpy(float).copy() for k in cal}
        if any(not np.isfinite(suite[k].to_numpy(float)).all() for k in cal):
            raise ValueError("Calendrier futur incomplet")
        entrees.append({"target": y.astype(np.float32),
            "past_covariates": {k: v.astype(np.float32) for k, v in past.items()},
            "future_covariates": future})
        descriptifs.append({"atc3": atc3, "origine_mois": origine, "prediction_length": futur,
            "dernier_mois_medicam": m.dernier_mois_medicam, "n_mois_contexte": fenetre,
            "n_consommatons_accessibles": int(accessible.sum()), "horizons": sorted(g.horizon.unique().tolist())})
    return entrees, pd.DataFrame(descriptifs), meta


def preparer(root):
    """Exporter un paquet autonome ; les sources 09–15 restent en lecture seule."""
    from pharmasupply.pharmademand.notebook10 import charger_preparation10

    root = Path(root).resolve()
    prep = charger_preparation10(root)
    p = prep["parametres"].copy()
    meta = pd.read_parquet(prep["dossier"] / "metadonnees_fenetres.parquet")
    meta = meta.loc[meta.jeu.isin(["train", "validation"])].copy()
    p["fin_cibles_train"] = str(meta.loc[meta.jeu.eq("train"), "cible_mois"].max().date())
    p["fin_cibles_validation"] = str(meta.loc[meta.jeu.eq("validation"), "cible_mois"].max().date())
    d = root / "data/processed" / ("chronos16_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
    d.mkdir(parents=True)
    cov = list(dict.fromkeys(v for vs in p["configurations"].values() for v in vs))
    base = pd.read_parquet(prep["source09"] / "base_historique_commune.parquet",
        columns=["periode", "atc3", "nombre_boites"] + cov)
    base = base.loc[base.periode.le(pd.Timestamp(p["fin_cibles_validation"]))]
    base.to_parquet(d / "historique_autorise.parquet", index=False)
    meta.to_parquet(d / "metadonnees_train_validation.parquet", index=False)
    for source, nom in [("disponibilite_scenarios_medicam", "disponibilite_medicam"),
                         ("disponibilite_conventionnelle_externes", "disponibilite_externes")]:
        t = pd.read_parquet(prep["dossier"] / (source + ".parquet"))
        t = t.loc[t.periode.le(base.periode.max())]
        t.to_parquet(d / (nom + ".parquet"), index=False)
    dictionnaire = pd.read_parquet(prep["source09"] / "dictionnaire_variables.parquet")
    dictionnaire.loc[dictionnaire.variable.isin(["nombre_boites"] + cov)].to_parquet(d / "dictionnaire_variables.parquet", index=False)
    ecrire_json(d / "parametres.json", p)
    config = {"model_id": "autogluon/chronos-2-small", "model_revision": MODEL_REVISION,
        "chronos_commit": CODE_REVISION, "finetune_mode": "lora", "learning_rate": 1e-5,
        "num_steps": 200, "batch_size": 128, "seed": 42, "prediction_length": 6,
        "pilote": {"configuration": "essentielle", "retard_medicam": 3, "fenetres": [12, 24], "horizons": [1, 3, 6]},
        "lora_config": {"r": 8, "lora_alpha": 16, "revision": MODEL_REVISION,
            "target_modules": ["self_attention.q", "self_attention.v", "self_attention.k", "self_attention.o", "output_patch_embedding.output_layer"]},
        "quantiles": [.1, .5, .9], "cross_learning": False,
        "entrainement": "Fenêtres par origine de la cohorte H6 ; cible indisponible masquée dans le passé ; six étiquettes toutes dans l'entraînement",
        "reprise": "Checkpoints finaux réutilisés ; l'API fit ne reprend pas l'état optimiseur d'un entraînement interrompu"}
    ecrire_json(d / "configuration.json", config)
    sources = {"09": prep["source09"], "10": prep["dossier"]}
    for k, nom in [(11, "premiers_modeles"), (14, "architectures_mlp14"), (15, "optimisation_gru15")]:
        sources[str(k)] = root / json.loads((root / "data/metadata" / (nom + "_export_courant.json")).read_text(encoding="utf-8"))["dossier"]
    m14 = json.loads((sources["14"] / "manifeste.json").read_text(encoding="utf-8"))
    if m14["architecture_retenue"] != "M1":
        raise ValueError("La référence MLP doit être actualisée explicitement")
    naive = pd.read_parquet(sources["11"] / "previsions_validation.parquet").query("modele == 'Naïf saisonnier'").copy()
    naive["modele"] = MODELES[0]
    mlp = pd.read_parquet(sources["14"] / "previsions_validation.parquet").query("architecture == 'M1'").copy()
    mlp["modele"] = MODELES[1]
    gru = pd.read_parquet(sources["15"] / "previsions_validation.parquet").query("essai == 'B16' and seed == 42").copy()
    gru["modele"] = MODELES[2]
    cols = CLES + ["sample_id", "atc3", "origine_mois", "cible_mois", "observe_boites", "prediction_boites", "modele"]
    references = pd.concat([t[cols] for t in [naive, mlp, gru]], ignore_index=True)
    references.to_parquet(d / "references_validation.parquet", index=False)
    scores, classes = metriques(references)
    scores.to_parquet(d / "metriques_references.parquet", index=False)
    classes.to_parquet(d / "metriques_references_atc3.parquet", index=False)
    couverture = []
    for profil in p["configurations"]:
        for w in [12, 24]:
            for lag in [2, 3, 4]:
                for jeu in ["train", "validation"]:
                    inputs, desc, cohortes = construire_entrees(d, profil, w, lag, jeu)
                    couverture.append({"configuration": profil, "fenetre": w, "retard_medicam": lag, "jeu": jeu,
                        "fenetres_natives": len(inputs), "ATC3": desc.atc3.nunique(), "observations_cohorte": len(cohortes)})
    pd.DataFrame(couverture).to_parquet(d / "couverture_native.parquet", index=False)
    exemple, desc, _ = construire_entrees(d)
    ex = exemple[0]
    apercu = pd.DataFrame({"periode": pd.date_range(end=desc.iloc[0].origine_mois, periods=12, freq="MS"),
        "atc3": desc.iloc[0].atc3, "medicam_accessible": ex["target"], **ex["past_covariates"]})
    apercu.to_parquet(d / "exemple_contexte.parquet", index=False)
    shutil.copy2(Path(__file__), d / "native_chronos16.py")
    for nom in ["finetuner_chronos16_gpu.py", "requirements-chronos16.txt"]:
        shutil.copy2(root / "scripts" / nom, d / nom)
    preuves = {str(s.relative_to(root)).replace("\\", "/"): {f.name: empreinte(f) for f in s.glob("manifeste*.json")} for s in sources.values()}
    manifeste = {"statut": "pret_pour_gpu", "finetuning_execute": False, "zero_shot_execute": False,
        "gpu_local_accessible": False, "test_utilise": False, "scalers_modifies": False,
        "sources": preuves, "configuration": config,
        "limites": ["Seize séries sources, fenêtres dépendantes et chevauchantes", "Les deux adaptations utilisent la cohorte H6 commune et un budget fixe, sans labels de validation",
            "Entrées brutes en unités d'origine ; normalisation interne officielle de Chronos, sans changer les scalers GRU",
            "Chronos-2 est postérieur à la validation 2022–2023 : comparaison rétrospective, sans modèle disponible à ces origines historiques",
            "Disponibilités conventionnelles, sans vintages reconstitués", "Aucune comparaison Chronos possible avant exécution GPU"],
        "sources_officielles": ["https://github.com/amazon-science/chronos-forecasting", "https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-chronos.html", "https://huggingface.co/autogluon/chronos-2-small"],
        "fichiers": {f.name: empreinte(f) for f in d.iterdir() if f.is_file()}}
    ecrire_json(d / "manifeste.json", manifeste)
    archive = d / "paquet_colab.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in d.iterdir():
            if f.is_file() and f != archive:
                z.write(f, f.name)
    ecrire_json(root / "data/metadata/chronos16_export_courant.json", {"dossier": d.relative_to(root).as_posix()})
    return d
