"""Évaluation unique des checkpoints gelés, sans ajustement sur le test."""

import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pharmasupply.pharmademand.experiences_gru13 import CLES, ecrire_json
from pharmasupply.pharmademand.experiences_mlp14 import creer_mlp, vectoriser
from pharmasupply.pharmademand.lecture_chronos16 import charger_resultats
from pharmasupply.pharmademand.notebook10 import charger_preparation10
from pharmasupply.pharmademand.optimisation_gru15 import GRUOptimise
from pharmasupply.pharmademand.premiers_modeles import empreinte, retour_boites

MODELES = ["Naïve saisonnière", "MLP M1", "GRU B16", "Chronos LoRA"]


def dossier_reference(root, nom):
    return root / json.loads((root / "data/metadata" / (nom + "_export_courant.json")).read_text(encoding="utf-8"))["dossier"]


def figer_selection(root, sortie=None):
    """Consulter seulement la validation ; verrouiller les choix avant toute lecture du test."""
    root = Path(root).resolve()
    if sortie is None:
        sortie = root / "data/processed" / ("evaluation_finale17_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
    sortie = Path(sortie).resolve()
    sortie.mkdir(parents=True, exist_ok=True)
    fichier = sortie / "selection_gelee.json"
    if fichier.exists():
        return sortie, json.loads(fichier.read_text(encoding="utf-8"))
    prep = charger_preparation10(root)
    d14, d15, d16 = [dossier_reference(root, n) for n in ["architectures_mlp14", "optimisation_gru15", "chronos16"]]
    m14 = json.loads((d14 / "manifeste.json").read_text(encoding="utf-8"))
    m15 = json.loads((d15 / "manifeste.json").read_text(encoding="utf-8"))
    if m14["architecture_retenue"] != "M1" or m15["reglage_confirme_graines"] != "B16":
        raise ValueError("Les modèles retenus sur la validation ont changé")
    validation = charger_resultats(d16)["scores"]
    validation = validation.loc[validation.modele.isin(MODELES)].copy()
    index14, index15 = pd.read_parquet(d14 / "index_essais.parquet"), pd.read_parquet(d15 / "index_essais.parquet")
    choisis = []
    for modele in MODELES:
        for h in [1, 3, 6]:
            v = validation.loc[validation.modele.eq(modele) & validation.horizon.eq(h)].sort_values(["WAPE", "fenetre"]).iloc[0]
            w = int(v.fenetre)
            case = {"configuration": "essentielle", "fenetre": w, "horizon": h, "retard_medicam": 3}
            case.update(modele=modele, WAPE_validation=float(v.WAPE), MAE_validation=float(v.MAE),
                        RMSE_validation=float(v.RMSE), MSE_validation=float(v.MSE))
            if modele == "MLP M1":
                ligne = index14.loc[index14.architecture.eq("M1") & (index14[CLES] == pd.Series({k: case[k] for k in CLES})).all(axis=1)].iloc[0]
                poids = Path(ligne.modele_original)
                case["checkpoint"] = poids.relative_to(root).as_posix()
                case["sha256_checkpoint"] = empreinte(poids)
            elif modele == "GRU B16":
                ligne = index15.loc[index15.essai.eq("B16") & index15.seed.eq(42) & (index15[CLES] == pd.Series({k: case[k] for k in CLES})).all(axis=1)].iloc[0]
                poids = Path(ligne.dossier) / "modele.pt"
                fiche = json.loads((poids.parent / "termine.json").read_text(encoding="utf-8"))
                if empreinte(poids) != fiche["fichiers"]["modele.pt"]:
                    raise ValueError("Checkpoint GRU altéré")
                case.update(checkpoint=poids.relative_to(root).as_posix(), sha256_checkpoint=empreinte(poids), spec=fiche["spec"])
            elif modele == "Chronos LoRA":
                poids = d16 / "execution_gpu" / f"fenetre_{w}/adaptation/adapter"
                case["checkpoint"] = poids.relative_to(root).as_posix()
                case["fichiers_checkpoint"] = {f.name: empreinte(f) for f in poids.iterdir() if f.is_file()}
            choisis.append(case)
    politique = {str(h): min([c for c in choisis if c["horizon"] == h], key=lambda c: c["WAPE_validation"])["modele"] for h in [1, 3, 6]}
    fichiers = [prep["dossier"] / n for n in ["pretraitements.joblib", "schema_tenseurs.json", "index_sequences.parquet", "metadonnees_fenetres.parquet", "parametres_preparation.json"]]
    fichiers.append(prep["source09"] / "base_historique_commune.parquet")
    for c in choisis:
        if "sha256_checkpoint" in c:
            fichiers.append(root / c["checkpoint"])
    selection = {"fige_le_utc": pd.Timestamp.now(tz="UTC").isoformat(), "source10": prep["dossier"].relative_to(root).as_posix(),
        "source09": prep["source09"].relative_to(root).as_posix(), "source16": d16.relative_to(root).as_posix(),
        "regle": "Candidats M1/B16/LoRA déjà retenus ; fenêtre au plus faible WAPE de validation du notebook 16, égalité vers 12 mois ; socle essentiel et retard3",
        "graine": 42, "choix": choisis, "routage_validation": politique,
        "chronos_condition": "Comparatif inclus seulement si checkpoint chargé et inférence CPU reproduite avant ouverture du test ; aucun fine-tuning",
        "controle_integration": "Routage figé sur validation ; le classement du test est descriptif, sans nouveau choix de fenêtre ni réglage",
        "regle_acceptation": "Pour chaque horizon, confirmer le modèle proposé par la validation seulement si son WAPE de test est inférieur à la naïve ; sinon repli naïf, sans substitution vers un autre candidat choisie après le test",
        "entrees_sha256": {f.relative_to(root).as_posix(): empreinte(f) for f in fichiers},
        "sources_validation_sha256": {f.relative_to(root).as_posix(): empreinte(f) for f in [d14 / "manifeste.json", d15 / "manifeste.json", d16 / "execution_gpu/comparaisons.parquet"]}}
    ecrire_json(fichier, selection)
    ecrire_json(root / "data/metadata/evaluation17_en_cours.json", {"dossier": sortie.relative_to(root).as_posix()})
    return sortie, selection


def verifier_selection(root, selection):
    for f, sha in selection["entrees_sha256"].items():
        if empreinte(root / f) != sha:
            raise ValueError("Entrée gelée modifiée : " + f)
    for c in selection["choix"]:
        for f, sha in c.get("fichiers_checkpoint", {}).items():
            if empreinte(root / c["checkpoint"] / f) != sha:
                raise ValueError("Adaptateur modifié")


def charger_test(root, selection, cas):
    dossier = root / selection["source10"]
    index = pd.read_parquet(dossier / "index_sequences.parquet")
    t = index.loc[index.jeu.eq("test") & (index[CLES] == pd.Series({k: cas[k] for k in CLES})).all(axis=1)]
    if len(t) != 1:
        raise ValueError("Un seul lot test est attendu")
    fichier = dossier / t.iloc[0].fichier
    lot = torch.load(fichier, map_location="cpu", weights_only=True)
    meta = pd.read_parquet(dossier / "metadonnees_fenetres.parquet").set_index("sample_id").loc[lot["sample_id"].numpy()].reset_index()
    schema = json.loads((dossier / "schema_tenseurs.json").read_text(encoding="utf-8"))[cas["configuration"]]
    n, lag, h = len(schema["valeurs"]), cas["retard_medicam"], cas["horizon"]
    manque = lot["mask_missing_original"] | lot["mask_unavailable"]
    if not meta.jeu.eq("test").all() or not meta.cible_mois.between("2023-09-01", "2026-07-01").all():
        raise ValueError("Période de test incohérente")
    if not lot["mask_unavailable"][:, -lag:, 0].all() or lot["mask_unavailable"][:, :-lag, 0].any():
        raise ValueError("Le retard Medic’AM n'est pas respecté")
    if not torch.equal(lot["X"][:, :, n:], manque.float()) or lot["X"][:, :, :n][manque].ne(0).any():
        raise ValueError("Masques ou codage des absences incohérents")
    if lot["mask_imputed_observation"].any() or lot["mask_future_calendar"].any():
        raise ValueError("Imputation d'observation ou calendrier futur indisponible")
    if not lot["horizon_from_last_observed"].eq(h + lag).all():
        raise ValueError("Distance effective incorrecte")
    attendu = meta.origine_mois + pd.DateOffset(months=h)
    if not attendu.equals(meta.cible_mois) or not meta.dernier_mois_medicam.eq(meta.origine_mois - pd.DateOffset(months=lag)).all():
        raise ValueError("Décalage temporel incorrect")
    if not meta.available_at_cible_scenario.le(pd.Timestamp.now(tz="UTC")).all():
        raise ValueError("Étiquettes non encore disponibles pour l'évaluation")
    return lot, meta, {"fichier": fichier.relative_to(root).as_posix(), "sha256": empreinte(fichier),
        "observations": len(meta), "ATC3": meta.atc3.nunique(), "debut": str(meta.cible_mois.min().date()),
        "fin": str(meta.cible_mois.max().date()), "retard_verifie": lag, "distance_effective": h + lag}


def table_previsions(meta, lot, cas, predit, pretraitements):
    t = meta.copy()
    t["observe_boites"] = lot["y_boites"].numpy().ravel()
    t["prediction_boites"], t["prediction_brute_boites"] = retour_boites(predit, lot["atc3_id"].numpy(), pretraitements)
    t["modele"], t["configuration"] = cas["modele"], cas["configuration"]
    t["cohorte_id"] = t.horizon.astype(str) + "_" + t.cible_mois.dt.strftime("%Y-%m") + "_" + t.atc3
    return t


def predire_natif(root, selection, cas, lot, meta, prep, volumes):
    if cas["modele"] == "Naïve saisonnière":
        reference = meta.cible_mois - pd.DateOffset(years=1)
        if not reference.le(meta.dernier_mois_medicam).all():
            raise ValueError("La naïve utilise une consommation indisponible")
        pred = volumes.reindex(pd.MultiIndex.from_arrays([reference, meta.atc3])).to_numpy(float)
        if not np.isfinite(pred).all():
            raise ValueError("Référence saisonnière manquante")
        t = meta.copy()
        t["observe_boites"] = lot["y_boites"].numpy().ravel()
        t["prediction_boites"], t["prediction_brute_boites"] = pred, pred
        t["modele"], t["configuration"] = cas["modele"], cas["configuration"]
        t["cohorte_id"] = t.horizon.astype(str) + "_" + t.cible_mois.dt.strftime("%Y-%m") + "_" + t.atc3
        t["mois_reference_naive"] = reference
        t["available_at_reference_naive"] = (reference + pd.offsets.MonthBegin(cas["retard_medicam"] + 1)).dt.tz_localize("Europe/Paris").dt.tz_convert("UTC")
        if not t.available_at_reference_naive.le(t.origine).all():
            raise ValueError("Publication conventionnelle de la naïve postérieure à l'origine")
        return t
    poids = torch.load(root / cas["checkpoint"], map_location="cpu", weights_only=True)
    if cas["modele"] == "MLP M1":
        torch.set_num_threads(2)
        modele = creer_mlp(poids["entrees"], "M1").eval()
        modele.load_state_dict(poids["state_dict"])
        with torch.inference_mode():
            prediction = modele(vectoriser(lot)).numpy().ravel()
    else:
        torch.set_num_threads(1)
        if poids["spec"] != cas["spec"] or cas["spec"]["residuel"] or cas["spec"]["embedding"] or cas["spec"]["familles"] != "complet":
            raise ValueError("Le checkpoint n'est pas le G3DR B16 retenu")
        modele = GRUOptimise(poids["entrees"], poids["spec"]).eval()
        modele.load_state_dict(poids["state_dict"])
        horizons = torch.column_stack([lot["horizon"], lot["horizon_from_last_observed"]]).float()
        with torch.inference_mode():
            prediction = torch.cat([modele(lot["X"][i:i+16], lot["future_calendar"][i:i+16],
                lot["atc3_id"][i:i+16], horizons[i:i+16]) for i in range(0, len(meta), 16)]).numpy().ravel()
    return table_previsions(meta, lot, cas, prediction, prep["pretraitements"])


def entrees_chronos(base, lots, metas, calendrier, covariables):
    """Entrées natives brutes ; les masques du lot 10 restent la référence."""
    meta = pd.concat(metas, ignore_index=True)
    par_cible = base.set_index(["atc3", "periode"])
    entrees, descriptions = [], []
    for (origine, atc3), groupe in meta.groupby(["origine_mois", "atc3"], sort=True):
        r = groupe.iloc[0]
        h = int(r.horizon)
        lot, md = lots[h]
        position = int(md.index[md.sample_id.eq(r.sample_id)][0])
        w = int(r.fenetre)
        dates = pd.date_range(end=origine, periods=w, freq="MS")
        n_futur = int(groupe.horizon.max())
        dates_futures = pd.date_range(origine + pd.offsets.MonthBegin(), periods=n_futur, freq="MS")
        serie = par_cible.loc[atc3]
        contexte = serie.reindex(dates)
        masque = (lot["mask_missing_original"][position] | lot["mask_unavailable"][position]).numpy()
        y = contexte.nombre_boites.to_numpy(float).copy()
        y[masque[:, 0]] = np.nan
        past = {}
        for j, k in enumerate(covariables, start=1):
            v = contexte[k].to_numpy(float).copy()
            v[masque[:, j]] = np.nan
            past[k] = v.astype(np.float32)
        futur = {k: serie.reindex(dates_futures)[k].to_numpy(np.float32) for k in calendrier}
        if set(futur) != set(calendrier) or any(not np.isfinite(v).all() for v in futur.values()):
            raise ValueError("Calendrier futur invalide")
        if not np.isnan(y[-3:]).all():
            raise ValueError("Consommations récentes non masquées")
        entrees.append({"target": y.astype(np.float32), "past_covariates": past, "future_covariates": futur})
        descriptions.append({"origine_mois": origine, "atc3": atc3, "prediction_length": n_futur})
    return entrees, pd.DataFrame(descriptions), meta


def charger_chronos(root, selection):
    """Charger l'adaptateur sans entraînement, puis reproduire un exemple de validation."""
    from chronos import Chronos2Pipeline

    from pharmasupply.pharmademand.chronos16 import construire_entrees

    choix = [c for c in selection["choix"] if c["modele"] == "Chronos LoRA"]
    if len({c["checkpoint"] for c in choix}) != 1:
        raise ValueError("Ce pilote exige un adaptateur commun aux horizons")
    torch.set_num_threads(2)
    modele = Chronos2Pipeline.from_pretrained(root / choix[0]["checkpoint"], device_map="cpu")
    modele.model.eval()
    exemples, descriptifs, _ = construire_entrees(root / selection["source16"], fenetre=choix[0]["fenetre"])
    x = exemples[:1]
    n = int(descriptifs.iloc[0].prediction_length)
    q, _ = modele.predict_quantiles(x, prediction_length=n, quantile_levels=[.5], context_length=choix[0]["fenetre"], cross_learning=False)
    ancien = pd.read_parquet(root / selection["source16"] / "execution_gpu/previsions_validation.parquet")
    d = descriptifs.iloc[0]
    ref = ancien.loc[ancien.modele.eq("Chronos LoRA") & ancien.fenetre.eq(choix[0]["fenetre"]) & ancien.atc3.eq(d.atc3) & ancien.origine_mois.eq(d.origine_mois)]
    observe = q[0][0, ref.horizon.to_numpy(int) - 1, 0].numpy()
    if not np.allclose(observe, ref.prediction_brute_boites, rtol=2e-4, atol=1):
        raise ValueError("L'inférence CPU ne reproduit pas le checkpoint Colab")
    return modele


def mesurer(t):
    e = t.observe_boites.to_numpy(float) - t.prediction_boites.to_numpy(float)
    return pd.Series({"WAPE": 100 * np.abs(e).sum() / t.observe_boites.sum(),
        "MAE": np.abs(e).mean(), "MSE": np.square(e).mean(), "RMSE": np.sqrt(np.square(e).mean()), "observations": len(t)})


def executer(root, sortie):
    root, sortie = Path(root).resolve(), Path(sortie).resolve()
    selection = json.loads((sortie / "selection_gelee.json").read_text(encoding="utf-8"))
    verifier_selection(root, selection)
    empreinte_selection = empreinte(sortie / "selection_gelee.json")
    if (sortie / "manifeste.json").exists():
        m = json.loads((sortie / "manifeste.json").read_text(encoding="utf-8"))
        if m["selection_sha256"] == empreinte_selection and all(empreinte(sortie / f) == h for f, h in m["fichiers"].items()):
            return sortie
        raise ValueError("Les résultats terminés sont incompatibles")
    # La disponibilité de Chronos est déterminée avant toute lecture de valeurs du test.
    debut = time.perf_counter()
    try:
        chronos = charger_chronos(root, selection)
        statut_chronos = {"inclus": True, "raison": "Checkpoint Colab rechargé ; exemple de validation reproduit sur CPU"}
    except (ImportError, OSError, ValueError, RuntimeError) as e:
        chronos = None
        statut_chronos = {"inclus": False, "raison": str(e)}
    ecrire_json(sortie / "statut_chronos.json", statut_chronos)
    print("Chronos : " + ("inférence CPU disponible" if chronos else "non inclus : " + statut_chronos["raison"][:150]), flush=True)
    prep = charger_preparation10(root)
    base = pd.read_parquet(root / selection["source09"] / "base_historique_commune.parquet")
    volumes = base.set_index(["periode", "atc3"]).nombre_boites
    resultats, controles = [], []
    for cas in selection["choix"]:
        if cas["modele"] == "Chronos LoRA":
            continue
        lot, meta, controle = charger_test(root, selection, cas)
        t = predire_natif(root, selection, cas, lot, meta, prep, volumes)
        t.to_parquet(sortie / ("test_" + cas["modele"].replace(" ", "_") + f"_h{cas['horizon']}.parquet"), index=False)
        resultats.append(t)
        controles.append(controle | {"modele": cas["modele"], "horizon": cas["horizon"], "fenetre": cas["fenetre"]})
        print(f"{cas['modele']} H{cas['horizon']} : {len(t)} prévisions", flush=True)
    if chronos is not None:
        choix = [c for c in selection["choix"] if c["modele"] == "Chronos LoRA"]
        lots, metas = {}, []
        for cas in choix:
            lot, meta, controle = charger_test(root, selection, cas)
            meta["observe_boites"] = lot["y_boites"].numpy().ravel()
            lots[cas["horizon"]] = (lot, meta)
            metas.append(meta)
            controles.append(controle | {"modele": cas["modele"], "horizon": cas["horizon"], "fenetre": cas["fenetre"]})
        entrees, desc, meta = entrees_chronos(base, lots, metas, prep["parametres"]["calendrier_futur"], prep["parametres"]["configurations"]["essentielle"])
        torch.set_num_threads(2)
        sorties = []
        for origine, g in desc.groupby("origine_mois", sort=True):
            indices = g.index.tolist()
            n = int(g.prediction_length.iloc[0])
            q, _ = chronos.predict_quantiles([entrees[i] for i in indices], prediction_length=n,
                quantile_levels=[.1, .5, .9], context_length=choix[0]["fenetre"], batch_size=128, cross_learning=False)
            for i, r in enumerate(g.itertuples()):
                t = meta.loc[meta.origine_mois.eq(origine) & meta.atc3.eq(r.atc3)].copy()
                z = q[i][0].numpy()
                for j, nom in enumerate(["q10", "q50", "q90"]):
                    t[nom + "_brut"] = z[t.horizon.to_numpy(int) - 1, j]
                    t[nom] = np.maximum(t[nom + "_brut"], 0)
                t["prediction_boites"], t["prediction_brute_boites"] = t.q50, t.q50_brut
                t["modele"], t["configuration"] = "Chronos LoRA", "essentielle"
                t["cohorte_id"] = t.horizon.astype(str) + "_" + t.cible_mois.dt.strftime("%Y-%m") + "_" + t.atc3
                sorties.append(t)
        resultat_chronos = pd.concat(sorties, ignore_index=True)
        resultat_chronos.to_parquet(sortie / "test_Chronos_LoRA.parquet", index=False)
        resultats.append(resultat_chronos)
        print("Chronos LoRA : prévisions terminées", flush=True)
    predictions = pd.concat(resultats, ignore_index=True)
    # Alignement par classe et mois cible ; sample_id peut différer entre fenêtres 12/24.
    modele_ref = predictions.loc[predictions.modele.eq("Naïve saisonnière")].set_index("cohorte_id").sort_index()
    for nom, groupe in predictions.groupby("modele"):
        g = groupe.set_index("cohorte_id").sort_index()
        if not g.index.is_unique or not g.index.equals(modele_ref.index) or not np.array_equal(g.observe_boites, modele_ref.observe_boites):
            raise ValueError("Cohortes de test non identiques pour " + nom)
    globales = predictions.groupby(["horizon", "modele"]).apply(mesurer).reset_index()
    classes = predictions.groupby(["horizon", "modele", "atc3"]).apply(mesurer).reset_index()
    macro = classes.groupby(["horizon", "modele"]).WAPE.mean().rename("WAPE_moyen_classes").reset_index()
    globales = globales.merge(macro, on=["horizon", "modele"])
    choix = pd.DataFrame(selection["choix"])[["horizon", "modele", "fenetre", "WAPE_validation", "MAE_validation", "RMSE_validation", "MSE_validation"]]
    comparaison = globales.merge(choix, on=["horizon", "modele"], validate="one_to_one")
    comparaison["ecart_WAPE_test_validation"] = comparaison.WAPE - comparaison.WAPE_validation
    integration = []
    for h in [1, 3, 6]:
        nom = selection["routage_validation"][str(h)]
        t = globales.loc[globales.horizon.eq(h)].set_index("modele")
        confirme = nom in t.index and t.loc[nom, "WAPE"] < t.loc["Naïve saisonnière", "WAPE"]
        integration.append({"horizon": h, "modele_propose_validation": nom, "confirme_face_naive": bool(confirme),
            "modele_recommande": nom if confirme else "Naïve saisonnière", "meilleur_test_descriptif": t.WAPE.idxmin()})
    ecrire_json(sortie / "integration_proposee.json", integration)
    tables = {"previsions_test": predictions, "metriques_test": globales, "metriques_atc3": classes,
        "comparaison_validation_test": comparaison, "controles_temporels": pd.DataFrame(controles)}
    for nom, t in tables.items():
        t.to_parquet(sortie / (nom + ".parquet"), index=False)
        if nom != "previsions_test":
            t.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    verifier_selection(root, selection)
    m = {"statut": "termine", "selection_sha256": empreinte_selection, "modeles": sorted(predictions.modele.unique().tolist()),
        "chronos": statut_chronos, "entrainement_execute": False, "scalers_reajustes": False,
        "optimisation_executee": False, "nouveau_backtesting": False, "routage_validation": selection["routage_validation"],
        "secondes": time.perf_counter() - debut,
        "versions": {n: importlib.metadata.version(n) for n in ["torch", "numpy", "pandas", "scikit-learn"]},
        "module_sha256": empreinte(Path(__file__)),
        "limites": ["Test rétrospectif déjà observé en EDA, sans garantie d'indépendance prospective", "Disponibilités conventionnelles et absence de vintages officiels",
                    "Poids entraînés jusqu'en 2021, sans actualisation sur validation ou test", "Chronos préentraîné postérieurement aux premières origines du test, corpus préentraînement non audité pour Medic’AM",
                    "Fenêtres choisies sur validation et gelées ; les gagnants du test ne modifient pas automatiquement le routage"],
        "fichiers": {p.name: empreinte(p) for p in sortie.iterdir() if p.is_file() and p.name != "manifeste.json"}}
    ecrire_json(sortie / "manifeste.json", m)
    ecrire_json(root / "data/metadata/evaluation17_export_courant.json", {"dossier": sortie.relative_to(root).as_posix()})
    return sortie
