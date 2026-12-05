"""Comparaison progressive de MLP, avec reprise et références inchangées."""

import copy
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from pharmasupply.pharmademand.experiences_gru13 import (
    CLES,
    contexte,
    donnees_cas,
    ecrire_json,
    mesures,
)
from pharmasupply.pharmademand.premiers_modeles import empreinte, retour_boites

ARCHITECTURES = {"M1": [64, 32], "M2": [64, 64, 32],
                 "M3": [64, 64, 32, 16], "M4": [64, 64, 32]}
REGLAGES = {"graine": 42, "batch_size": 128, "epochs_max": 60, "patience": 8,
            "learning_rate": .001, "loss": "MSELoss", "threads_cpu": 2}


def vectoriser(lot):
    historique = lot["X"].flatten(start_dim=1)
    classes = nn.functional.one_hot(lot["atc3_id"], num_classes=16).float()
    horizons = torch.column_stack([lot["horizon"], lot["horizon_from_last_observed"]]).float()
    return torch.cat([historique, lot["future_calendar"], classes, horizons], dim=1)


def creer_mlp(entrees, architecture):
    couches = []
    for i, taille in enumerate(ARCHITECTURES[architecture]):
        couches.extend([nn.Linear(entrees, taille), nn.ReLU()])
        if architecture == "M4" and i < len(ARCHITECTURES[architecture]) - 1:
            couches.append(nn.Dropout(.2))
        entrees = taille
    return nn.Sequential(*couches, nn.Linear(entrees, 1))


def entrainer(root, sortie, valeurs, architecture, signature):
    dossier = sortie / "essais" / ("_".join(map(str, valeurs)) + "_" + architecture)
    dossier.mkdir(parents=True, exist_ok=True)
    fiche = dossier / "termine.json"
    if fiche.exists():
        resultat = json.loads(fiche.read_text(encoding="utf-8"))
        if resultat["signature"] != signature:
            raise ValueError("Le protocole du cache a changé")
        for nom, h in resultat["fichiers"].items():
            if empreinte(dossier / nom) != h:
                raise ValueError("Cache altéré")
        return resultat
    donnees = donnees_cas(str(root), tuple(valeurs))
    xt, xv = vectoriser(donnees["train"]), vectoriser(donnees["validation"])
    yt, yv = donnees["train"]["y"], donnees["validation"]["y"]
    torch.manual_seed(42)
    modele = creer_mlp(xt.shape[1], architecture)
    optimiseur, perte = torch.optim.Adam(modele.parameters(), lr=.001), nn.MSELoss()
    meilleur, attente, histoire = float("inf"), 0, []
    debut = time.perf_counter()
    for epoque in range(1, 61):
        modele.train()
        ordre = torch.randperm(len(xt))
        for indices in ordre.split(128):
            optimiseur.zero_grad()
            erreur = perte(modele(xt[indices]), yt[indices])
            erreur.backward()
            optimiseur.step()
        modele.eval()
        with torch.no_grad():
            train_mse = float(perte(modele(xt), yt))
            val_mse = float(perte(modele(xv), yv))
        histoire.append({"epoque": epoque, "train_mse": train_mse, "val_mse": val_mse})
        if val_mse < meilleur:
            meilleur, attente, poids = val_mse, 0, copy.deepcopy(modele.state_dict())
        else:
            attente += 1
        if attente >= 8:
            break
    modele.load_state_dict(poids)
    modele.eval()
    secondes = time.perf_counter() - debut
    with torch.no_grad():
        prediction = modele(xv).numpy().ravel()
    table = donnees["meta_validation"].copy()
    table["observe_boites"] = donnees["validation"]["y_boites"].numpy().ravel()
    table["prediction_boites"], table["prediction_brute_boites"] = retour_boites(
        prediction, table.atc3_id.to_numpy(), contexte(str(root))[0]["pretraitements"])
    table["architecture"], table["configuration"] = architecture, valeurs[0]
    table.to_parquet(dossier / "previsions.parquet", index=False)
    pd.DataFrame(histoire).to_parquet(dossier / "apprentissage.parquet", index=False)
    torch.save({"state_dict": modele.state_dict(), "architecture": architecture,
                "entrees": int(xt.shape[1]), "seed": 42}, dossier / "modele.pt")
    resultat = dict(zip(CLES, valeurs)) | mesures(table).to_dict() | {
        "WAPE_moyen_classes": float(table.groupby("atc3").apply(mesures).WAPE.mean()),
        "architecture": architecture, "reutilise": False, "signature": signature,
        "secondes": secondes, "parametres": sum(p.numel() for p in modele.parameters()),
        "val_mse": meilleur, "epoque_retenue": int(pd.DataFrame(histoire).val_mse.idxmin()) + 1,
        "epochs_effectuees": len(histoire), "dossier": str(dossier),
        "fichiers_entree": donnees["fichiers"],
        "fichiers": {n: empreinte(dossier / n) for n in ["previsions.parquet", "modele.pt", "apprentissage.parquet"]}}
    ecrire_json(fiche, resultat)
    print(f"{architecture} {'/'.join(map(str, valeurs))} {secondes:.1f}s WAPE={resultat['WAPE']:.2f} terminé", flush=True)
    return resultat


def reutiliser_m1(root, source11):
    manifeste = json.loads((source11 / "manifeste_modeles.json").read_text(encoding="utf-8"))
    for k, v in REGLAGES.items():
        if manifeste["reglages"][k] != v:
            raise ValueError("Le MLP initial utilise un autre protocole")
    metriques = pd.read_parquet(source11 / "metriques_globales.parquet").query("modele == 'MLP'")
    resultats = []
    for ancien in manifeste["cas"]:
        valeurs = tuple(ancien[k] for k in CLES)
        if ancien["fichiers_entree"] != donnees_cas(str(root), valeurs)["fichiers"]:
            raise ValueError("Les entrées du MLP initial ont changé")
        ligne = metriques.loc[(metriques[CLES] == pd.Series(dict(zip(CLES, valeurs)))).all(axis=1)].iloc[0]
        resultat = dict(zip(CLES, valeurs)) | {k: float(ligne[k]) for k in ["MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]}
        resultat.update(architecture="M1", reutilise=True, secondes=None,
            parametres=sum(p.numel() for p in creer_mlp(ancien["entrees"], "M1").parameters()),
            val_mse=ancien["meilleure_val_mse"], epoque_retenue=ancien["meilleure_epoque"],
            epochs_effectuees=ancien["epochs_effectuees"], modele_original=str(source11 / ancien["mlp"]),
            cas_id_original=ancien["cas_id"], dossier=None)
        resultats.append(resultat)
    return resultats


def selectionner(resultats):
    t = pd.DataFrame(resultats).query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3").copy()
    base = t.query("architecture == 'M1'").set_index("horizon")
    t["ratio_global"] = t.WAPE / t.horizon.map(base.WAPE)
    t["ratio_classes"] = t.WAPE_moyen_classes / t.horizon.map(base.WAPE_moyen_classes)
    t["rang"] = (t.groupby("horizon").WAPE.rank() + t.groupby("horizon").WAPE_moyen_classes.rank()) / 2
    resume = t.groupby("architecture").agg(score=("rang", "mean"),
        gains_globaux=("ratio_global", lambda s: int((s < 1).sum())),
        gains_classes=("ratio_classes", lambda s: int((s < 1).sum())),
        ratio_global=("ratio_global", "mean"), ratio_classes=("ratio_classes", "mean"),
        parametres=("parametres", "first")).reset_index()
    admissibles = resume.query("architecture != 'M1' and gains_globaux >= 2 and gains_classes >= 2 and ratio_global < 1 and ratio_classes < 1")
    retenue = "M1" if admissibles.empty else admissibles.sort_values(["score", "parametres"]).iloc[0].architecture
    return retenue, resume


def lancer(root, sortie=None):
    root = Path(root).resolve()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    source10 = contexte(str(root))[0]["dossier"]
    source11 = root / json.loads((root / "data/metadata/premiers_modeles_export_courant.json").read_text(encoding="utf-8"))["dossier"]
    source13 = root / json.loads((root / "data/metadata/architectures_gru13_export_courant.json").read_text(encoding="utf-8"))["dossier"]
    protocole = {"reglages": REGLAGES, "architectures": ARCHITECTURES,
                 "sources": {str(p): empreinte(p) for p in [source10 / "manifeste_preparation.json", source11 / "manifeste_modeles.json", source13 / "manifeste.json"]},
                 "code_sha256": empreinte(Path(__file__))}
    signature = hashlib.sha256(json.dumps(protocole, sort_keys=True).encode()).hexdigest()
    sortie = Path(sortie) if sortie else root / "data/processed" / ("architectures_mlp_14_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
    sortie.mkdir(parents=True, exist_ok=True)
    if (sortie / "protocole.json").exists() and json.loads((sortie / "protocole.json").read_text(encoding="utf-8")) != protocole:
        raise ValueError("Ce dossier correspond à un autre protocole")
    ecrire_json(sortie / "protocole.json", protocole)
    ecrire_json(root / "data/metadata/architectures_mlp14_en_cours.json", {"dossier": str(sortie)})
    resultats = reutiliser_m1(root, source11)
    for h in [1, 3, 6]:
        for a in ["M2", "M3", "M4"]:
            resultats.append(entrainer(root, sortie, ("essentielle", 12, h, 3), a, signature))
    retenue, classement = selectionner(resultats)
    print("PHASE 1 terminée ; architecture retenue : " + retenue, flush=True)
    if retenue != "M1":
        for r in resultats[:36]:
            valeurs = tuple(r[c] for c in CLES)
            if valeurs[0] == "essentielle" and valeurs[1] == 12 and valeurs[3] == 3:
                continue
            resultats.append(entrainer(root, sortie, valeurs, retenue, signature))
    return finaliser(root, sortie, source11, source13, resultats, retenue, classement, protocole)


def finaliser(root, sortie, source11, source13, resultats, retenue, classement, protocole):
    index = pd.DataFrame([{k: v for k, v in r.items() if k not in ["fichiers", "fichiers_entree"]} for r in resultats])
    anciennes = pd.read_parquet(source11 / "previsions_validation.parquet").query("modele == 'MLP'")
    frames = []
    for r in resultats:
        t = (anciennes.loc[anciennes.cas_id.eq(r["cas_id_original"])].copy() if r["reutilise"]
             else pd.read_parquet(Path(r["dossier"]) / "previsions.parquet"))
        t["architecture"] = r["architecture"]
        frames.append(t)
    predictions = pd.concat(frames, ignore_index=True)
    classes = predictions.groupby(CLES + ["architecture", "atc3"]).apply(mesures).reset_index()
    references = pd.read_parquet(source13 / "index_essais.parquet").query("seed == 42 and architecture in ['G3DR', 'C3G']")
    references = references[CLES + ["architecture", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]]
    naive = pd.read_parquet(source11 / "metriques_globales.parquet").query("modele == 'Naïf saisonnier'").rename(columns={"modele": "architecture"})
    colonnes = CLES + ["architecture", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]
    comparaison = pd.concat([index[colonnes], references, naive[colonnes]], ignore_index=True)
    tables = {"index_essais": index, "selection_phase1": classement, "previsions_validation": predictions,
              "metriques_par_atc3": classes, "comparaisons": comparaison}
    for nom, table in tables.items():
        table.to_parquet(sortie / (nom + ".parquet"), index=False)
        if nom != "previsions_validation":
            table.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    manifeste = {"architecture_retenue": retenue, "nouveaux_entrainements": int((~index.reutilise).sum()),
        "references_reutilisees": 36, "test_utilise": False, "reglages": REGLAGES,
        "architectures": ARCHITECTURES, "protocole": protocole,
        "selection": "Au moins 2 gains sur 3 horizons pour WAPE global et macro, ratios moyens < 1 ; rang équilibré puis complexité",
        "limites": ["Validation de sélection courte, une seule graine", "M4 combine profondeur et dropout ; comparaison isolée du dropout face à M2",
                    "Gains conditionnels aux périodes et configurations ; aucune évaluation indépendante"],
        "fichiers": {p.name: empreinte(p) for p in sortie.glob("*.parquet")}}
    ecrire_json(sortie / "manifeste.json", manifeste)
    ecrire_json(root / "data/metadata/architectures_mlp14_export_courant.json", {"dossier": str(sortie.relative_to(root))})
    print("TERMINÉ " + json.dumps({"architecture": retenue, "nouveaux": manifeste["nouveaux_entrainements"], "dossier": str(sortie)}), flush=True)
    return sortie
