"""Optimisation limitée de G3DR, avec références en lecture seule et reprise."""

import copy
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pharmasupply.pharmademand.experiences_gru13 import (
    CLES,
    ArchitectureGRU,
    contexte,
    donnees_cas,
    ecrire_json,
    mesures,
)
from pharmasupply.pharmademand.premiers_modeles import empreinte, retour_boites

BASE = {"lr": .001, "batch": 32, "loss": "MSE", "weight_decay": 0., "dropout": .2,
            "scheduler": False, "clipping": False, "residuel": False, "embedding": 0, "familles": "complet"}
VARIATIONS = {
    "P0": {}, "LR5": {"lr": .0005}, "LR1": {"lr": .0001},
    "B16": {"batch": 16}, "B64": {"batch": 64},
    "HUB": {"loss": "Huber"}, "L1": {"loss": "L1"},
    "WD4": {"weight_decay": .0001}, "WD3": {"weight_decay": .001},
    "D1": {"dropout": .1}, "D3": {"dropout": .3},
    "SCH": {"scheduler": True}, "CLIP": {"clipping": True},
}
PILOTE = [("essentielle", 12, h, 3) for h in [1, 3, 6]]
REGLAGES = {"epochs_max": 100, "patience": 10, "huber_delta": 1., "scheduler_factor": .5,
                "scheduler_patience": 3, "scheduler_min_lr": 1e-6, "clipping_max_norm": 1.,
                "threads_par_processus": 1, "processus_max": 2}


def lire_sources(root):
    noms = {10: "preparation_modeles", 11: "premiers_modeles", 12: "gru_base",
            13: "architectures_gru13", 14: "architectures_mlp14"}
    return {k: root / json.loads((root / "data/metadata" / (n + "_export_courant.json")).read_text(encoding="utf-8"))["dossier"]
            for k, n in noms.items()}


def colonnes(root, configuration, familles):
    fichier = contexte(str(root))[0]["dossier"] / "schema_tenseurs.json"
    schema = json.loads(fichier.read_text(encoding="utf-8"))[configuration]
    valeurs = schema["valeurs"]
    limites = {"medicam_calendrier": 6, "sentinelles": 8, "meteo": 9, "complet": len(valeurs)}
    retenues = valeurs[:limites[familles]]
    noms = retenues + ["manquant__" + v for v in retenues]
    return noms, [schema["X"].index(n) for n in noms]


def baseline_saisonniere(lot, meta):
    """Le mois cible moins 12 est présent, non masqué et connu à l'origine."""
    positions = lot["X"].shape[1] + lot["horizon"] - 13
    lignes = torch.arange(len(positions))
    mois = meta.cible_mois - pd.DateOffset(years=1)
    if (positions < 0).any() or lot["mask_unavailable"][lignes, positions, 0].any() or lot["mask_missing_original"][lignes, positions, 0].any():
        raise ValueError("La référence saisonnière n'est pas observable")
    if (mois > meta.dernier_mois_medicam).any():
        raise ValueError("La référence saisonnière dépasse la disponibilité Medic’AM")
    return lot["X"][lignes, positions, 0:1].clone()


class GRUOptimise(ArchitectureGRU):
    def __init__(self, entrees, spec):
        super().__init__(entrees, "G3DR")
        self.gru.dropout = spec["dropout"]
        self.embedding = nn.Embedding(16, spec["embedding"]) if spec["embedding"] else None
        if self.embedding is not None:
            self.sortie[0] = nn.Linear(64 + 5 + spec["embedding"] + 2, 32)

    def forward(self, sequence, calendrier, classes, horizons):
        representation, _ = self.gru(sequence)
        identifiants = self.embedding(classes) if self.embedding is not None else nn.functional.one_hot(classes, 16).float()
        return self.sortie(torch.cat([representation[:, -1], calendrier, identifiants, horizons], dim=1))


def charger_lots(root, valeurs, spec, seed):
    donnees = donnees_cas(str(root), tuple(valeurs))
    noms, indices = colonnes(root, valeurs[0], spec["familles"])
    lots = {}
    for jeu in ["train", "validation"]:
        lot = donnees[jeu]
        baseline = baseline_saisonniere(lot, donnees["meta_" + jeu]) if spec["residuel"] else torch.zeros_like(lot["y"])
        horizons = torch.column_stack([lot["horizon"], lot["horizon_from_last_observed"]]).float()
        dataset = TensorDataset(lot["X"][:, :, indices], lot["future_calendar"],
            lot["atc3_id"], horizons, lot["y"], baseline)
        lots[jeu] = DataLoader(dataset, batch_size=spec["batch"], shuffle=jeu == "train", num_workers=0,
            generator=torch.Generator().manual_seed(seed))
    return donnees, lots, noms


def predire(modele, lots):
    modele.eval()
    with torch.no_grad():
        return torch.cat([modele(*b[:4]) + b[5] for b in lots]).numpy().ravel()


def entrainer(root, sortie, valeurs, nom, spec, seed, signature):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dossier = Path(sortie) / "essais" / ("_".join(map(str, valeurs)) + f"_{nom}_s{seed}")
    dossier.mkdir(parents=True, exist_ok=True)
    fiche = dossier / "termine.json"
    if fiche.exists():
        r = json.loads(fiche.read_text(encoding="utf-8"))
        if r["signature"] != signature or r["spec"] != spec:
            raise ValueError("Le cache appartient à un autre protocole")
        for f, h in r["fichiers"].items():
            if empreinte(dossier / f) != h:
                raise ValueError("Cache altéré")
        return r
    donnees, lots, noms = charger_lots(root, valeurs, spec, seed)
    torch.manual_seed(seed)
    modele = GRUOptimise(len(noms), spec)
    perte = {"MSE": nn.MSELoss(), "Huber": nn.HuberLoss(delta=1.), "L1": nn.L1Loss()}[spec["loss"]]
    optimiseur = torch.optim.Adam(modele.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimiseur, factor=.5, patience=3, min_lr=1e-6)
                 if spec["scheduler"] else None)
    meilleur, attente, histoire = float("inf"), 0, []
    debut = time.perf_counter()
    for epoque in range(1, 101):
        modele.train()
        somme = 0.
        lr = optimiseur.param_groups[0]["lr"]
        for b in lots["train"]:
            optimiseur.zero_grad()
            erreur = perte(modele(*b[:4]) + b[5], b[4])
            if not torch.isfinite(erreur):
                raise ValueError("Perte non finie")
            erreur.backward()
            if spec["clipping"]:
                nn.utils.clip_grad_norm_(modele.parameters(), max_norm=1.)
            optimiseur.step()
            somme += float(erreur.detach()) * len(b[4])
        z = predire(modele, lots["validation"])
        yv = donnees["validation"]["y"].numpy().ravel()
        val_loss = float(perte(torch.from_numpy(z), torch.from_numpy(yv)))
        histoire.append({"epoque": epoque, "train_loss": somme / len(lots["train"].dataset),
                             "val_loss": val_loss, "val_mse": float(np.mean((z - yv) ** 2)), "lr": lr})
        if val_loss < meilleur:
            meilleur, attente, poids, meilleure_epoque = val_loss, 0, copy.deepcopy(modele.state_dict()), epoque
        else:
            attente += 1
        if scheduler is not None:
            scheduler.step(val_loss)
        if attente >= 10:
            break
    modele.load_state_dict(poids)
    prediction = predire(modele, lots["validation"])
    train_eval = DataLoader(lots["train"].dataset, batch_size=spec["batch"], shuffle=False)
    zt = predire(modele, train_eval)
    table = donnees["meta_validation"].copy()
    table["observe_boites"] = donnees["validation"]["y_boites"].numpy().ravel()
    table["prediction_boites"], table["prediction_brute_boites"] = retour_boites(
        prediction, table.atc3_id.to_numpy(), contexte(str(root))[0]["pretraitements"])
    if spec["residuel"]:
        b = baseline_saisonniere(donnees["validation"], table).numpy().ravel()
        table["baseline_boites"], _ = retour_boites(b, table.atc3_id.to_numpy(), contexte(str(root))[0]["pretraitements"])
        table["baseline_normalisee"], table["correction_normalisee"] = b, prediction - b
        table["correction_boites"] = table.prediction_brute_boites - table.baseline_boites
        table["mois_reference_saisonniere"] = table.cible_mois - pd.DateOffset(years=1)
    table["essai"], table["seed"], table["configuration"] = nom, seed, valeurs[0]
    table.to_parquet(dossier / "previsions.parquet", index=False)
    pd.DataFrame(histoire).to_parquet(dossier / "apprentissage.parquet", index=False)
    torch.save({"state_dict": modele.state_dict(), "entrees": len(noms), "spec": spec, "seed": seed,
                    "canaux": noms, "cible_residuelle": "z_final = z_naive + delta" if spec["residuel"] else None}, dossier / "modele.pt")
    r = dict(zip(CLES, valeurs)) | mesures(table).to_dict() | {
        "essai": nom, "seed": seed, "spec": spec, "reutilise": False, "signature": signature,
        "WAPE_moyen_classes": float(table.groupby("atc3").apply(mesures).WAPE.mean()),
        "val_mse": float(np.mean((prediction - yv) ** 2)), "val_loss": meilleur,
        "train_eval_mse": float(np.mean((zt - donnees["train"]["y"].numpy().ravel()) ** 2)),
        "secondes": time.perf_counter() - debut, "epochs_effectuees": len(histoire), "epoque_retenue": meilleure_epoque,
        "parametres": sum(p.numel() for p in modele.parameters()), "dossier": str(dossier),
        "fichiers_entree": donnees["fichiers"], "canaux": noms,
        "fichiers": {f: empreinte(dossier / f) for f in ["modele.pt", "previsions.parquet", "apprentissage.parquet"]}}
    ecrire_json(fiche, r)
    print(f"{nom} {'/'.join(map(str, valeurs))} s{seed} {r['secondes']:.0f}s WAPE={r['WAPE']:.2f} terminé", flush=True)
    return r


def tache(args):
    return entrainer(*args)


def phase(pool, root, sortie, cas, specifications, seeds, signature, existants):
    deja = {tuple(r[c] for c in CLES) + (r["essai"], r["seed"]) for r in existants}
    arguments = [(str(root), str(sortie), tuple(v), n, s, seed, signature)
                 for v in cas for n, s in specifications.items() for seed in seeds
                 if tuple(v) + (n, seed) not in deja]
    return existants + list(pool.map(tache, arguments, chunksize=1))


def selectionner(resultats, noms=None):
    t = pd.DataFrame(resultats)
    t = t.query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 and seed == 42").copy()
    if noms is not None:
        t = t.loc[t.essai.isin(noms)]
    b = t.loc[t.essai.eq("P0")].set_index("horizon")
    t["ratio_global"] = t.WAPE / t.horizon.map(b.WAPE)
    t["ratio_classes"] = t.WAPE_moyen_classes / t.horizon.map(b.WAPE_moyen_classes)
    t["rang"] = (t.groupby("horizon").WAPE.rank() + t.groupby("horizon").WAPE_moyen_classes.rank()) / 2
    s = t.groupby("essai").agg(score=("rang", "mean"), gains_globaux=("ratio_global", lambda s: int(s.lt(1).sum())),
        gains_classes=("ratio_classes", lambda s: int(s.lt(1).sum())), ratio_global=("ratio_global", "mean"),
        ratio_classes=("ratio_classes", "mean"), secondes=("secondes", "mean")).reset_index()
    adm = s.query("essai != 'P0' and gains_globaux >= 2 and gains_classes >= 2 and ratio_global < 1 and ratio_classes < 1")
    retenu = "P0" if adm.empty else adm.sort_values(["score", "ratio_global", "secondes"]).iloc[0].essai
    return retenu, s.sort_values("score")


def reutiliser(root, sources):
    m = json.loads((sources[13] / "manifeste.json").read_text(encoding="utf-8"))
    attendus = {"batch_size": 32, "epochs_max": 100, "patience": 10, "learning_rate": .001, "loss": "MSELoss", "optimiseur": "Adam"}
    if any(m["reglages"][k] != v for k, v in attendus.items()):
        raise ValueError("La référence G3DR utilise un autre protocole")
    t = pd.read_parquet(sources[13] / "index_essais.parquet").query("architecture == 'G3DR'")
    resultats = []
    for _, r in t.iterrows():
        fiche = json.loads((Path(r.dossier) / "termine.json").read_text(encoding="utf-8"))
        valeurs = tuple(r[c] for c in CLES)
        if fiche["fichiers_entree"] != donnees_cas(str(root), valeurs)["fichiers"]:
            raise ValueError("Les entrées de G3DR ont changé")
        for f, h in fiche["fichiers"].items():
            if empreinte(Path(r.dossier) / f) != h:
                raise ValueError("La référence G3DR a changé")
        resultats.append(fiche | {"essai": "P0", "spec": BASE, "reutilise": True})
    return resultats


def lancer(root, sortie=None):
    root = Path(root).resolve()
    sources = lire_sources(root)
    sortie = Path(sortie).resolve() if sortie else root / "data/processed" / ("optimisation_gru_15_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
    sortie.mkdir(parents=True, exist_ok=True)
    fichiers = {10: "manifeste_preparation.json", 11: "manifeste_modeles.json", 12: "manifeste_gru_base.json", 13: "manifeste.json", 14: "manifeste.json"}
    protocole = {"reglages": REGLAGES, "base": BASE, "variations": VARIATIONS,
        "sources": {str(k): {"dossier": str(p), "manifeste_sha256": empreinte(p / fichiers[k])} for k, p in sources.items()},
        "code_sha256": empreinte(Path(__file__)), "torch": str(torch.__version__),
        "selection": "Gains global et macro sur >=2 horizons et ratios moyens <1 ; rangs moyens puis ratio global et durée",
        "extensions": "Résiduel et embedding 4 sur trois horizons ; ablation cumulative sur H1 et H6 ; 36 mois non testés",
        "stabilite": "P0, réglage retenu, meilleure extension admissible ; horizons 1/3/6, graines 42/123/2026"}
    signature = hashlib.sha256(json.dumps(protocole, sort_keys=True).encode()).hexdigest()
    p = sortie / "protocole.json"
    if p.exists() and json.loads(p.read_text(encoding="utf-8")) != protocole:
        raise ValueError("Le protocole du dossier a changé")
    ecrire_json(p, protocole)
    ecrire_json(root / "data/metadata/optimisation_gru15_en_cours.json", {"dossier": str(sortie)})
    resultats = reutiliser(root, sources)
    specs = {n: BASE | d for n, d in VARIATIONS.items()}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        resultats = phase(pool, root, sortie, PILOTE, {n: s for n, s in specs.items() if n != "P0"}, [42], signature, resultats)
        retenu, classement = selectionner(resultats)
        # Une seule combinaison des variations individuellement admissibles.
        groupes = [["LR5", "LR1"], ["B16", "B64"], ["HUB", "L1"], ["WD4", "WD3"], ["D1", "D3"], ["SCH"], ["CLIP"]]
        combinaison = {}
        for groupe in groupes:
            meilleur, _ = selectionner(resultats, ["P0"] + groupe)
            if meilleur != "P0":
                combinaison.update(VARIATIONS[meilleur])
        if len(combinaison) > 1 and BASE | combinaison not in specs.values():
            specs["COMB"] = BASE | combinaison
            resultats = phase(pool, root, sortie, PILOTE, {"COMB": specs["COMB"]}, [42], signature, resultats)
        retenu, classement = selectionner(resultats)
        classement.to_parquet(sortie / "selection_phase1.parquet", index=False)
        ecrire_json(sortie / "selection.json", {"reglage": retenu, "spec": specs[retenu], "combinaison": combinaison})
        print("PHASE 1 : " + retenu + " ; vérification des configurations", flush=True)
        grille = [tuple(r[c] for c in CLES) for r in resultats if r["essai"] == "P0" and r["seed"] == 42]
        resultats = phase(pool, root, sortie, grille, {retenu: specs[retenu]}, [42], signature, resultats)
        extensions = {"RES": specs[retenu] | {"residuel": True}, "EMB": specs[retenu] | {"embedding": 4}}
        specs.update(extensions)
        resultats = phase(pool, root, sortie, PILOTE, extensions, [42], signature, resultats)
        ablations = {"A0": specs[retenu] | {"familles": "medicam_calendrier"},
                     "AS": specs[retenu] | {"familles": "sentinelles"}, "ASM": specs[retenu] | {"familles": "meteo"}}
        specs.update(ablations)
        resultats = phase(pool, root, sortie, [PILOTE[0], PILOTE[-1]], ablations, [42], signature, resultats)
        extension, _ = selectionner(resultats, ["P0", "RES", "EMB"])
        if extension != "P0":
            repere = pd.DataFrame(resultats).query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 and seed == 42")
            a = repere.loc[repere.essai.eq(extension)].set_index("horizon")
            b = repere.loc[repere.essai.eq(retenu)].set_index("horizon")
            if not (a.WAPE.lt(b.WAPE).sum() >= 2 and a.WAPE_moyen_classes.lt(b.WAPE_moyen_classes).sum() >= 2
                    and (a.WAPE / b.WAPE).mean() < 1 and (a.WAPE_moyen_classes / b.WAPE_moyen_classes).mean() < 1):
                extension = "P0"
        finalistes = list(dict.fromkeys(["P0", retenu] + ([extension] if extension != "P0" else [])))
        resultats = phase(pool, root, sortie, PILOTE, {n: specs[n] for n in finalistes}, [123, 2026], signature, resultats)
    return finaliser(root, sortie, sources, resultats, retenu, extension, finalistes, specs, protocole)


def finaliser(root, sortie, sources, resultats, retenu, extension, finalistes, specs, protocole):
    exclus = ["fichiers", "fichiers_entree", "canaux", "spec"]
    index = pd.DataFrame([{k: v for k, v in r.items() if k not in exclus} for r in resultats])
    tables = []
    for r in resultats:
        t = pd.read_parquet(Path(r["dossier"]) / "previsions.parquet")
        t["essai"] = r["essai"]
        tables.append(t)
    predictions = pd.concat(tables, ignore_index=True)
    classes = predictions.groupby(CLES + ["essai", "seed", "atc3"]).apply(mesures).reset_index()
    ref13 = pd.read_parquet(sources[13] / "index_essais.parquet").query("seed == 42 and architecture in ['G1', 'C3G']").rename(columns={"architecture": "essai"})
    ref11 = pd.read_parquet(sources[11] / "metriques_globales.parquet").query("modele in ['MLP', 'Naïf saisonnier']").rename(columns={"modele": "essai"}).assign(seed=42)
    cols = CLES + ["essai", "seed", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]
    comparaisons = pd.concat([index[cols], ref13[cols], ref11[cols]], ignore_index=True)
    stable = index.loc[index.essai.isin(finalistes) & index.configuration.eq("essentielle") & index.fenetre.eq(12) & index.retard_medicam.eq(3)]
    stabilite = stable.groupby(["essai", "horizon"]).agg(WAPE_moyen=("WAPE", "mean"),
        WAPE_ecart_type=("WAPE", "std"), WAPE_min=("WAPE", "min"), WAPE_max=("WAPE", "max"),
        macro_moyen=("WAPE_moyen_classes", "mean"), graines=("seed", "nunique")).reset_index()
    def confirme(candidat, reference):
        a = stabilite.loc[stabilite.essai.eq(candidat)].set_index("horizon")
        b = stabilite.loc[stabilite.essai.eq(reference)].set_index("horizon")
        return bool(a.graines.eq(3).all() and b.graines.eq(3).all()
            and a.WAPE_moyen.lt(b.WAPE_moyen).sum() >= 2 and a.macro_moyen.lt(b.macro_moyen).sum() >= 2
            and (a.WAPE_moyen / b.WAPE_moyen).mean() < 1 and (a.macro_moyen / b.macro_moyen).mean() < 1)
    reglage_stable = retenu if retenu != "P0" and confirme(retenu, "P0") else "P0"
    extension_stable = extension if extension != "P0" and confirme(extension, retenu) else None
    exports = {"index_essais": index, "previsions_validation": predictions, "metriques_par_atc3": classes,
                   "comparaisons": comparaisons, "stabilite": stabilite}
    for nom, t in exports.items():
        t.to_parquet(sortie / (nom + ".parquet"), index=False)
        if nom != "previsions_validation":
            t.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    m = {"statut": "termine", "reglage_retenu": retenu, "extension_candidate": extension, "finalistes": finalistes,
        "reglage_confirme_graines": reglage_stable, "extension_confirmee_graines": extension_stable,
        "specification": specs[retenu], "specifications": specs, "protocole": protocole,
        "entrainements_nouveaux": int((~index.reutilise).sum()), "references_reutilisees": int(index.reutilise.sum()),
        "test_utilise": False, "scalers_reajustes": False,
        "residuel": "z = (log1p(y)-mu_c)/sigma_c ; delta = z_y-z_naive ; prediction = expm1(mu_c+sigma_c*(z_naive+delta)) ; correction_boites = prediction_brute-naive",
        "limites": ["Validation courte réutilisée pour sélection et arrêt anticipé ; aucune évaluation indépendante",
                 "Disponibilités conventionnelles, sans vintages officiels", "36 mois et pondération supplémentaire des classes non testés",
                 "Ablations cumulatives ; graines vérifiées seulement sur le pilote", "La stabilité n'est pas une preuve de généralisation"],
        "fichiers": {p.name: empreinte(p) for p in sortie.glob("*.parquet")}}
    ecrire_json(sortie / "manifeste.json", m)
    ecrire_json(root / "data/metadata/optimisation_gru15_export_courant.json", {"dossier": str(sortie.relative_to(root))})
    print("TERMINÉ " + json.dumps({"reglage": retenu, "extension": extension, "nouveaux": m["entrainements_nouveaux"], "dossier": str(sortie)}), flush=True)
    return sortie
