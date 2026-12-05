"""Expériences GRU progressives, sauvegardées après chaque apprentissage."""

import ast
import copy
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pharmasupply.pharmademand.notebook10 import charger_preparation10
from pharmasupply.pharmademand.premiers_modeles import charger_cas, empreinte, retour_boites

ARCHITECTURES = {
    **{f"G{n}": {"couches": n, "dropout": 0., "dense": False, "conv": False} for n in range(1, 6)},
    "G2D": {"couches": 2, "dropout": .2, "dense": False, "conv": False},
    "G3DR": {"couches": 3, "dropout": .2, "dense": True, "conv": False},
    "C3G": {"couches": 1, "dropout": 0., "dense": False, "conv": True},
}
REGLAGES = {"batch_size": 32, "epochs_max": 100, "patience": 10, "learning_rate": .001,
                "hidden_size": 64, "threads_cpu": 1, "loss": "MSELoss", "optimiseur": "Adam"}
CLES = ["configuration", "fenetre", "horizon", "retard_medicam"]


def empreinte_algorithme():
    noms = {"ArchitectureGRU", "loader", "predire", "entrainer"}
    arbre = ast.parse(Path(__file__).read_text(encoding="utf-8-sig"))
    coeur = "\n".join(ast.dump(n, include_attributes=False) for n in arbre.body
                       if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in noms)
    return hashlib.sha256((coeur + json.dumps(
        [ARCHITECTURES, REGLAGES, str(torch.__version__)], sort_keys=True)).encode()).hexdigest()


class ArchitectureGRU(nn.Module):
    """Convolution causale facultative, GRU et tête commune aux informations connues."""

    def __init__(self, input_size, architecture):
        super().__init__()
        spec = ARCHITECTURES[architecture]
        self.conv = nn.Conv1d(input_size, input_size, 3) if spec["conv"] else None
        self.gru = nn.GRU(input_size, 64, spec["couches"], batch_first=True, dropout=spec["dropout"])
        self.sortie = (nn.Sequential(nn.Linear(87, 32), nn.ReLU(), nn.Linear(32, 1))
                       if spec["dense"] else nn.Linear(87, 1))

    def forward(self, sequence, calendrier, classes, horizons):
        if self.conv is not None:
            sequence = self.conv(nn.functional.pad(sequence.transpose(1, 2), (2, 0))).transpose(1, 2).contiguous()
        representation, _ = self.gru(sequence)
        contexte = torch.cat([representation[:, -1], calendrier,
                              nn.functional.one_hot(classes, 16).float(), horizons], dim=1)
        return self.sortie(contexte)


def loader(lot, seed, melanger=False):
    horizons = torch.column_stack([lot["horizon"], lot["horizon_from_last_observed"]]).float()
    dataset = TensorDataset(lot["X"], lot["future_calendar"], lot["atc3_id"], horizons, lot["y"])
    return DataLoader(dataset, batch_size=32, shuffle=melanger, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def predire(modele, lots):
    modele.eval()
    with torch.no_grad():
        return torch.cat([modele(*batch[:4]) for batch in lots]).numpy().ravel()


def mesures(table):
    erreur = table.observe_boites.to_numpy(float) - table.prediction_boites.to_numpy(float)
    return pd.Series({"MAE": np.abs(erreur).mean(), "RMSE": np.sqrt(np.square(erreur).mean()),
                          "WAPE": 100 * np.abs(erreur).sum() / table.observe_boites.sum()})


@lru_cache(maxsize=1)
def contexte(racine):
    root = Path(racine)
    preparation = charger_preparation10(root)
    dossier = preparation["dossier"]
    return preparation, pd.read_parquet(dossier / "index_sequences.parquet"), pd.read_parquet(dossier / "metadonnees_fenetres.parquet")


@lru_cache(maxsize=1)
def donnees_cas(racine, valeurs):
    preparation, index, meta = contexte(racine)
    cas = SimpleNamespace(**dict(zip(CLES, valeurs)))
    return charger_cas(preparation["dossier"], index, meta, cas)


def ecrire_json(fichier, valeur):
    temporaire = fichier.with_suffix(".tmp")
    temporaire.write_text(json.dumps(valeur, ensure_ascii=False, indent=2), encoding="utf-8")
    temporaire.replace(fichier)


def entrainer(racine, sortie, valeurs, architecture, seed, signature):
    """Un apprentissage complet ; une fiche terminée et signée permet sa reprise."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cas_id = "_".join(str(v) for v in valeurs)
    dossier = Path(sortie) / "essais" / f"{cas_id}_{architecture}_s{seed}"
    dossier.mkdir(parents=True, exist_ok=True)
    fiche = dossier / "termine.json"
    if fiche.exists():
        ancien = json.loads(fiche.read_text(encoding="utf-8"))
        if ancien["signature"] != signature:
            raise ValueError("Le cache ne correspond plus au protocole")
        for nom, sha in ancien["fichiers"].items():
            if empreinte(dossier / nom) != sha:
                raise ValueError("Un fichier de résultat est altéré")
        return ancien
    donnees = donnees_cas(racine, tuple(valeurs))
    preparation = contexte(racine)[0]
    torch.manual_seed(seed)
    modele = ArchitectureGRU(donnees["train"]["X"].shape[-1], architecture).to("cpu")
    optimiseur = torch.optim.Adam(modele.parameters(), lr=.001)
    perte = nn.MSELoss()
    train, val = loader(donnees["train"], seed, True), loader(donnees["validation"], seed)
    meilleur, attente, histoire = float("inf"), 0, []
    debut, cpu = time.perf_counter(), time.process_time()
    for epoque in range(1, 101):
        modele.train()
        somme = 0.
        for sequence, calendrier, classes, horizons, cible in train:
            optimiseur.zero_grad()
            erreur = perte(modele(sequence, calendrier, classes, horizons), cible)
            erreur.backward()
            optimiseur.step()
            somme += float(erreur.detach()) * len(cible)
        predit = predire(modele, val)
        val_mse = float(np.mean((predit - donnees["validation"]["y"].numpy().ravel()) ** 2))
        histoire.append({"epoque": epoque, "train_mse": somme / len(train.dataset), "val_mse": val_mse})
        if val_mse < meilleur:
            meilleur, attente, poids = val_mse, 0, copy.deepcopy(modele.state_dict())
        else:
            attente += 1
        if attente >= 10:
            break
    secondes, secondes_cpu = time.perf_counter() - debut, time.process_time() - cpu
    modele.load_state_dict(poids)
    prediction = predire(modele, val)
    table = donnees["meta_validation"].copy()
    table["observe_boites"] = donnees["validation"]["y_boites"].numpy().ravel()
    table["prediction_boites"], table["prediction_brute_boites"] = retour_boites(
        prediction, table.atc3_id.to_numpy(), preparation["pretraitements"])
    table["architecture"], table["seed"] = architecture, seed
    table["configuration"] = valeurs[0]
    table.to_parquet(dossier / "previsions.parquet", index=False)
    pd.DataFrame(histoire).to_parquet(dossier / "apprentissage.parquet", index=False)
    torch.save({"state_dict": modele.state_dict(), "input_size": modele.gru.input_size,
                    "architecture": architecture, "seed": seed}, dossier / "modele.pt")
    scores = mesures(table).to_dict()
    scores["WAPE_moyen_classes"] = float(table.groupby("atc3").apply(mesures).WAPE.mean())
    train_pred = predire(modele, loader(donnees["train"], seed))
    resultat = dict(zip(CLES, valeurs)) | scores | {
        "architecture": architecture, "seed": seed, "reutilise": False, "signature": signature,
        "secondes": secondes, "secondes_cpu": secondes_cpu,
        "parametres": sum(p.numel() for p in modele.parameters()), "epochs_effectuees": len(histoire),
        "epoque_retenue": int(pd.DataFrame(histoire).val_mse.idxmin()) + 1,
        "val_mse": meilleur, "train_eval_mse": float(np.mean((train_pred - donnees["train"]["y"].numpy().ravel()) ** 2)),
        "dossier": str(dossier), "fichiers_entree": donnees["fichiers"],
        "fichiers": {nom: empreinte(dossier / nom) for nom in ["modele.pt", "previsions.parquet", "apprentissage.parquet"]}}
    ecrire_json(fiche, resultat)
    print(f"{architecture} {cas_id} s{seed} {secondes:.1f}s WAPE={scores['WAPE']:.2f} terminé", flush=True)
    return resultat


def tache(arguments):
    return entrainer(*arguments)


def reutiliser_g1(racine, source12):
    m = json.loads((source12 / "manifeste_gru_base.json").read_text(encoding="utf-8"))
    for clef, attendu in REGLAGES.items():
        if clef in m["reglages"] and m["reglages"][clef] != attendu:
            raise ValueError("A1 n'est plus strictement comparable")
    if m["hidden_size_retenu"] != 64:
        raise ValueError("La référence existante n'est pas un GRU 64")
    resultats = []
    index = pd.read_parquet(source12 / "index_modeles.parquet")
    scores = pd.read_parquet(source12 / "metriques_comparaison.parquet").query("modele == 'GRU'")
    for ligne in index.itertuples():
        valeurs = tuple(getattr(ligne, c) for c in CLES)
        donnees = donnees_cas(str(racine), valeurs)
        ancienne = next(r for r in m["modeles_retenus"] if r["cas_id"] == ligne.cas_id)
        if ancienne["fichiers_entree"] != donnees["fichiers"]:
            raise ValueError("Les tenseurs de référence ont changé")
        score = scores.loc[(scores[CLES] == pd.Series(dict(zip(CLES, valeurs)))).all(axis=1)].iloc[0]
        resultats.append(dict(zip(CLES, valeurs)) | {k: float(score[k]) for k in ["MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]} | {
            "architecture": "G1", "seed": 42, "reutilise": True, "secondes": float(ligne.secondes), "secondes_cpu": None,
            "parametres": int(ligne.parametres), "epochs_effectuees": int(ligne.epochs_effectuees),
            "epoque_retenue": int(ligne.epoque_retenue), "val_mse": float(ligne.meilleure_val_mse),
            "train_eval_mse": None, "dossier": None, "modele_original": str(source12 / ligne.fichier),
            "cas_id_original": ligne.cas_id, "source12": str(source12)})
    return resultats


def executer_phase(pool, racine, sortie, cas, architectures, seeds, signature, existants):
    clef = lambda r: tuple(r[c] for c in CLES) + (r["architecture"], r["seed"])
    deja = {clef(r) for r in existants}
    arguments = [(str(racine), str(sortie), tuple(c), a, seed, signature)
                 for c in cas for a in architectures for seed in seeds
                 if tuple(c) + (a, seed) not in deja]
    return existants + list(pool.map(tache, arguments, chunksize=1))


def classement_phase1(resultats):
    t = pd.DataFrame(resultats).query("configuration == 'essentielle' and fenetre == 12 and retard_medicam == 3 and seed == 42").copy()
    t["rang_global"] = t.groupby("horizon").WAPE.rank(method="min")
    t["rang_classes"] = t.groupby("horizon").WAPE_moyen_classes.rank(method="min")
    t["rang_equilibre"] = (t.rang_global + t.rang_classes) / 2
    resume = t.groupby("architecture").agg(score=("rang_equilibre", "mean"),
        pire_rang=("rang_global", "max"), parametres=("parametres", "first"), secondes=("secondes", "median"))
    return resume.sort_values(["score", "pire_rang", "parametres", "secondes"]).reset_index()


def rassembler(racine, sortie, resultats, source12, finalistes):
    """Tables détaillées uniques ; anciennes références conservées en lecture seule."""
    index = pd.DataFrame([{k: v for k, v in r.items() if k not in ["fichiers", "fichiers_entree"]} for r in resultats])
    predictions, historiques = [], []
    anciennes = pd.read_parquet(source12 / "previsions_gru_validation.parquet")
    for r in resultats:
        if r["reutilise"]:
            table = anciennes.loc[anciennes.cas_id.eq(r["cas_id_original"])].copy()
            table["architecture"], table["seed"] = "G1", 42
        else:
            table = pd.read_parquet(Path(r["dossier"]) / "previsions.parquet")
        for c in CLES:
            table[c] = r[c]
        predictions.append(table)
        if not r["reutilise"]:
            h = pd.read_parquet(Path(r["dossier"]) / "apprentissage.parquet")
            historiques.append(h.assign(architecture=r["architecture"], seed=r["seed"],
                                         **{c: r[c] for c in CLES}))
    predictions = pd.concat(predictions, ignore_index=True)
    par_classe = predictions.groupby(CLES + ["architecture", "seed", "atc3"]).apply(mesures).reset_index()
    ref11 = racine / json.loads((racine / "data/metadata/premiers_modeles_export_courant.json").read_text(encoding="utf-8"))["dossier"]
    references = pd.read_parquet(ref11 / "metriques_globales.parquet").query("modele in ['MLP', 'Naïf saisonnier']")
    references = references[CLES + ["modele", "MAE", "RMSE", "WAPE", "WAPE_moyen_classes"]]
    base = index.query("architecture == 'G1' and seed == 42")[CLES + ["WAPE", "WAPE_moyen_classes"]]
    comparaison = index.merge(base, on=CLES, suffixes=("", "_G1"))
    comparaison["gain_vs_G1"] = comparaison.WAPE_G1 - comparaison.WAPE
    for nom, suffixe in [("MLP", "MLP"), ("Naïf saisonnier", "naif")]:
        repere = references.loc[references.modele.eq(nom), CLES + ["WAPE"]].rename(columns={"WAPE": "WAPE_" + suffixe})
        comparaison = comparaison.merge(repere, on=CLES, validate="many_to_one")
        comparaison["gain_vs_" + suffixe] = comparaison["WAPE_" + suffixe] - comparaison.WAPE
    cas_stables = [("essentielle", 12, 1, 3), ("etendue", 24, 3, 3), ("essentielle", 12, 6, 4)]
    masque = [tuple(r[c] for c in CLES) in cas_stables for r in resultats]
    stabilite = index.loc[pd.Series(masque, index=index.index) & index.architecture.isin(set(finalistes) | {"G1"})].copy()
    stats = stabilite.groupby(CLES + ["architecture"]).agg(
        WAPE_moyen=("WAPE", "mean"), WAPE_ecart_type=("WAPE", "std"),
        WAPE_min=("WAPE", "min"), WAPE_max=("WAPE", "max"),
        WAPE_classes_moyen=("WAPE_moyen_classes", "mean"), graines=("seed", "nunique")).reset_index()
    repere = stabilite.query("architecture == 'G1'")[CLES + ["seed", "WAPE"]].rename(columns={"WAPE": "WAPE_G1_meme_seed"})
    stabilite = stabilite.merge(repere, on=CLES + ["seed"], validate="many_to_one")
    stabilite["gain_vs_G1_meme_seed"] = stabilite.WAPE_G1_meme_seed - stabilite.WAPE
    tables = {"index_essais": index, "previsions_validation": predictions, "metriques_par_atc3": par_classe,
                  "apprentissages": pd.concat(historiques, ignore_index=True), "comparaisons": comparaison,
                  "stabilite_graines": stabilite, "stabilite_synthese": stats,
                  "selection_phase1": classement_phase1(resultats), "references11": references}
    for nom, table in tables.items():
        table.to_parquet(sortie / (nom + ".parquet"), index=False)
        if nom not in ["previsions_validation", "apprentissages"]:
            table.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    return index


def lancer(racine, sortie=None):
    """Les trois phases s'enchaînent automatiquement ; aucun test final n'est chargé."""
    racine = Path(racine).resolve()
    source12 = racine / json.loads((racine / "data/metadata/gru_base_export_courant.json").read_text(encoding="utf-8"))["dossier"]
    if sortie is None:
        sortie = racine / "data/processed" / ("architectures_gru_13_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
    sortie = Path(sortie).resolve()
    sortie.mkdir(parents=True, exist_ok=True)
    source10 = contexte(str(racine))[0]["dossier"]
    algorithme = empreinte_algorithme()
    donnees_sha = empreinte(source10 / "manifeste_preparation.json")
    signature = hashlib.sha256((algorithme + donnees_sha).encode()).hexdigest()
    precedent = None
    if (sortie / "protocole.json").exists():
        precedent = json.loads((sortie / "protocole.json").read_text(encoding="utf-8"))
        signature = precedent["signature"]
    protocole = {"source10": str(source10), "source12": str(source12), "signature": signature,
                    "reglages": REGLAGES, "architectures": ARCHITECTURES,
                    "algorithme_sha256": algorithme, "manifeste10_sha256": donnees_sha}
    if precedent is not None and precedent != protocole:
        raise ValueError("Le dossier appartient à un autre protocole")
    ecrire_json(sortie / "protocole.json", protocole)
    ecrire_json(racine / "data/metadata/architectures_gru13_en_cours.json", {"dossier": str(sortie)})
    resultats = reutiliser_g1(racine, source12)
    grille = [tuple(r[c] for c in CLES) for r in resultats]
    pilote = [("essentielle", 12, h, 3) for h in [1, 3, 6]]
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        resultats = executer_phase(pool, racine, sortie, pilote, list(ARCHITECTURES), [42], signature, resultats)
        classement = classement_phase1(resultats)
        finalistes = classement.head(3).architecture.tolist()
        ecrire_json(sortie / "finalistes.json", {"architectures": finalistes,
                    "critere": "Rangs WAPE global et moyen des classes, équilibrés par horizon ; pire rang puis complexité en départage"})
        print("PHASE 1 terminée ; finalistes : " + ", ".join(finalistes), flush=True)
        resultats = executer_phase(pool, racine, sortie, grille, finalistes, [42], signature, resultats)
        print("PHASE 2 terminée ; stabilité", flush=True)
        stables = [("essentielle", 12, 1, 3), ("etendue", 24, 3, 3), ("essentielle", 12, 6, 4)]
        resultats = executer_phase(pool, racine, sortie, stables, sorted(set(finalistes) | {"G1"}), [123, 2026], signature, resultats)
    index = rassembler(racine, sortie, resultats, source12, finalistes)
    manifeste = {"statut": "termine", "source10": str(source10), "source12": str(source12), "signature": signature,
        "reglages": REGLAGES, "architectures": ARCHITECTURES, "finalistes": finalistes,
        "entrainements_nouveaux": int((~index.reutilise).sum()), "references_reutilisees": 36,
        "stabilite_cas": stables, "test_utilise": False, "graines": [42, 123, 2026],
        "limites": ["Validation de sélection courte, également utilisée pour l'arrêt anticipé",
                 "Stabilité sur trois cas représentatifs seulement ; aucune sélection du meilleur seed",
                 "Durées murales indicatives : A1 repris d'une exécution antérieure, nouveaux modèles en parallèle",
                 "C3G conserve les canaux, convolution causale de trois mois ; masques inclus dans les entrées",
                 "Aucun GRU consolidé, PharmaSentinel ou Chronos développé"],
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "fichiers": {p.name: empreinte(p) for p in sortie.glob("*.parquet")}}
    ecrire_json(sortie / "manifeste.json", manifeste)
    ecrire_json(racine / "data/metadata/architectures_gru13_export_courant.json", {"dossier": str(sortie.relative_to(racine))})
    print("TERMINÉ " + json.dumps({"dossier": str(sortie), "nouveaux": manifeste["entrainements_nouveaux"], "finalistes": finalistes}), flush=True)
    return sortie

