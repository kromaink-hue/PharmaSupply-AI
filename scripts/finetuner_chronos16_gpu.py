"""Exécution autonome GPU du paquet Chronos-2 Small, sans accès au test final."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def versions():
    noms = ["torch", "chronos-forecasting", "transformers", "peft", "accelerate", "numpy", "pandas", "pyarrow"]
    return {n: importlib.metadata.version(n) for n in noms}


def empreinte_parametres(modele, entrainables):
    import torch
    h = hashlib.sha256()
    for nom, p in modele.named_parameters():
        if p.requires_grad == entrainables:
            h.update(nom.encode())
            h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def creer_audit(chemin):
    from transformers import TrainerCallback

    class AuditLoRA(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            noms = [n for n, p in model.named_parameters() if p.requires_grad]
            if not noms or any("lora_" not in n for n in noms):
                raise RuntimeError("Les paramètres entraînables ne sont pas exclusivement LoRA")
            self.debut = empreinte_parametres(model, True)
            self.figes = empreinte_parametres(model, False)
            self.preuve = {"parametres_entrainables": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "parametres_total": sum(p.numel() for p in model.parameters()), "noms_entrainables": noms,
                "lora_initial_sha256": self.debut, "base_initial_sha256": self.figes, "loss": []}

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                v = float(logs["loss"])
                if not np.isfinite(v):
                    raise RuntimeError("Loss non finie")
                self.preuve["loss"].append({"step": int(state.global_step), "loss": v})

        def on_train_end(self, args, state, control, model=None, **kwargs):
            self.preuve.update(steps=int(state.global_step), lora_final_sha256=empreinte_parametres(model, True),
                               base_final_sha256=empreinte_parametres(model, False))
            self.preuve["lora_mis_a_jour"] = self.preuve["lora_final_sha256"] != self.debut
            self.preuve["base_inchangee"] = self.preuve["base_final_sha256"] == self.figes
            if not self.preuve["loss"] or not self.preuve["lora_mis_a_jour"] or not self.preuve["base_inchangee"]:
                raise RuntimeError("Preuve du fine-tuning LoRA insuffisante")
            Path(chemin).write_text(json.dumps(self.preuve, indent=2), encoding="utf-8")
    return AuditLoRA()


def prevoir(pipeline, entrees, desc, meta, fenetre, config):
    """Une prédiction par origine ; la médiane est extraite aux seuls horizons évalués."""
    pipeline.model.eval()
    morceaux = []
    for origine, g in desc.groupby("origine_mois", sort=True):
        indices = g.index.tolist()
        longueur = int(g.prediction_length.iloc[0])
        quantiles, _ = pipeline.predict_quantiles([entrees[i] for i in indices], prediction_length=longueur,
            quantile_levels=config["quantiles"], context_length=fenetre, batch_size=config["batch_size"], cross_learning=False)
        for j, ligne in enumerate(g.itertuples()):
            t = meta.loc[meta.origine_mois.eq(origine) & meta.atc3.eq(ligne.atc3)].copy()
            q = quantiles[j][0].cpu().numpy()
            for k, niveau in enumerate(config["quantiles"]):
                t[f"q{int(niveau * 100):02d}_brut"] = q[t.horizon.to_numpy(int) - 1, k]
                t[f"q{int(niveau * 100):02d}"] = np.maximum(t[f"q{int(niveau * 100):02d}_brut"], 0)
            t["prediction_brute_boites"], t["prediction_boites"] = t.q50_brut, t.q50
            morceaux.append(t)
    return pd.concat(morceaux, ignore_index=True)


def executer(dossier, sortie):
    import torch
    sys.path.insert(0, str(dossier))
    import native_chronos16 as nat

    sortie.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        nat.ecrire_json(sortie / "statut.json", {"finetuning_execute": False, "statut": "GPU_CUDA_requis"})
        print("GPU CUDA requis : aucun modèle exécuté.")
        return
    import peft  # Installation obligatoire : aucune bascule silencieuse vers le full fine-tuning.
    from chronos import Chronos2Pipeline
    from transformers import set_seed

    if not peft.__version__:
        raise RuntimeError("PEFT indisponible")
    manifeste = json.loads((dossier / "manifeste.json").read_text(encoding="utf-8"))
    for nom, sha in manifeste["fichiers"].items():
        if nat.empreinte(dossier / nom) != sha:
            raise ValueError("Entrée modifiée : " + nom)
    config = json.loads((dossier / "configuration.json").read_text(encoding="utf-8"))
    signature = hashlib.sha256(json.dumps({"fichiers": manifeste["fichiers"], "versions": versions(),
        "configuration": config}, sort_keys=True).encode()).hexdigest()
    nat.ecrire_json(sortie / "versions.json", versions() | {"GPU": torch.cuda.get_device_name(0), "CUDA": torch.version.cuda})
    references = pd.read_parquet(dossier / "references_validation.parquet")
    base = Chronos2Pipeline.from_pretrained(config["model_id"], revision=config["model_revision"], device_map="cuda")
    n_base = sum(p.numel() for p in base.model.parameters())
    if not 27_000_000 < n_base < 29_000_000:
        raise RuntimeError("Le modèle chargé ne correspond pas à Chronos-2 Small")
    toutes = []
    for w in config["pilote"]["fenetres"]:
        d = sortie / f"fenetre_{w}"
        d.mkdir(exist_ok=True)
        fiche = d / "termine.json"
        if fiche.exists():
            r = json.loads(fiche.read_text(encoding="utf-8"))
            if r["signature"] != signature or any(nat.empreinte(d / f) != h for f, h in r["fichiers"].items()):
                raise RuntimeError("Résultat enregistré incompatible")
            toutes.append(pd.read_parquet(d / "previsions.parquet"))
            continue
        train, _, _ = nat.construire_entrees(dossier, fenetre=w, jeu="train")
        entrees, desc, meta = nat.construire_entrees(dossier, fenetre=w)
        observations = references.query("configuration == 'essentielle' and retard_medicam == 3 and fenetre == @w and modele == 'GRU B16'")
        meta = meta.merge(observations[["sample_id", "observe_boites"]], on="sample_id", validate="one_to_one")
        meta["configuration"] = "essentielle"
        zero = d / "zero_shot.parquet"
        if not zero.exists():
            prevoir(base, entrees, desc, meta, w, config).assign(modele="Chronos zero-shot").to_parquet(zero, index=False)
            nat.ecrire_json(d / "zero_shot.json", {"signature": signature, "sha256": nat.empreinte(zero)})
        else:
            z = json.loads((d / "zero_shot.json").read_text(encoding="utf-8"))
            if z != {"signature": signature, "sha256": nat.empreinte(zero)}:
                raise RuntimeError("Référence zero-shot modifiée")
        adapte = d / "adaptation_terminee.json"
        checkpoint = d / "adaptation" / "adapter"
        if not adapte.exists():
            set_seed(config["seed"])
            audit = creer_audit(d / "preuve_lora.json")
            finetuned = base.fit(inputs=train, prediction_length=6, context_length=w, min_past=w,
                finetune_mode="lora", lora_config=config["lora_config"], learning_rate=config["learning_rate"],
                num_steps=config["num_steps"], batch_size=config["batch_size"],
                output_dir=d / "adaptation", finetuned_ckpt_name="adapter", validation_inputs=None,
                callbacks=[audit], remove_printer_callback=True, disable_tqdm=True, report_to="none",
                logging_steps=25, seed=config["seed"])
            finetuned.model.peft_config["default"].base_model_name_or_path = config["model_id"]
            finetuned.model.peft_config["default"].revision = config["model_revision"]
            finetuned.save_pretrained(checkpoint)
            finetuned.model.eval()
            probe_avant = finetuned.predict_quantiles(entrees[:1], prediction_length=int(desc.iloc[0].prediction_length), quantile_levels=[.5],
                context_length=w, cross_learning=False)[0][0].cpu().numpy()
            np.save(d / "probe_avant.npy", probe_avant)
            fichiers = {p.relative_to(d).as_posix(): nat.empreinte(p) for p in checkpoint.rglob("*") if p.is_file()}
            fichiers.update({n: nat.empreinte(d / n) for n in ["preuve_lora.json", "probe_avant.npy"]})
            nat.ecrire_json(adapte, {"signature": signature, "fichiers": fichiers})
            del finetuned
            torch.cuda.empty_cache()
        a = json.loads(adapte.read_text(encoding="utf-8"))
        if a["signature"] != signature or any(nat.empreinte(d / f) != h for f, h in a["fichiers"].items()):
            raise RuntimeError("Adaptation enregistrée incompatible")
        recharge = Chronos2Pipeline.from_pretrained(checkpoint, device_map="cuda")
        probe_apres = recharge.predict_quantiles(entrees[:1], prediction_length=int(desc.iloc[0].prediction_length), quantile_levels=[.5],
            context_length=w, cross_learning=False)[0][0].cpu().numpy()
        np.testing.assert_allclose(probe_apres, np.load(d / "probe_avant.npy"), rtol=1e-4, atol=.1)
        lora = prevoir(recharge, entrees, desc, meta, w, config).assign(modele="Chronos LoRA")
        t = pd.concat([pd.read_parquet(zero), lora], ignore_index=True)
        t.to_parquet(d / "previsions.parquet", index=False)
        fichiers = a["fichiers"] | {n: nat.empreinte(d / n) for n in ["previsions.parquet", "zero_shot.parquet"]}
        nat.ecrire_json(fiche, {"signature": signature, "checkpoint_recharge": True, "fichiers": fichiers})
        toutes.append(t)
        del recharge
        torch.cuda.empty_cache()
        print(f"Fenêtre {w} : zero-shot et LoRA terminés.", flush=True)
    t = pd.concat(toutes, ignore_index=True)
    ref = references.query("configuration == 'essentielle' and retard_medicam == 3").copy()
    for (w, h, modele), groupe in t.groupby(["fenetre", "horizon", "modele"]):
        attendu = ref.query("fenetre == @w and horizon == @h and modele == 'GRU B16'")
        if set(groupe.sample_id) != set(attendu.sample_id):
            raise ValueError("Les cohortes de validation diffèrent")
    toutes = pd.concat([ref, t], ignore_index=True)
    globales, classes = nat.metriques(toutes)
    toutes.to_parquet(sortie / "previsions_validation.parquet", index=False)
    for nom, table in [("comparaisons", globales), ("metriques_atc3", classes)]:
        table.to_parquet(sortie / (nom + ".parquet"), index=False)
        table.to_csv(sortie / (nom + ".csv"), index=False, encoding="utf-8-sig")
    nat.ecrire_json(sortie / "manifeste.json", {"finetuning_execute": True, "zero_shot_execute": True,
        "signature": signature, "configuration": config, "versions": versions(), "parametres_base": n_base,
        "test_utilise": False, "fine_tunings": 2, "checkpoint_recharge": True,
        "limites": manifeste["limites"][:-1],
        "fichiers": {p.relative_to(sortie).as_posix(): nat.empreinte(p) for p in sortie.rglob("*") if p.is_file() and p != sortie / "manifeste.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dossier", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--sortie", type=Path)
    parser.add_argument("--installer", action="store_true")
    args = parser.parse_args()
    if args.installer:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(args.dossier / "requirements-chronos16.txt")])
    executer(args.dossier.resolve(), (args.sortie or args.dossier / "execution_gpu").resolve())
