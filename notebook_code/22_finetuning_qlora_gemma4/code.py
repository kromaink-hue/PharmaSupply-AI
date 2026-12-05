# Cellule 1
import torch

print("CUDA disponible :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
    print("Calcul GPU :", torch.ones(3, device="cuda").sum().item())

# Cellule 3
import os
import subprocess
import sys
import zipfile
from pathlib import Path

# Le même notebook fonctionne dans le projet local ou sur le serveur Colab.
sur_colab = Path("/content").is_dir()
if sur_colab:
    racine = Path("/content/PharmaSentinel22")
    if not (racine / "config/pharmasentinel/qlora22_v1.json").exists():
        archive = Path("/content/pharmasentinel22_colab.zip")
        if not archive.exists():
            raise FileNotFoundError("Envoyer pharmasentinel22_colab.zip avec Upload to Colab.")
        with zipfile.ZipFile(archive) as contenu:
            for entree in contenu.infolist():
                if not (Path("/content") / entree.filename).resolve().is_relative_to(racine.resolve()):
                    raise ValueError("Chemin d'archive hors du projet.")
            contenu.extractall("/content")
    import importlib.metadata
    contrainte_torch = Path("/tmp/qlora22_torch.txt")
    contrainte_torch.write_text("torch==" + importlib.metadata.version("torch") + "\n")
    installation = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-c", str(contrainte_torch),
         "-r", str(racine / "scripts/requirements-qlora22-colab.txt")],
        capture_output=True, text=True,
    )
    if installation.returncode:
        raise RuntimeError(installation.stderr[-2000:])
else:
    racine = next(p for p in [Path.cwd(), *Path.cwd().parents]
                  if (p / "config/pharmasentinel/qlora22_v1.json").is_file())
sys.path.insert(0, str(racine / "src"))

# Cellule 4
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from pharmasupply.pharmasentinel.dataset22 import config22, lire_jsonl, preparer_dataset
from pharmasupply.pharmasentinel.colab22 import verifier_archive_extraite
from pharmasupply.pharmasentinel.gemma_rag import lire
from pharmasupply.pharmasentinel.qlora22 import materiel

config = config22(racine)
if sur_colab:
    verifier_archive_extraite(racine)
dossier = preparer_dataset(racine)
machine = materiel()
executer_gpu = sur_colab and machine["cuda"]
display(pd.DataFrame([machine]))

# Cellule 7
# Lire les partitions sans reconstruire le corpus, les chunks ou les embeddings.
partitions = pd.read_csv(dossier / "partitions.csv")
display(partitions)
train = lire_jsonl(dossier / "train.jsonl")
validation = lire_jsonl(dossier / "validation.jsonl")
test = lire_jsonl(dossier / "test.jsonl")

exemple = next(r for r in train if r["type"] == "taux")
display(Markdown("**Instruction :** " + exemple["question"]))
display(Markdown("**Réponse supervisée :** `" + exemple["completion"][0]["content"] + "`"))
display(pd.DataFrame(train).groupby("type").size().rename("Exemples d'apprentissage").to_frame())

# Cellule 9
# Quantifier la base et définir les petits adaptateurs entraînables.
if executer_gpu:
    import torch
    from peft import LoraConfig
    from transformers import BitsAndBytesConfig
    from pharmasupply.pharmasentinel.qlora22 import charger_modele

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantification = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
    )
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=config["rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], target_modules=config["target_modules"],
        bias="none", revision=config["model_revision"],
    )
    model, tokenizer, infos_modele = charger_modele(config, quantification, lora)
    display(pd.DataFrame([{k: infos_modele[k] for k in ["parametres_entrainables", "parametres_total",
        "pourcentage_entrainable", "memoire_modele_go", "chargement_secondes"]}]))
else:
    display(Markdown("**Chargement des poids et paramètres entraînables : en attente d'un GPU Colab.**"))

# Cellule 11
if executer_gpu:
    from trl import SFTConfig, SFTTrainer
    from pharmasupply.pharmasentinel.qlora22 import entrainer, jeux_sft

    if (dossier / "gpu/entrainement.json").exists():
        model.load_adapter(str(dossier / "gpu/adaptateur_lora"), adapter_name="reprise", is_trainable=False)
        model.set_adapter("reprise")
        infos_entrainement = lire(dossier / "gpu/entrainement.json")
    else:
        train_sft, val_sft = jeux_sft(dossier, tokenizer, config["max_train_length"])
        arguments = SFTConfig(
            output_dir=str(dossier / "gpu/checkpoints"),
            num_train_epochs=config["epochs"], learning_rate=config["learning_rate"],
            per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=config["max_train_length"], completion_only_loss=True, packing=False,
            optim="paged_adamw_8bit", bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            seed=config["seed"], data_seed=config["seed"], logging_steps=1,
            report_to="none", push_to_hub=False,
        )
        trainer = SFTTrainer(model=model, args=arguments, train_dataset=train_sft,
                             eval_dataset=val_sft, processing_class=tokenizer)
        infos_entrainement = entrainer(trainer, dossier, infos_modele)
    display(pd.DataFrame([{k: infos_entrainement[k] for k in
        ["entrainement_secondes", "pic_vram_go", "loss_validation_retenue"]}]))
else:
    display(Markdown("**Entraînement non exécuté : aucun GPU Colab connecté.**"))

# Cellule 12
# Tracer uniquement des mesures réellement produites par le Trainer.
if (dossier / "gpu/loss_history.json").exists():
    historique = pd.DataFrame(lire(dossier / "gpu/loss_history.json"))
    figure, ax = plt.subplots(figsize=(7, 3))
    for colonne, nom in [("loss", "Apprentissage"), ("eval_loss", "Validation")]:
        points = historique.dropna(subset=[colonne])
        ax.plot(points.epoch, points[colonne], marker="o", label=nom)
    ax.set(xlabel="Époque", ylabel="Loss sur la réponse", title="QLoRA — apprentissage et validation")
    ax.legend()
    figure.tight_layout()
    figure.savefig(dossier / "gpu/courbes_loss.png", dpi=150)
    plt.show()
else:
    display(Markdown("Les courbes apparaîtront après l'entraînement. Une baisse de loss ne garantit pas une réponse correctement sourcée."))

# Cellule 14
if executer_gpu and (dossier / "gpu/entrainement.json").exists():
    from pharmasupply.pharmasentinel.qlora22 import comparer, evaluer_predictions, resume_revue

    predictions = comparer(model, tokenizer, test, config, dossier)
    comparaison = evaluer_predictions(test, predictions, dossier)
    display(comparaison)
    relecture = resume_revue(dossier)
    if relecture is not None:
        display(relecture)
    else:
        display(Markdown("**Revue documentaire à compléter :** `gpu/revue_a_completer.csv`. "
                         "Les citations entièrement étayées et les erreurs temporelles confirmées ne sont pas remplacées par de faux scores automatiques."))
else:
    display(Markdown("**Comparaison NF4 original / QLoRA : en attente. Aucun score de fine-tuning disponible.**"))

# Relire les références historiques sans relancer les évaluations précédentes.
historiques = pd.read_csv(racine / config["history_path"] / "comparaison_v1_v2.csv")
display(historiques[["jeu", "version", "correctes", "repondables", "abstentions_appropriees",
                     "sans_reponse", "generation_mediane_secondes"]].round(1))

# Cellule 16
from pharmasupply.pharmasentinel.colab22 import archiver_resultats

if not (dossier / "gpu/entrainement.json").exists():
    display(Markdown("**État : données prêtes, entraînement et évaluation QLoRA en attente du GPU Colab.**"))
elif not (dossier / "gpu/comparaison_nf4_qlora.csv").exists():
    display(Markdown("**État : adaptateur sauvegardé ; comparaison documentaire à exécuter.**"))
else:
    bilan = pd.read_csv(dossier / "gpu/comparaison_nf4_qlora.csv").set_index("condition")
    gain = int(bilan.loc["qlora_nf4", "correctes_reference_stricte"] - bilan.loc["original_nf4", "correctes_reference_stricte"])
    display(Markdown(f"**Écart observé : {gain:+d} réponse(s) correcte(s) selon les références strictes.** "
                     "La revue des citations et dates dans `gpu/revue_a_completer.csv` reste nécessaire avant la conclusion finale."))
archive_resultats = archiver_resultats(dossier)
display(Markdown("**Résultats GPU à télécharger :** " + str(archive_resultats)) if archive_resultats
        else Markdown("**Sauvegarde locale disponible :** partitions, exemples, références, protocole et archive Colab. Aucun adaptateur n'a encore été créé."))
