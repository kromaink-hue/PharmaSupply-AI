from pathlib import Path
import json, sys
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    display = print

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "data/processed/chronos16_20261108T175836227761Z").is_dir())
CODE = next(p for p in [ROOT / "tmp/actualisation_covariables", ROOT]
            if (p / "src/pharmasupply/pharmademand/chronos_v2_preparation.py").is_file())
sys.path.insert(0, str(CODE / "src"))
from pharmasupply.pharmademand.chronos_v2_preparation import load_config, prepare, protected_files
CONFIG = load_config(CODE)
assert CONFIG["allow_training"] is False
assert CONFIG["allow_production_activation"] is False
print("Préparation locale — entraînement et activation désactivés.")

ACTIVE = json.loads((ROOT / CONFIG["v1_config"]).read_text(encoding="utf-8"))
variables = ACTIVE["covariates"] + CONFIG["profiles"]["pollen_covariates"]
display(pd.DataFrame({"variable": variables,
                      "profil": ["V1 et V2"] * 10 + ["V2 seulement"] * 3,
                      "future_connue": [v in ACTIVE["known_future_covariates"] for v in variables]}))
display(pd.DataFrame([{"réglage": key, "valeur": str(CONFIG["training"][key])}
                     for key in ["initialization", "learning_rate", "num_steps", "batch_size", "seed", "lora_r", "lora_alpha"]]))

PREPARATION = prepare(ROOT, CODE)
OUT = Path(PREPARATION["sortie"])
print(PREPARATION["statut"])
print("Validation historique réutilisée :", PREPARATION["validation_mensuelle"])
print("Bundle expérimental isolé créé ; aucun poids copié ou modifié.")

display(pd.read_csv(OUT / "couverture_pharmaceutique.csv"))
display(pd.DataFrame(PREPARATION["couverture_pollen"]))
print("Mois où les trois séries RNSA sont simultanément renseignées :",
      PREPARATION["mois_pollen_3_simultanement"])

PLAN = pd.read_parquet(OUT / "plan_backtest_apparie.parquet")
display(pd.read_csv(OUT / "cohortes_comparaison.csv"))
display(PLAN.groupby(["split", "context_length", "horizon"])
        .agg(cible_debut=("target_month", "min"), cible_fin=("target_month", "max"),
             exemples=("atc3", "size")).reset_index())
assert not PLAN.duplicated(CONFIG["backtest"]["pairing_keys"] + ["split"]).any()
freeze = pd.Timestamp(CONFIG["validation"]["selection_freeze"])
assert PLAN.loc[PLAN["split"].eq("test_historique"), "origin_available_at"].ge(freeze).all()

coverage_columns = [v + "_context_fraction" for v in CONFIG["profiles"]["pollen_covariates"]]
display(PLAN.groupby(["split", "context_length"])[coverage_columns].agg(["min", "median", "max"]))
print("Prévisions produites : 0 ; scores calculés : 0.")

display(pd.DataFrame(PREPARATION["controle_entrees_natives"]))
assert protected_files(ROOT, ACTIVE) == PREPARATION["actifs_v1_sha256"]
assert PREPARATION["v1_inchangee"]
assert not PREPARATION["entrainement_execute"]
assert not PREPARATION["inference_executee"]
print("Configurations V1, socle pharmaceutique et deux adaptateurs V1 inchangés.")

print("Configuration :", "config/pharmademand/experiments/chronos2_small_lora_v2_pollen.json")
print("Sorties de préparation :", OUT.relative_to(ROOT))
display(pd.DataFrame({"limitation": PREPARATION["limites"]}))
print("Statut final : préparation seule. Une V2 n'existe pas encore comme modèle entraîné.")
