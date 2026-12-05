"""Liste ciblée des artefacts nécessaires au serveur, sans parcourir les expériences historiques."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from pharmasupply.application.jobs import ecrire, lire
from pharmasupply.pharmademand.donnees_moteur import EngineConfig


def preparer(root=ROOT):
    root = Path(root)
    config = EngineConfig.load(root).values
    rag = lire(root / "config/pharmasentinel/rag21_v2.json")
    pointer_path = root / "data/metadata/pharmasentinel_veille23_courant.json"
    pointer = lire(pointer_path)
    inventory = pd.read_parquet(root / pointer["inventaire"])
    index = root / pointer["index"]
    encoder = lire(index / "manifest.json")["configuration"]["model_path"]
    bundle = root / config["training_bundle"]
    groupes = {
        "Contrat et adaptateur Chronos": [bundle / p for p in ["manifeste.json", "configuration.json", "parametres.json", "execution_gpu/manifeste.json"]]
            + list((root / config["adapter_path"]).glob("*")),
        "Données de prévision": [root / config[k] for k in ["data_path", "calendar_path"]],
        "Gemma GGUF": [root / rag["model_path"]],
        "Encodeur E5": [p for p in (root / encoder).rglob("*") if p.is_file()],
        "Corpus et index courants": [pointer_path, *[root / pointer[k] for k in ["corpus", "inventaire", "registre"]],
                                     *[p for p in index.rglob("*") if p.is_file()]],
        "Originaux documentaires": [root / p for p in inventory.chemin_original.dropna().unique()],
        "Calendrier de projection": [root / "data/raw/vacances_scolaires/par_zones_datagouv/b39dc07a91dd9c9a2f73f93ad90f9d59e9d73ead/vacances_zones.csv"],
    }
    ref_pointer = root / "data/metadata/referentiels27/bdpm_courant.json"
    if ref_pointer.exists():
        groupes["Référentiels officiels de disponibilité"] = [ref_pointer, root / lire(ref_pointer)["fichier"],
            root / "data/metadata/referentiels27/atc3_verifie.json"]
    all_paths = set()
    rows = []
    for name, paths in groupes.items():
        selected = set(p for p in paths if p.is_file())
        missing = [str(p.relative_to(root)) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("Artefacts absents : " + ", ".join(missing[:3]))
        all_paths.update(selected)
        rows.append({"categorie": name, "fichiers": len(selected), "octets": sum(p.stat().st_size for p in selected)})
    # Le bilan référencé par le pointeur est affiché par l'API dès son premier démarrage.
    all_paths.add(root / pointer["dossier"] / "bilan.json")
    folder = root / "reports/deploiement25"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "actifs_a_transferer.txt").write_text("\n".join(sorted(p.relative_to(root).as_posix() for p in all_paths)) + "\n", encoding="utf-8")
    cache = Path.home() / ".cache/huggingface/hub/models--autogluon--chronos-2-small"
    cache_files = [p for p in cache.rglob("*") if p.is_file()]
    rows.append({"categorie": "Cache du modèle de base Chronos (transfert séparé)", "fichiers": len(cache_files),
                 "octets": sum(p.stat().st_size for p in cache_files)})
    report = {"groupes": rows, "fichiers_projet": len(all_paths), "cache_chronos_present": bool(cache_files),
              "transfert_execute": False, "dimensionnement_propose": {"architecture": "x86_64 Linux CPU",
              "vCPU": 4, "RAM_Gio": 16, "SSD_Go": 80, "nature": "Proposition à valider sur le serveur, sans benchmark distant"}}
    ecrire(folder / "actifs.json", report)
    print(json.dumps(rows, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    preparer()
