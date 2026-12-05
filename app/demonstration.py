"""Démonstration réelle des services, réutilisable depuis le notebook 24."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmasupply.application.jobs import ecrire
from pharmasupply.application.client import ApiClient


def lancer(root=ROOT):
    manager = ApiClient(root)
    coverage = manager.catalogue(["R06A", "J01C"], [1, 3, 6])
    demand = manager.submit("demand", {"origine": coverage["origine_max"], "classes": ["R06A", "J01C"], "horizons": [1, 3, 6]})
    sentinel = manager.submit("sentinel", {"question": "Que dit le bulletin du 2 décembre 2026 sur la grippe ?"})
    absent = manager.submit("sentinel", {"question": "Combien de boîtes sont disponibles dans ma pharmacie aujourd'hui ?"})
    veille = manager.submit("veille", {"declencheur": "demonstration"})
    result = {"demand": demand, "sentinel": sentinel, "absence_preuve": absent, "veille": veille}
    ecrire(Path(root) / "reports/application24/demonstration.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attendre", action="store_true")
    args = parser.parse_args()
    ids = lancer()
    print(ids, flush=True)
    if args.attendre:
        manager = ApiClient(ROOT)
        for service, job_id in ids.items():
            print(service, manager.wait(job_id)["statut"], flush=True)
