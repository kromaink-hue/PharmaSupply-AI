"""À exécuter dans le conteneur interface : vrais appels et vrais moteurs, sans fixtures."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app.verifier_reel import verifier
from pharmasupply.application.client import ApiClient


def main():
    report = verifier(ROOT, Path("/tmp/parcours_docker25.json"))
    client = ApiClient(ROOT)
    predictions = client.result(report["demand_job"])
    answer = client.result(report["sentinel_job"])
    assert all(r["statut_inference"] == "chronos_ok" for r in predictions["previsions"])
    assert len(predictions["previsions"]) == 6
    assert answer["generation_executee"] and not answer["fine_tuning"]
    report.update(previsions=predictions["previsions"], modele=predictions["provenance"]["configuration"]["model_id"],
                  adaptation=predictions["provenance"]["adapter_version"], reponse=answer,
                  api_url=client.url, execution_dans_conteneur=True)
    print("PHARMASUPPLY_RESULT=" + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
