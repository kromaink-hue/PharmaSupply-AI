"""Veille quotidienne Docker, heure de Paris, état persistant détenu par l'API."""

import logging
import os
import time
from pathlib import Path

from pharmasupply.application.client import ApiClient, ApiError

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    client = ApiClient(Path(os.environ.get("PHARMASUPPLY_ROOT", "/workspace")))
    while True:
        try:
            job_id = client.ensure_daily()
            if job_id:
                logger.info("Synchronisation quotidienne soumise : %s", job_id)
        except ApiError:
            logger.warning("API indisponible ; nouvel essai dans 30 secondes.")
        time.sleep(30)


if __name__ == "__main__":
    main()
