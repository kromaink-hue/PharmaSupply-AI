"""Récupération HTTPS de l'archive officielle au commit prévu, sans protocole Git."""

import argparse
import hashlib
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

COMMIT = "cd959bae99ff4bed22bef2604f45241c09bbb8c8"
URL = "https://codeload.github.com/ggml-org/llama.cpp/legacy.tar.gz/" + COMMIT


def telecharger(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Le dossier de sources doit être nouveau.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        temporary = Path(temporary)
        archive = temporary / "source.tar.gz"
        for attempt in range(3):
            try:
                request = urllib.request.Request(URL, headers={"User-Agent": "PharmaSupply-AI/deployment"})
                size = 0
                with urllib.request.urlopen(request, timeout=180) as response, archive.open("wb") as stream:
                    while block := response.read(1024 * 1024):
                        stream.write(block)
                        size += len(block)
                        if size % (10 * 1024 * 1024) == 0:
                            print("Sources téléchargées :", size // 1048576, "Mio", flush=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        with tarfile.open(archive, "r:gz") as source:
            roots = {Path(member.name).parts[0] for member in source.getmembers()}
            if len(roots) != 1:
                raise ValueError("Archive de sources inattendue.")
            root_name = next(iter(roots))
            if not root_name.startswith("ggml-org-llama.cpp-" + COMMIT[:7]):
                raise ValueError("Révision de l'archive inattendue.")
            source.extractall(temporary / "extraction", filter="data")
        (temporary / "extraction" / root_name).rename(destination)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print("Sources officielles", COMMIT, "archive SHA-256", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", required=True, type=Path)
    telecharger(parser.parse_args().destination)
