"""Empreinte du serveur Linux construit pour l'image, sans modifier le manifeste Windows."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.server.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.write_text(json.dumps({"plateforme": "Linux CPU", "llama_commit":
        "cd959bae99ff4bed22bef2604f45241c09bbb8c8", "fichiers": {str(args.server): digest}}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
