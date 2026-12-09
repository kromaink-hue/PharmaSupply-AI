"""Clé locale partagée par l'API et ses clients, absente du code et des journaux."""

import os
import secrets
from pathlib import Path


def key_path(root: Path | str) -> Path:
    return Path(
        os.environ.get(
            "PHARMASUPPLY_API_KEY_FILE", Path(root) / "data/metadata/application24_api.key"
        )
    )


def api_key(root: Path | str, create: bool = False) -> str:
    """Lire la clé existante, ou la créer uniquement sur demande explicite."""
    if os.environ.get("PHARMASUPPLY_API_KEY"):
        return os.environ["PHARMASUPPLY_API_KEY"]
    path = key_path(root)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(secrets.token_urlsafe(32))
    return path.read_text(encoding="utf-8").strip()
