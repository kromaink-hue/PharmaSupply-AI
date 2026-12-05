"""Collecte immutable des sources et preuves SHA-256."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import requests


def snapshot(session: requests.Session, url: str, path: Path, *, params=None) -> dict:
    """Réutilise une version locale intacte ; ne remplace jamais un snapshot."""
    sidecar = path.with_name(path.name + ".source.json")
    if path.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Source locale modifiée : {path}")
        return meta
    with session.get(url, params=params, timeout=(15, 45)) as response:
        response.raise_for_status()
        body = response.content
        if not body or "text/html" in response.headers.get("Content-Type", "").lower():
            raise ValueError(f"Source vide ou HTML inattendu : {url}")
        meta = {
            "url": response.url,
            "retrieved_at": datetime.now(UTC).isoformat(),
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
            "last_modified_http": response.headers.get("Last-Modified"),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(body)
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    return meta
