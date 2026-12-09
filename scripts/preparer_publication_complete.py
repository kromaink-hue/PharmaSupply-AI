"""Préparer une copie publique du code versionné, sans toucher aux notebooks locaux."""

import json
import re
import subprocess
from pathlib import Path

from verifier_publication18c import SIGNATURES, private_path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tmp/publication_complete"


def nettoyer(text):
    # Retirer les racines personnelles uniquement dans la copie publique.
    return re.sub(r'C:[/\\]Users[/\\][^/\\\s\"\']+', '~', text, flags=re.I)


def preparer():
    # Réutiliser la sélection Git et les exports Python déjà préparés.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT
    ).decode("utf-8").split("\0")
    paths = [
        name for name in tracked
        if name and not private_path(name)
        and name != "docs/parcours_notebooks.md"
    ]
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in paths:
        source = ROOT / name
        content = nettoyer(source.read_text(encoding="utf-8-sig"))
        if name == "README.md":
            content = content.replace(
                "Le [parcours des notebooks](docs/parcours_notebooks.md) recense les carnets conservés et les retraits justifiés. ", ""
            )
        # Garde de publication existante : ne jamais copier une signature de secret.
        if any(re.search(pattern, content.encode("utf-8")) for pattern in SIGNATURES):
            raise ValueError(f"Publication refusée : {name}")
        dest = TARGET / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    expected = set(paths)
    # Retirer uniquement les fichiers périmés d'une précédente copie publique.
    for dest in TARGET.rglob("*"):
        if dest.is_file() and dest.relative_to(TARGET).as_posix() not in expected:
            dest.unlink()
    manifest = json.loads((TARGET / "notebook_code/manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "copie_publique": str(TARGET),
        "fichiers": len(paths),
        "exports_notebooks": len(manifest),
        "notebooks_locaux_modifies": False,
        "push": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    preparer()
