"""Préparer les jeux et l'archive à envoyer au noyau Colab de VS Code."""

from pathlib import Path

from pharmasupply.pharmasentinel.colab22 import creer_archive
from pharmasupply.pharmasentinel.dataset22 import preparer_dataset

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    print(preparer_dataset(root))
    print(creer_archive(root))
