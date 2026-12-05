"""Lancer ou reprendre la baseline sans recalculer les embeddings du corpus."""

from pathlib import Path

from pharmasupply.pharmasentinel.gemma_rag import charger_configuration, executer_experience

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    print(executer_experience(charger_configuration(root),progress=True))
