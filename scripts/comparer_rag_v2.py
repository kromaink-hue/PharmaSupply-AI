"""Reprendre la comparaison isolée V1/V2 sans modifier la baseline."""

from pathlib import Path

from pharmasupply.pharmasentinel.experience_v2 import configuration, executer

if __name__=='__main__':
    print(executer(configuration(Path(__file__).resolve().parents[1]),progress=True))
