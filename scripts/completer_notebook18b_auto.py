"""Point d'entree conserve pour le notebook PharmaSupply AI 18b."""
import argparse
from pathlib import Path
from generer_notebook18b import execute
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();execute(a.root,a.run)
