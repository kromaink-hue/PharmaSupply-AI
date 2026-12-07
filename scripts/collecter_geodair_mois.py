"""Collecte publique incrémentale et contrôle des agrégats Geod'air contre la V1."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    import sys,json
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from pharmasupply.ingestion.geodair_actualise import update_pollution
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mois', help='AAAA-MM ; sans argument, depuis le dernier mois V1')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    month=pd.Period(args.mois,freq='M') if args.mois else None
    report=update_pollution(args.root,month.start_time if month else None,
                            month.end_time.normalize() if month else None)
    summary=['statut','dernier_fichier_public','dernier_fichier','dernier_mois_candidat',
             'dernier_mois_accepte','mois_actualises','compatible','comparaison','motif','erreur']
    print(json.dumps({k:report[k] for k in summary if k in report},ensure_ascii=False,indent=2))
    raise SystemExit(0 if report['statut']=='compatible' else 2)


if __name__ == '__main__':
    main()
