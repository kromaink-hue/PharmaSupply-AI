"""Collecte bornee d'un mois public Geod'air, fichiers bruts immuables."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from telecharger_geodair_brut import already_present, save_response_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mois', required=True, help='AAAA-MM')
    args = parser.parse_args()
    month = pd.Period(args.mois, freq='M')
    root = Path(__file__).resolve().parents[1]
    base = ('https://ineris.s3.rbx.io.cloud.ovh.net/lcsqa/'
            'concentrations-de-polluants-atmospheriques-reglementes/temps-reel/')

    def download(day):
        name = f'FR_E2_{day:%Y-%m-%d}.csv'
        target = root/'data/raw/geodair/temps_reel'/str(day.year)/name
        if already_present(target):
            return name
        url = f'{base}{day.year}/{name}'
        with requests.Session() as session:
            response = session.get(url,stream=True,timeout=(15,60))
            save_response_raw(response,target,url,{'nature':'mesures_horaires_flux_E2','lot':str(month)})
        return name

    with ThreadPoolExecutor(max_workers=3) as executor:
        for name in executor.map(download,pd.date_range(month.start_time,month.end_time,freq='D')):
            print(name,flush=True)


if __name__ == '__main__':
    main()
