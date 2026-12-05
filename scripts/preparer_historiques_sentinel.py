"""Prepare les sources locales auditees, sans entrainement ni ecrasement des lots."""
from datetime import UTC, datetime
import json
from pathlib import Path
import warnings

import pandas as pd

from pharmasupply.ingestion.sentinel_histories import (
    collect_pollen, collect_pollution, collect_spf, collect_weather, finalize_batch,
)
from pharmasupply.schemas.signals import validate_signals


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'data/processed'/('sentinel_histories_'+datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir()
    print(out, flush=True)
    stages = [('meteo',collect_weather), ('spf',collect_spf),
              ('pollen',collect_pollen), ('pollution',collect_pollution)]
    try:
        for name, func in stages:
            print('START '+name, flush=True)
            with warnings.catch_warnings():
                # Avertissement de mise en forme, sans effet sur les valeurs lues.
                warnings.filterwarnings('ignore', message='Workbook contains no default style',
                                        category=UserWarning, module='openpyxl')
                rows, audit, proofs = func(root)
            validate_signals(pd.DataFrame(rows)).to_parquet(out/f'{name}.parquet', index=False)
            for suffix, obj in [('audit',audit), ('sources',proofs)]:
                (out/f'{name}_{suffix}.json').write_text(
                    json.dumps(obj,ensure_ascii=False,indent=2), encoding='utf-8')
            print('DONE '+name, flush=True)
        finalize_batch(root, out)
    except Exception as error:
        (out/'quality.json').write_text(json.dumps({'status':'failed', 'error_type':type(error).__name__,
                                                   'training_executed':False}),encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
