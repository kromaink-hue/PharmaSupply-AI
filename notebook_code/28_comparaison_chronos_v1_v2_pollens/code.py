

# Chronos V1 et V2 avec pollen

# Cellule 1
from pathlib import Path
import base64, hashlib, json
import pandas as pd

# Fonctionne depuis la racine du projet ou son dossier notebooks.
ROOT = Path.cwd().resolve()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
RESULT = ROOT / 'data/processed/comparaison_v2_pollen/57fe23111dc743388ea245663902a8e8'
report = json.loads((RESULT / 'rapport_import_comparaison.json').read_text(encoding='utf-8'))
scores = pd.read_csv(RESULT / 'comparaison_scores.csv')
test = scores[scores['split'].eq('test_historique')].copy()
assert report['V1_unchanged'] and report['exported_metrics_reproduced']
assert report['test_paired_cases'] == 1056
assert not report['training_executed_locally'] and not report['inference_executed_locally']
pd.set_option('display.max_rows', 110)
pd.set_option('display.max_columns', 20)
pd.set_option('display.float_format', lambda x: f'{x:,.4f}')
print('Résultats locaux :', RESULT.relative_to(ROOT))

## Protocole apparié repris du notebook 27
### Conditions de comparaison

# Cellule 2
print('SHA-256 ZIP :', report['integrity']['archive_sha256'])
print('Fichiers internes vérifiés :', report['integrity']['internal_hashes_verified'])
print('SHA externe disponible :', report['integrity']['external_sha256_present'])
display(pd.DataFrame(report['models']))
print('V1 active conservée :', report['V1_unchanged'])
print('Aucune inférence locale ; prédictions réutilisées :', report['predictions_reused'])

## Résultats par classe, horizon et fenêtre

# Cellule 3
columns = ['window','horizon','atc3','MAE_V1','MAE_V2','delta_MAE_V2_moins_V1',
           'WAPE_V1','WAPE_V2','delta_WAPE_V2_moins_V1','gagnant_WAPE']
display(test[test.atc3.eq('GLOBAL')][columns].sort_values(['window','horizon']))
display({'image/png': base64.b64encode((RESULT / 'global_R06A_wape.png').read_bytes()).decode()}, raw=True)

# Cellule 4
display(pd.read_csv(RESULT / 'matrice_gagnants.csv', header=[0, 1], index_col=0))
display(pd.read_csv(RESULT / 'bilan_par_classe.csv'))
display({'image/png': base64.b64encode((RESULT / 'ecarts_wape_16_classes.png').read_bytes()).decode()}, raw=True)

# Cellule 5
for window in [12, 24]:
    for horizon in [1, 3, 6]:
        print(f'Fenêtre {window} mois — horizon {horizon} mois ; WAPE en %, écart en points')
        subset = test[test.window.eq(window) & test.horizon.eq(horizon) & ~test.atc3.eq('GLOBAL')]
        display(subset[columns].sort_values('atc3').reset_index(drop=True))

## Focus R06A — antihistaminiques systémiques

# Cellule 6
r06 = test[test.atc3.eq('R06A')].sort_values(['window','horizon'])
display(r06[columns + ['origines_V2_meilleure','origines_V1_meilleure','origines_egalite']])
display({'image/png': base64.b64encode((RESULT / 'R06A_par_origine.png').read_bytes()).decode()}, raw=True)
## Un gain global, des écarts entre classes

