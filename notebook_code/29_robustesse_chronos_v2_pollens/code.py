

# Sensibilité à la disponibilité du pollen

# Cellule 1
from pathlib import Path
import base64, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path.cwd().resolve()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
RESULT = ROOT / 'data/processed/chronos_v2_robustesse29/630f27dbba2bc1d2'
scores = pd.read_csv(RESULT / 'scores_robustesse.csv')
coverage = pd.read_csv(RESULT / 'couverture_pollen.csv')
report = json.loads((RESULT / 'rapport_robustesse.json').read_text(encoding='utf-8'))
SCENARIOS = ['pollen_complet', 'retard_1_mois', 'pollen_absent']
LABELS = {'pollen_complet': 'V2 pollen complet', 'retard_1_mois': 'V2 retard +1 mois', 'pollen_absent': 'V2 pollen absent'}
pd.set_option('display.max_columns', 20)
pd.set_option('display.max_rows', 110)
pd.set_option('display.float_format', lambda x: f'{x:,.4f}')

def show_plot(fig, name):
    fig.tight_layout()
    destination = RESULT / name
    fig.savefig(destination, dpi=160, bbox_inches='tight')
    plt.close(fig)
    display({'image/png': base64.b64encode(destination.read_bytes()).decode()}, raw=True)

print('Résultats expérimentaux :', RESULT.relative_to(ROOT))

## Préparation : disponibilité et valeurs manquantes
### Conditions de comparaison

# Cellule 2
coverage_summary = coverage.groupby(['scenario','window']).agg(
    nombre_series=('variable','size'),
    observations_par_serie_min=('observations_disponibles','min'),
    observations_par_serie_max=('observations_disponibles','max'),
    couverture_min=('couverture','min'), couverture_max=('couverture','max'))
display(coverage_summary)
print('Chaque série correspond à une classe, une origine et un taxon.')
print('Retard : 11/12 ou 23/24 mois conservés. Absence : aucun mois pollinique observé.')

## Comparaison globale : MAE et WAPE

# Cellule 3
metric_columns = ['scenario','window','horizon','MAE_V1','MAE_V2','WAPE_V1','WAPE_V2',
                  'delta_WAPE_V2_moins_V1','delta_WAPE_vs_V2_complete']
global_scores = scores[scores.atc3.eq('GLOBAL')].sort_values(['window','horizon','scenario'])
display(global_scores[metric_columns].reset_index(drop=True))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#355c7d', '#2a9d8f', '#e9a83b', '#b94e48']
for ax, atc in zip(axes, ['GLOBAL', 'R06A']):
    group = scores[scores.atc3.eq(atc)]
    base = group[group.scenario.eq('pollen_complet')].sort_values(['window','horizon'])
    x = np.arange(6)
    width = .2
    ax.bar(x - 1.5*width, base.WAPE_V1, width, label='V1 sans pollen', color=colors[0])
    for i, scenario in enumerate(SCENARIOS):
        part = group[group.scenario.eq(scenario)].sort_values(['window','horizon'])
        ax.bar(x + (i-.5)*width, part.WAPE_V2, width, label=LABELS[scenario], color=colors[i+1])
    ax.set_xticks(x, [f'W{w} / H{h}' for w,h in zip(base.window,base.horizon)], rotation=25)
    ax.set(title=atc, ylabel='WAPE (%)')
    ax.legend(fontsize=8)
fig.suptitle('Disponibilité du pollen : performances historiques appariées')
show_plot(fig, 'global_R06A_robustesse.png')

## Les 16 classes : gains, pertes et amplitude

# Cellule 4
classes = scores[~scores.atc3.eq('GLOBAL')].copy()
counts = classes.groupby(['scenario','window','horizon','gagnant_WAPE']).size().unstack('gagnant_WAPE', fill_value=0)
display(counts)

for column, reference_label, filename in [
    ('delta_WAPE_V2_moins_V1', 'V1', 'ecarts_16_classes_vs_V1.png'),
    ('delta_WAPE_vs_V2_complete', 'V2 complète', 'ecarts_16_classes_vs_V2_complete.png')]:
    parts = classes[classes.scenario.ne('pollen_complet')]
    limit = max(float(parts[column].abs().max()), .001)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), layout='constrained')
    for ax, scenario in zip(axes, SCENARIOS[1:]):
        matrix = parts[parts.scenario.eq(scenario)].pivot(index='atc3', columns=['window','horizon'], values=column).sort_index()
        im = ax.imshow(matrix.to_numpy(), aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set_xticks(range(6), [f'W{w}/H{h}' for w,h in matrix.columns], rotation=30)
        ax.set_yticks(range(16), matrix.index)
        ax.set_title(LABELS[scenario])
        for i in range(16):
            for j in range(6):
                value = matrix.iloc[i,j]
                ax.text(j,i,f'{value:+.3f}',ha='center',va='center',fontsize=8,
                        color='white' if abs(value) > .65*limit else 'black')
    fig.colorbar(im, ax=list(axes), label=f'Écart WAPE par rapport à {reference_label} (points)', shrink=.8)
    fig.suptitle(f'16 classes — scénario V2 moins {reference_label}')
    # Les axes contraints sont ajustés par matplotlib lors de l'export.
    destination = RESULT / filename
    fig.savefig(destination, dpi=160, bbox_inches='tight')
    plt.close(fig)
    display({'image/png': base64.b64encode(destination.read_bytes()).decode()}, raw=True)

# Cellule 5
for window in [12,24]:
    for horizon in [1,3,6]:
        subset = classes[classes.window.eq(window) & classes.horizon.eq(horizon)]
        detail = subset[subset.scenario.eq('pollen_complet')].set_index('atc3')[['MAE_V1','WAPE_V1']]
        for scenario in SCENARIOS:
            part = subset[subset.scenario.eq(scenario)].set_index('atc3')[['MAE_V2','WAPE_V2','gagnant_WAPE']]
            detail = detail.join(part.add_suffix('_'+scenario), validate='one_to_one')
        print(f'Fenêtre {window} mois, horizon {horizon} mois — MAE en boîtes ; WAPE en %')
        display(detail.sort_index())

degradations = classes[classes.scenario.ne('pollen_complet')].sort_values('delta_WAPE_vs_V2_complete', ascending=False)
print('Dix plus fortes dégradations par rapport à V2 complète (points de WAPE)')
display(degradations[['scenario','window','horizon','atc3','WAPE_V1','WAPE_V2',
                     'delta_WAPE_V2_moins_V1','delta_WAPE_vs_V2_complete']].head(10))

## R06A : une sensibilité différente selon l'horizon

# Cellule 6
r06 = scores[scores.atc3.eq('R06A')].sort_values(['window','horizon','scenario'])
display(r06[metric_columns + ['origines_V2_meilleure','origines_V1_meilleure','origines_egalite']].reset_index(drop=True))
## Une robustesse différente selon le scénario

