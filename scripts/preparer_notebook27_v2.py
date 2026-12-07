"""Créer le notebook 27 local et vérifier ses cellules Python, sans entraînement."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import uuid

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args();root=args.root.resolve();code=Path(__file__).resolve().parents[1]
target=root/'notebooks/27_experimentation_chronos2_lora_v2_pollens.ipynb'
if target.exists():raise FileExistsError('Le notebook 27 existe déjà : aucune réécriture automatique')
cells=[]
def md(text):cells.append({'cell_type':'markdown','id':uuid.uuid4().hex[:8],'metadata':{},'source':text.strip().splitlines(keepends=True)})
def py(text):cells.append({'cell_type':'code','id':uuid.uuid4().hex[:8],'metadata':{},'source':text.strip().splitlines(keepends=True),'execution_count':None,'outputs':[]})

md('''# 27 — Chronos-2 Small + LoRA V2 : expérimentation pollen

**Statut : préparation uniquement. Aucun entraînement, aucune inférence, aucun changement de production.**

Objectif : comparer les dix covariables V1 aux mêmes dix entrées enrichies des trois séries historiques RNSA, sur des classes et des origines strictement appariées. Le profil `v2_pollen_13` est distinct du profil étendu historique à seize covariables.

Ce carnet prépare des configurations, une copie isolée des entrées natives et un plan de backtest. Il ne crée aucun adaptateur et ne calcule aucun score. Les sorties enregistrées ont été produites par exécution des cellules avec Python, hors noyau Jupyter ; elles décrivent les données et les contrôles, pas les performances d'un modèle.''')
py('''from pathlib import Path
import json, sys
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    display = print

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "data/processed/chronos16_20261108T175836227761Z").is_dir())
CODE = next(p for p in [ROOT / "tmp/actualisation_covariables", ROOT]
            if (p / "src/pharmasupply/pharmademand/chronos_v2_preparation.py").is_file())
sys.path.insert(0, str(CODE / "src"))
from pharmasupply.pharmademand.chronos_v2_preparation import load_config, prepare, protected_files
CONFIG = load_config(CODE)
assert CONFIG["allow_training"] is False
assert CONFIG["allow_production_activation"] is False
print("Préparation locale — entraînement et activation désactivés.")''')
md('''## 1. Profil expérimental et référence

La V1 active reste la LoRA fenêtre 12 mois ; l'adaptateur V1 fenêtre 24 est la référence secondaire. Les deux ont été entraînés sans pollen. La future V2 repartira du **même modèle de fond figé**, avec le même budget et le même jeu d'entraînement, en ajoutant uniquement trois covariables.

Les covariables polliniques restent des observations passées. Seules les cinq variables calendaires sont connues dans le futur.''')
py('''ACTIVE = json.loads((ROOT / CONFIG["v1_config"]).read_text(encoding="utf-8"))
variables = ACTIVE["covariates"] + CONFIG["profiles"]["pollen_covariates"]
display(pd.DataFrame({"variable": variables,
                      "profil": ["V1 et V2"] * 10 + ["V2 seulement"] * 3,
                      "future_connue": [v in ACTIVE["known_future_covariates"] for v in variables]}))
display(pd.DataFrame([{"réglage": key, "valeur": str(CONFIG["training"][key])}
                     for key in ["initialization", "learning_rate", "num_steps", "batch_size", "seed", "lora_r", "lora_alpha"]]))''')
md('''## 2. Séries polliniques et transformations conservées

Les variables sont `rnsa__graminee__moyenne_90`, `rnsa__betula__moyenne_90` et `rnsa__ambrosia__moyenne_90`.

Le `Total` quotidien fourni par les CSV est conservé. Les jours en conflit, négatifs ou invalides sont manquants. Chaque station doit avoir au moins 90 % des jours renseignés d'un mois clos ; on moyenne ses jours utilisables, puis les stations retenues à poids égaux. Les **540 comparaisons** précédentes sont réutilisées. La correspondance du socle actuel avec ces valeurs validées est à nouveau contrôlée.

Pour Chronos, les valeurs agrégées sont fournies **brutes en float32**, avec sa normalisation interne native. Les scalers `log1p/RobustScaler` des GRU ne sont pas appliqués à ce profil Chronos. Les absences restent NaN ; aucun pollen futur, zéro artificiel ou observation Atmo ne les remplace.

L'unité physique des exports historiques reste non confirmée ; les étiquettes de comptage du projet sont conservées sans conversion. Une expérimentation numérique sur ces mêmes archives ne constitue pas une validation de leur unité physique.''')
py('''PREPARATION = prepare(ROOT, CODE)
OUT = Path(PREPARATION["sortie"])
print(PREPARATION["statut"])
print("Validation historique réutilisée :", PREPARATION["validation_mensuelle"])
print("Bundle expérimental isolé créé ; aucun poids copié ou modifié.")''')
md('''## 3. Périodes communes et couverture réelle

Le socle pharmaceutique national est celui utilisé par la V1. La couverture ci-dessous décrit les valeurs réellement présentes, sans assimiler une absence à une valeur nulle.

**Deux archives distinctes :** les CSV historiques du projet possèdent des observations jusqu'en décembre 2024 ; le ZIP quotidien XLS récemment collecté s'arrête au 27 mai 2024. Ce carnet utilise les séries des CSV qui ont servi aux expériences historiques. Il n'étend pas l'archive XLS et ne fusionne pas les deux sources.''')
py('''display(pd.read_csv(OUT / "couverture_pharmaceutique.csv"))
display(pd.DataFrame(PREPARATION["couverture_pollen"]))
print("Mois où les trois séries RNSA sont simultanément renseignées :",
      PREPARATION["mois_pollen_3_simultanement"])''')
md('''## 4. Protocole temporel V1 contre V2

| Étape | Règle fixée avant tout entraînement |
|---|---|
| Entraînement | Cohorte H6 de la V1, cibles jusqu'à décembre 2021, mêmes seize classes ; aucun filtrage supplémentaire selon les manques pollen |
| Disponibilité de l'entraînement | Gel du 30 avril 2022 à 22 h UTC ; retard Medic'AM de trois mois comme la V1 |
| Validation | Cibles mai 2022–avril 2023 ; origines communes aux horizons 1/3/6 ; aucun échantillon d'entraînement partagé |
| Gel de sélection | 31 août 2023 à 22 h UTC, après disponibilité conventionnelle des dernières cibles de validation |
| Test historique | Première origine août 2023 ; dernières cibles décembre 2024 ; toutes les origines sont postérieures au gel de sélection |
| Appariement | Même classe ATC3, origine, horizon et fenêtre ; mêmes cibles et même historique pharmaceutique |

Il s'agit d'un **rolling-origin mensuel à poids figés** : la V1 existante est réutilisée et chaque future V2 est entraînée une seule fois sur sa cohorte fixe. Aucun réentraînement par pli n'est prévu. Le profil de covariables est la seule différence planifiée. Fenêtre 12 principale, fenêtre 24 secondaire ; budget de 200 étapes, même graine et mêmes réglages LoRA.

Les horizons partagent les mêmes origines. Leur première et dernière cible peuvent donc différer : on ne prolonge pas artificiellement les horizons courts en leur donnant davantage d'origines.''')
py('''PLAN = pd.read_parquet(OUT / "plan_backtest_apparie.parquet")
display(pd.read_csv(OUT / "cohortes_comparaison.csv"))
display(PLAN.groupby(["split", "context_length", "horizon"])
        .agg(cible_debut=("target_month", "min"), cible_fin=("target_month", "max"),
             exemples=("atc3", "size")).reset_index())
assert not PLAN.duplicated(CONFIG["backtest"]["pairing_keys"] + ["split"]).any()
freeze = pd.Timestamp(CONFIG["validation"]["selection_freeze"])
assert PLAN.loc[PLAN["split"].eq("test_historique"), "origin_available_at"].ge(freeze).all()''')
md('''## 5. Couverture pollen et analyse future appariée

La cohorte principale conserve toutes les origines pharmaceutiques communes : les absences pollen ne doivent pas rendre la comparaison V1/V2 inéquitable. Deux strates descriptives sont préenregistrées : les trois pollens présents au mois d'origine, et les trois pollens renseignés sur toute la fenêtre. Leur nombre réel est affiché ; une strate vide n'est pas remplacée par un seuil choisi après les résultats.

Les scores seront calculés ultérieurement seulement : MAE, WAPE si son dénominateur est non nul, et écarts appariés par classe et horizon. R06A sera présenté explicitement au sein des seize classes. Aucun gain, aucune significativité et aucun WAPE ne sont calculés dans ce carnet.''')
py('''coverage_columns = [v + "_context_fraction" for v in CONFIG["profiles"]["pollen_covariates"]]
display(PLAN.groupby(["split", "context_length"])[coverage_columns].agg(["min", "median", "max"]))
print("Prévisions produites : 0 ; scores calculés : 0.")''')
md('''## 6. Contrôle des entrées Chronos natives

Le constructeur existant est réutilisé sur une copie séparée des fichiers de préparation, avec un nouveau profil `v2_pollen_13`. Le carnet vérifie l'identité des cibles V1/V2 et des tailles de cohorte, le passage de 10 à 13 covariables, et le masquage des six mois futurs de pollen dans les entrées d'entraînement.

Construire ces tableaux n'exécute ni le modèle ni un entraînement. Le script d'entraînement V1 comporte un profil essentiel fixé ; un futur runner V2 devra passer explicitement le nouveau profil, charger le modèle de fond figé et écrire exclusivement dans le dossier expérimental.''')
py('''display(pd.DataFrame(PREPARATION["controle_entrees_natives"]))
assert protected_files(ROOT, ACTIVE) == PREPARATION["actifs_v1_sha256"]
assert PREPARATION["v1_inchangee"]
assert not PREPARATION["entrainement_execute"]
assert not PREPARATION["inference_executee"]
print("Configurations V1, socle pharmaceutique et deux adaptateurs V1 inchangés.")''')
md('''## 7. Limites et conditions avant une future V2

- Les dates de publication et les vintages historiques ne sont pas reconstitués : disponibilité à fin de mois selon la convention V1, pas preuve d'une disponibilité réelle. Une sensibilité à un mois supplémentaire de retard pollen devra être présentée séparément et appariée pour les deux variantes.
- Les séries s'arrêtent en 2024. Cette expérience historique ne résout pas l'utilisation du pollen pour une prévision actualisée en 2026.
- Atmo fournit des estimations/prévisions communales modélisées et des indices ordinaux. Leur équivalence avec les CSV des capteurs n'est pas démontrée ; aucun remplacement ni transfert de domaine n'est appliqué.
- Les données et résultats historiques ont déjà été examinés. Ce test n'est pas présenté comme un holdout totalement inédit. Chronos est également postérieur aux origines historiques : c'est une analyse rétrospective, pas un déploiement prospectif simulé fidèle.

**Avant entraînement :** autorisation explicite, gel de cette configuration et de ses empreintes, contrôle du runner expérimental, même cohorte/cibles/budget que la V1, entrées pollen futures masquées, sorties isolées. Aucune commande d'entraînement n'est fournie ou exécutée ici.

**Avant un usage actuel :** confirmation de l'unité physique et de la quantité temporelle par le producteur, source récente compatible ou transfert Atmo séparément démontré, validation du modèle et autorisation de déploiement. Les unités non confirmées restent affichées comme telles.

Sources : [documentation de l'archive RNSA](https://www.data.gouv.fr/datasets/donnees-historiques-de-surveillance-des-pollens-et-des-moisissures) ; [méthodologie Atmo](https://www.atmo-france.org/sites/federation/files/medias/documents/2025-04/note_methodologie_previsions_pollens_2_avril_2025.pdf).''')
py('''print("Configuration :", "config/pharmademand/experiments/chronos2_small_lora_v2_pollen.json")
print("Sorties de préparation :", OUT.relative_to(ROOT))
display(pd.DataFrame({"limitation": PREPARATION["limites"]}))
print("Statut final : préparation seule. Une V2 n'existe pas encore comme modèle entraîné.")''')

namespace={'__name__':'notebook27_preparation'};order=0
for cell in cells:
    if cell['cell_type']!='code':continue
    order+=1;outputs=[];stream=io.StringIO()
    def capture_display(value):
        data={'text/plain':repr(value)}
        if hasattr(value,'to_html'):data['text/html']=value.to_html()
        outputs.append({'output_type':'display_data','data':data,'metadata':{}})
    namespace['display']=capture_display
    with contextlib.redirect_stdout(stream):
        exec(compile(''.join(cell['source']),f'notebook27_cellule_{order}','exec'),namespace)
    if stream.getvalue():outputs.insert(0,{'output_type':'stream','name':'stdout','text':stream.getvalue().splitlines(keepends=True)})
    cell['execution_count']=order;cell['outputs']=outputs
notebook={'nbformat':4,'nbformat_minor':5,'metadata':{
    'kernelspec':{'display_name':'Python 3 (PharmaSupply)','language':'python','name':'python3'},
    'language_info':{'name':'python','version':sys.version.split()[0]},
    'pharmasupply':{'execution_verification':'Python exec, sans noyau Jupyter','training_executed':False}},'cells':cells}
target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
export=code/'notebook_code/27_experimentation_chronos2_lora_v2_pollens/code.py';export.parent.mkdir(parents=True,exist_ok=True)
export.write_text('\n\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code')+'\n',encoding='utf-8')
print('Notebook local :',target)
print('Cellules Python vérifiées :',order,'; entraînement : non')
print('Sortie de préparation :',namespace['OUT'])
