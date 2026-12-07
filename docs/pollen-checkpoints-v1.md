# Pollen : checkpoints et compatibilité vérifiés

## Chronos-2 + LoRA

Les notebooks originaux et le code exporté de l'étape 16, le script réellement
exécuté et le manifeste GPU concordent : **deux adaptations**, fenêtres 12 et
24 mois, toutes deux sur le profil `essentielle`. Celui-ci contient dix
covariables : cinq calendaires, grippe et diarrhée Sentinelles, température,
NO₂ et PM2.5. R06A est une des seize séries ATC3 de ce modèle partagé.

Le profil `etendue` est défini dans les paramètres de préparation, avec trois
variables RNSA et trois variables SPF supplémentaires. Sa présence dans ces
paramètres et dans le constructeur d'entrées ne constitue pas un entraînement.
Aucun adaptateur Chronos pollen n'a été trouvé dans les artefacts du projet.

Chemins depuis `data/processed/chronos16_20261108T175836227761Z/` :

| Adaptateur | Profil réellement entraîné | Empreinte des poids |
|---|---|---|
| `execution_gpu/fenetre_12/adaptation/adapter` — actif | essentielle, sans pollen | `c7beacfc3a94a9e39b19952af62ff1ac8cc103e7ff49ecec2f61de0418318bca` |
| `execution_gpu/fenetre_24/adaptation/adapter` | essentielle, sans pollen | `85b8334168205a069b535b3d33b7de425e52908dc7c79d2e89caa4a3d2aa1afc` |

Le pipeline V1 refuse les covariables extérieures à son contrat. Chronos natif
permet des listes de séries covariables variables ; un essai avec de nouvelles
entrées serait une expérience hors contrat, et ne prouverait pas que la LoRA V1
a appris un effet pollen. Aucune telle inférence n'a été exécutée.

## Variables historiques et unités

| Variable | Taxon | Source utilisée dans les modèles étendus |
|---|---|---|
| `rnsa__graminee__moyenne_90` | GRAMINEE | Total quotidien des CSV RNSA locaux |
| `rnsa__betula__moyenne_90` | BETULA | Total quotidien des CSV RNSA locaux |
| `rnsa__ambrosia__moyenne_90` | AMBROSIA | Total quotidien des CSV RNSA locaux |

L'étape 08 lit le `Total` fourni, sans le reconstruire depuis les créneaux
de deux heures. Les jours contradictoires, négatifs ou invalides restent
manquants. Chaque station doit avoir ≥90 % des jours du mois, mois clos requis.
On moyenne ses jours utilisables puis les stations retenues à poids égaux.
Aucun zéro n'est inventé et aucune multiplication/division par 12 ou 24 n'est faite.

Le contrôle réel retrouve **540 valeurs/absences mensuelles identiques**, dont
361 valeurs non manquantes, et les mêmes nombres de stations retenues ; écart
numérique maximal nul. Sur Agen 2012, 247 valeurs communes CSV `Total`/XLS
quotidien sont identiques. Ce recouvrement borné ne valide pas toutes les archives.

**Unité physique non confirmée pour cette archive.** Les anciennes étiquettes
`nombre_compte_total_quotidien_fourni` et `nombre_compte_par_jour` sont celles
du projet. Le classeur officiel `Documentation.xlsx` décrit les fréquences
BDD (2 heures) et BDD_daily (jour), mais ne précise ni unité physique ni
conversion. Le fait que le protocole RNSA exprime généralement des mesures
volumétriques n'autorise pas à renommer ces colonnes sans preuve propre à l'export.
Les données restent donc en valeurs natives avec statut d'unité non documentée.

## Checkpoints pollen réellement présents

Les familles GRU comportent des fichiers de poids du profil étendu :
18 dans l'étape 12, 62 dans l'étape 13 et 18 dans l'étape 15. Ce sont des
GRU expérimentaux, pas des adaptateurs Chronos. L'étape MLP 14 n'en contient pas.

Une voie historique séparée est préparée pour les trois checkpoints de l'étape 15 :
`data/processed/optimisation_gru_15_20261108T005324054172Z/essais/`
`etendue_12_{1,3,6}_3_B16_s42/modele.pt`.

Elle reprend leurs 34 canaux dans l'ordre : 17 valeurs dont la cible historique,
16 covariables, puis les 17 masques ; calendrier futur 5, classe ATC3 et deux
indications d'horizon. Le pollen reçoit `log1p`, puis le centrage et l'échelle
RobustScaler sauvegardés. Aucun scaler n'est réajusté. Les absences restent NaN
dans les observations ; zéro et masque ne sont utilisés que dans les tenseurs.

```powershell
# Contrôler les agrégations, unités et checkpoints, sans charger de modèle :
.\.venv-pharmademand\Scripts\python.exe tmp\actualisation_covariables\scripts\verifier_pollen_v1.py --root .
# Préparer et vérifier les trois entrées historiques, sans inférence :
.\.venv-pharmademand\Scripts\python.exe tmp\actualisation_covariables\scripts\inferer_gru_pollen_historique.py --root .
```

La préparation réelle a sélectionné R06A, origine octobre 2022, horizons 1/3/6,
dans les tenseurs de validation d'origine, avec empreintes des poids, tenseurs
et prétraitements contrôlées. L'option explicite `--executer` permet leur
relecture historique séparée ; elle n'a pas été exécutée. Aucun score n'est
calculé. Aucune entrée actuelle ni observation Atmo n'est substituée à ces
tenseurs. Le checkpoint actif et la configuration de production restent inchangés.

## Atmo et possibilités concrètes

Les trois taxons historiques sont présents parmi les six taxons Atmo. Les
concentrations Atmo sont modélisées en grains/m³, par commune ; les indices
ordinaux sont distincts. Cette source n'est pas équivalente aux mesures des
capteurs et aux agrégations des CSV historiques. Le corpus local ne comporte
aucun recouvrement temporel : RNSA s'arrête au 27 mai 2024 et Atmo commence
le 7 décembre 2026. Aucun ajustement de passage ne peut être validé sur ce corpus.

La voie sans entraînement actuellement disponible est la relecture historique
des GRU étendus, avec leurs données natives. Elle ne fournit pas une prévision
actualisée en 2026 utilisant du pollen récent compatible. Pour revendiquer une
prise en compte apprise du pollen par Chronos-LoRA, il faudrait une adaptation
et une validation dédiées. Elles ne sont ni lancées ni autorisées par ce contrôle.

Sources officielles : [archive et documentation RNSA](https://www.data.gouv.fr/datasets/donnees-historiques-de-surveillance-des-pollens-et-des-moisissures),
[méthodologie Atmo, avril 2025](https://www.atmo-france.org/sites/federation/files/medias/documents/2025-04/note_methodologie_previsions_pollens_2_avril_2025.pdf).

Les résultats détaillés restent hors Git sous `data/processed/validation_pollen_v1/` :
`validation.json`, comparaison mensuelle, préparation normalisée et contrats GRU.
