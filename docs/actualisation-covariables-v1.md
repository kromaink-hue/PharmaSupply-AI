# Actualisation sans entraînement — LoRA V1

Branche locale : `feat/actualisation-covariables-v1`. Les moteurs V1, la configuration active, les bases historiques et les adaptateurs ne sont pas modifiés. Cette commande autonome ne modifie pas l'application déployée.

## Contrat retrouvé et respecté

Chronos-2 Small `autogluon/chronos-2-small`, révision `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`, adaptateur LoRA V1 fenêtre 12 dans `data/processed/chronos16_20261108T175836227761Z/execution_gpu/fenetre_12/adaptation/adapter`. Empreinte des poids : `c7beacfc3a94a9e39b19952af62ff1ac8cc103e7ff49ecec2f61de0418318bca`.

Le contrat utilise une cible `nombre_boites`, dix covariables passées et cinq calendaires futures. Comme `chronos16.construire_entrees`, les tableaux sont en float32, en unités brutes, sans StandardScaler ou log1p externe. La normalisation interne de Chronos reste inchangée ; `cross_learning=False`, quantiles 0.1/0.5/0.9 et six pas futurs maximum.

| Entrées | Unité et préparation V1 | Raccordement |
|---|---|---|
| Mois sin/cos, jours du mois | Sin/cos de 2π×mois/12 et compte des jours | Calculs identiques |
| Jours fériés hors week-end | Compte métropolitain lundi–vendredi | API officielle, année contrôlée |
| Vacances ABC | Moyenne équipondérée des fractions de jours calendaires des zones A/B/C, début inclus/fin exclue ; ponts exclus | API Éducation, catégories/fin connues requises ; égalité vérifiée sur le recouvrement V1 |
| Grippe et diarrhée Sentinelles | Moyenne des taux hebdomadaires RS nationaux pour 100 000 habitants, pondérée par jours ; mois complet | API versionnée, `inc-3-PAY` et `inc-6-PAY`, aucun mélange RS+IQVIA |
| Température | °C ; QTM/QTN/QTX 0/1, géographie et cohérence TN/TM/TX journalières ; station complète, station→département→groupes équipondérés | Connecteur quotidien compatible ; reproduction sur les bruts V1 figés et révisions publiques documentées, mois nouveaux uniquement |
| NO₂ / PM2.5 | µg/m³ ; moyennes journalières qualifiées, couverture quotidienne ≥75 %, mensuelle ≥90 %, stations de fond métropolitaines, station→organisme→moyenne | Journaliers qualifiés locaux raccordés pour août–octobre 2026. Collecte E2 automatique, injection E2 bloquée par les écarts de recouvrement ; [bilan technique](collecte-pollution-v1.md) |
| RNSA / indice Atmo pollen | Non présents dans le profil essentiel réellement entraîné | Collecte séparée avec historique local ; aucune injection et aucune substitution |

Les fichiers HTTP sont horodatés et empreintés. `available_at` est le constat de la version collectée, jamais une date historique supposée. Un mois non terminé ou incomplet reste absent ; aucune observation sanitaire/environnementale future n'est fournie. Les valeurs environnementales du socle historique sont explicitement conservées ; les mois plus récents non disponibles restent NaN selon le contrat natif, sans imputation.

## Commande

Depuis le projet principal, avec l'environnement Chronos existant :

```powershell
.\.venv-pharmademand\Scripts\python.exe tmp\actualisation_covariables\scripts\actualiser_covariables_v1.py --root . --classe R06A
```

Chaque appel crée un nouveau dossier sous `data/processed/covariables_actualisees_v1/`. `--sortie` permet de choisir un dossier de travail. Un dossier contenant déjà une inférence finalisée est refusé plutôt qu'écrasé. La commande collecte et prépare automatiquement les sources compatibles, puis appelle le prédicteur LoRA existant. La collecte météo/pollen est planifiée séparément sans inférence ni modification de production ; voir [collecte-meteo-pollen.md](collecte-meteo-pollen.md).

Les sorties comprennent `rapport.html`, `actualisation.json`, les snapshots et leurs preuves HTTP, `observations_actualisees.csv/parquet`, le calendrier, les prévisions et le contexte exact d'inférence. Elles restent locales, hors Git.

## Passage initial du 7 décembre 2026 — avant raccordement météo

Une seule classe, R06A ; aucun entraînement ou benchmark. Les observations Sentinelles complètes utilisées couvrent janvier–octobre 2026 (collectées le 7 décembre 2026). Le calendrier futur est connu jusqu'en juin 2027. Le contexte de décembre conserve deux mois manquants par série Sentinelles et cinq par série environnementale. Les sept tests ciblés d'agrégation, temporalité, contrat et préservation des sorties ont réussi.

| Horizon depuis décembre 2026 | Cible | Médiane en boîtes |
|---|---|---|
| 1 mois | Janvier 2027 | 4 495 470 |
| 3 mois | Mars 2027 | 4 742 237,5 |
| 6 mois | Juin 2027 | 5 197 752 |

**Limite importante :** Medic'AM reste disponible jusqu'en juillet 2026. Le décalage réel est donc de cinq mois au lieu des trois du pilote d'entraînement ; juin 2027 est à onze mois de la dernière consommation observée. Le protocole d'actualisation existant accepte ce contexte masqué, mais cette projection indicative ne constitue pas une validation de performance pour ce décalage. Les quantiles ne sont pas calibrés.

Pour lever les blocages environnementaux, il faut une source quotidienne et ses contrôles compatibles avec le protocole entraîné, ou démontrer l'équivalence des ressources proposées. Aucune moyenne mensuelle, mesure provisoire ou donnée pollen n'est substituée implicitement.

La météo quotidienne a ensuite été raccordée et vérifiée en préparation d'entrées, sans recalculer les prévisions ci-dessus. Voir [les résultats de collecte](collecte-meteo-pollen.md).
