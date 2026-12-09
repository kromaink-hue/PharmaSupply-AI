# Parcours des notebooks

Les 30 carnets conservés décrivent les données, les comparaisons scientifiques et l’application. Les résultats historiques restent dans leurs périodes et leurs protocoles : ils ne sont pas présentés comme des mesures actuelles. Les notebooks originaux restent locaux ; Git contient seulement leur code technique dans `notebook_code/`.

## Sources et préparation

| Notebook conservé | Rôle dans la démarche |
|---|---|
| `01_analyse_medicam.ipynb` | Lire les classeurs et construire les consommations mensuelles ; le double suffixe a été corrigé. |
| `02_analyse_exploratoire_medicam.ipynb` | Mesurer qualité, tendances et saisonnalité des 16 classes. |
| `03_preparation_sentinelles.ipynb` | Harmoniser les observations sanitaires hebdomadaires et mensuelles. |
| `04_preparation_calendriers.ipynb` | Construire les variables calendaires, connues à l’avance. |
| `05_eda_meteo_france.ipynb` | Examiner température, saisons et couverture des stations. |
| `06_eda_spf_odisse.ipynb` | Distinguer réseaux, maladies, unités et historiques sanitaires. |
| `07_eda_geodair.ipynb` | Contrôler NO₂/PM2.5 et leurs agrégations. |
| `08_eda_rnsa_pollens_moisissures.ipynb` | Préparer le Total quotidien et les séries polliniques mensuelles. |
| `09_consolidation_donnees.ipynb` | Réunir les sources, conserver les lacunes et séparer les signaux documentaires. |

## Comparer les modèles de prévision

| Notebook conservé | Rôle dans la démarche |
|---|---|
| `10_preparation_donnees_modeles.ipynb` | Découpage temporel, transformations d’entraînement, masques et fenêtres. |
| `11_premiers_modeles_prevision.ipynb` | Références naïve, Ridge et MLP sur les mêmes cibles. |
| `12_entrainement_gru_base.ipynb` | Apport d’une représentation récurrente par rapport au MLP. |
| `13_experimentation_architectures_gru.ipynb` | Effet des architectures, du nombre de paramètres et des graines. |
| `14_experimentation_architectures_mlp.ipynb` | Résultat négatif utile : la profondeur n’améliore pas régulièrement M1. |
| `15_optimisation_hyperparametres_gru.ipynb` | Justification du batch retenu, stabilité et contrôle du surapprentissage. |
| `16_finetuning_chronos2_small.ipynb` | Comparaison zero-shot/LoRA ; paramètres réellement adaptés. |
| `17_evaluation_finale_modeles.ipynb` | Comparaison des modèles spécialisés et de Chronos sur le test historique. |

Un modèle non retenu n’est pas une expérience inutile : les résultats GRU/MLP permettent de discuter les compromis et empêchent d’attribuer à Chronos une supériorité que les scores ne montrent pas.

## Moteur, documents et veille

| Notebook conservé | Rôle dans la démarche |
|---|---|
| `18_moteur_pharmademand_v1.ipynb` | Contrat du moteur, disponibilité des données et sorties d’inférence. |
| `19_exploration_corpus_pharmasentinel.ipynb` | Corpus officiel, extraction et qualité des documents. |
| `20_recherche_rag_pharmasentinel.ipynb` | Comparaison BM25, E5 et recherche hybride. |
| `21_gemma_rag_pharmasentinel.ipynb` | Comparaison de Gemma sans documents et avec preuves. |
| `21b_comparaison_rag_v1_v2.ipynb` | Contrôle des dates, citations, abstentions et faux refus. |
| `23_veille_automatique_publications_sanitaires.ipynb` | Actualisation incrémentale et conservation du corpus exploitable. |

## Application et livraison

| Notebook conservé | Rôle dans la démarche |
|---|---|
| `24_application_locale_pharmasupply.ipynb` | Communication Streamlit/FastAPI et intégration des moteurs. |
| `25_docker_deploiement_pharmasupply.ipynb` | Services Docker, volumes et persistance des résultats. |
| `18b_moteur_alimente_pharmasupply_ai.ipynb` | Alimentation qualifiée et actualisation du snapshot V1. |
| `18c_ci_cd_deploiement.ipynb` | uv, tests CI, construction reproductible et validation GitHub enregistrée. |

## Expérience pollen

| Notebook conservé | Rôle dans la démarche |
|---|---|
| `27_colab_chronos2_lora_v2_pollens.ipynb` | Code de l’entraînement V2 et protocole de comparaison sur Colab ; non relancé ici. |
| `28_comparaison_chronos_v1_v2_pollens.ipynb` | Gains et dégradations appariés, avec un examen particulier de R06A. |
| `29_robustesse_chronos_v2_pollens.ipynb` | Sensibilité au pollen retardé ou absent ; distinction entre gain moyen et robustesse. |

Les réserves sur les unités RNSA, les disponibilités conventionnelles, les petits échantillons, les fenêtres qui se recouvrent et la différence avec Atmo restent au voisinage des traitements et comparaisons concernés.

## Retraits

| Notebook retiré | Justification |
|---|---|
| `Projet.ipynb` | Une cellule vide, aucun code ni résultat. |
| `22_finetuning_qlora_gemma4.ipynb` | Préparation QLoRA sans adaptateur, entraînement ni comparaison QLoRA validés. Les scores RAG qu’il relit sont déjà dans 21–21b. |
| `26_deploiement_en_ligne_pharmasupply.ipynb` | Ancien scénario de serveur Linux indépendant du PC, sans déploiement réel ; il ne décrit pas l’architecture Streamlit Cloud + backend local retenue. |
| `27_experimentation_chronos2_lora_v2_pollens.ipynb` | Préparation de profil redondante avec les configurations et modules existants, le carnet Colab et le protocole rappelé en 28–29 ; aucune expérience indépendante. |

Les modules QLoRA réservés à l’essai abandonné, leurs outils de préparation et leurs tests dédiés sont retirés après contrôle des imports. Les modules de préparation Chronos V2 restent nécessaires au bundle et sont conservés. Les générateurs de présentation devenus inutiles sont retirés ; les cellules des carnets restent la source éditable. Les prompts métier utilisés par Gemma restent dans le moteur : ils participent au fonctionnement et ne sont pas des consignes de génération de notebooks.

Les originaux retirés et les anciennes présentations sont sauvegardés hors du projet. Les données, poids, résultats expérimentaux et sorties des carnets conservés ne sont ni recalculés ni effacés. Le manifeste `notebook_code/manifest.json` permet de contrôler les exports de code.
