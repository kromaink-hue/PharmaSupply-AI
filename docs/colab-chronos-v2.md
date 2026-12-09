# Notebook 27 Colab V2 pollen

Livrables locaux : `notebooks/27_colab_chronos2_lora_v2_pollens.ipynb` et un ZIP
privé sous `data/processed/chronos_v2_pollen27/colab/pollen27_<horodatage>/`.
Le protocole est conservé dans la configuration et les modules de préparation. Le ZIP contient les données minimales
jusqu'à décembre 2024, le protocole, le runner autonome, les fonctions V1
réutilisées, les versions et les deux adaptateurs V1 copiés pour comparaison.
Ni données ni poids ni ZIP ne doivent être publiés sur GitHub.

## Lancement gratuit sur Colab

1. Charger le notebook dans Colab et sélectionner un GPU T4 gratuit.
2. Déposer le ZIP directement dans le panneau **Fichiers** de Colab (`/content`).
   Le notebook le reconnaît par son empreinte, même si Colab l'a renommé.
   Google Drive reste utilisé pour les résultats et les checkpoints uniquement.
3. Exécuter les cellules de montage, d'intégrité, d'installation et de contrôle
   des données. Redémarrer la session si un ancien module est déjà chargé.
4. Exécuter la cellule de contrôle GPU. Aucune version n'est substituée si
   le pilote ou les ressources sont incompatibles.
5. Exécuter la cellule d'entraînement : elle démarre directement les 200 étapes
   V2 pour les contextes 12/24, ou reprend une exécution compatible inachevée.
6. Exécuter la cellule suivante pour calculer MAE/WAPE et comparer V1/V2,
   puis la cellule d'export. Aucun interrupteur de lancement n'est à modifier.
   La V1 n'est pas réentraînée et rien n'est activé en production.

Le JSON source reste un protocole préparé et figé. L'exécution de la cellule
d'entraînement dans Colab déclenche l'action GPU et son contrat de run ; elle
ne modifie pas la configuration de production. La préparation locale n'a exécuté aucun fit.

## Reprise

Conserver le même bundle, `RUN_ID`, GPU et versions, puis relancer la cellule d'entraînement.
Le dernier checkpoint dont les poids, optimiseur, scheduler, RNG et état Trainer
sont complets et intègres est repris. Le maximum reste **200 étapes au total**.
Une fenêtre déjà terminée n'est pas réentraînée. Une coupure au dernier
checkpoint 200 permet de récupérer l'adaptateur sans nouvel apprentissage.

Un verrou résiduel n'est récupéré qu'après arrêt de l'ancien runtime et
confirmation de récupération via le runner. Chaque segment écrit dans un
nouveau répertoire. Il n'est pas promis de reprise bit à bit identique entre
pilotes CUDA ; un environnement différent est refusé pour le même run.

## Contrôles et limites

La disponibilité des médicaments dans l'ancien paquet V1 était limitée au gel
train/validation. La copie Colab prolonge la même convention fin de mois + retard
jusqu'aux cibles du test ; toutes les dates connues sur le recouvrement sont
comparées exactement. Ce sont des conventions, pas des dates officielles
de publication ni des vintages reconstitués. Le fichier V1 n'est pas modifié.
L'ancien paquet s'arrêtait à avril 2023 : les observations du test sont ajoutées
depuis le même socle consolidé figé, jusqu'à décembre 2024, avec égalité exacte
vérifiée sur toutes les valeurs train/validation déjà présentes.

Les contrôles locaux portent sur l'intégrité, les cohortes natives, les 13
covariables, les masques, les clés appariées, les checkpoints complets et les
garde-fous. Les tests de métriques et de reprise utilisent des fixtures
synthétiques, sans apprentissage et sans produire de performances du projet.
Le calcul CUDA réel, le téléchargement du modèle sur Colab et la reprise d'un
véritable entraînement GPU restent à vérifier dans ce runtime.

Les modèles sont évalués à poids figés, sans choix sur le test. Les unités
physiques RNSA restent non confirmées et Atmo n'est pas un substitut. La portée
est rétrospective ; aucune validation prospective n'est revendiquée.

Références : [Chronos au commit figé](https://github.com/amazon-science/chronos-forecasting/tree/1224fafa91e1ecd6674f5204066b159e40b5e4a1),
[roues PyTorch CUDA 13.0](https://download.pytorch.org/whl/cu130/torch/).
