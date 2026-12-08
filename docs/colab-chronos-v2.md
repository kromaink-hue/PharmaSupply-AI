# Notebook 27 Colab V2 pollen

Livrables locaux : `notebooks/27_colab_chronos2_lora_v2_pollens.ipynb` et un ZIP
privé sous `data/processed/chronos_v2_pollen27/colab/pollen27_<horodatage>/`.
Le notebook 27 initial est conservé. Le ZIP contient les données minimales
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
4. Mettre `AUTORISER_GPU = True` dans la première cellule, la réexécuter puis
   relancer la cellule de contrôle GPU. Aucune version n'est substituée si
   le pilote ou les ressources sont incompatibles.
5. Saisir `CONFIRMER_ENTRAINEMENT = 'ENTRAINER_V2_COLAB_200'`, puis exécuter
   la cellule d'entraînement. La préparation locale n'a exécuté aucun fit.
6. Après les 200 étapes de chaque fenêtre, mettre `LANCER_BACKTEST = True`,
   puis, après revue, `EXPORTER_RESULTATS = True`. Les chemins de sortie sont
   affichés dans le notebook ; rien n'est activé en production.

Le JSON source reste un protocole préparé et figé. La confirmation explicite
dans Colab autorise une nouvelle action GPU séparée, enregistrée dans son
contrat de run ; elle ne modifie pas la configuration de production.

## Reprise

Conserver le même bundle, `RUN_ID`, GPU et versions. Sélectionner `REPRENDRE = True`.
Le dernier checkpoint dont les poids, optimiseur, scheduler, RNG et état Trainer
sont complets et intègres est repris. Le maximum reste **200 étapes au total**.
Une fenêtre déjà terminée n'est pas réentraînée. Une coupure au dernier
checkpoint 200 permet de récupérer l'adaptateur sans nouvel apprentissage.

Un verrou résiduel n'est récupéré qu'après arrêt de l'ancien runtime et
confirmation `ANCIEN_RUNTIME_ARRETE = True`. Chaque segment écrit dans un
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
