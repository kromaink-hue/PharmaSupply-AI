# CI et livraison du moteur V1 — notebook 18c

Adaptation de `MLOps/learn-ci-cd/02-fichiers-et-roles.md` et `03-exemple-workflow.md` fournis par Alyra : checkout → uv → Pytest → Docker.

Le workflow `.github/workflows/ci18c.yml` démarre sur cette branche, les PR vers main et demande manuelle. Les permissions sont en lecture seule. Aucun secret n'est nécessaire. Le job Docker dépend des tests ; il ne publie pas d'image et ne déploie rien. La publication DockerHub et les modifications de main de l'exemple restent hors périmètre.

## Reproduction sur une machine vierge

Prérequis : Git, uv 0.13.6 et Docker Linux x86_64 avec accès aux registres publics. Python 3.11.18 est installé par uv. `uv.lock` fige les distributions ; Python et uv du Dockerfile sont aussi épinglés par empreinte. Aucune image PharmaSupply locale n'est nécessaire. La reproductibilité porte sur les sources et dépendances, pas sur une image bit à bit identique (horodatages Docker).

```sh
uv python install 3.11.18
uv sync --frozen --python 3.11.18 --extra app --extra corpus --extra sources --group test
uv run --frozen --no-sync python -m pytest tests/ci -q
docker build -t pharmasupply-v1:ci -f deploy/pharmasupply18c/Dockerfile .
python scripts/verifier_image18c.py --image pharmasupply-v1:ci
```

## Séparation des validations

`tests/ci/` vérifie les contrats HTTP, authentification, invalidation des snapshots, intégrité et règles de publication. Ses exemples sont des entrées techniques ; ils ne remplacent aucune donnée d'entraînement et ne produisent aucune prévision.

Les tests privés validés du 18b restent inchangés. Ils se lancent explicitement sur le PC avec les variables `PHARMASUPPLY_18B_DATA` et `PHARMASUPPLY_18B_RUN`, les snapshots et les services du 18b disponibles :

```sh
uv run --frozen --no-sync python -m pytest tests/test_pharmasupply18b_reel.py tests/test_automatisation18b.py tests/test_geodair_tolerance18b.py -q
```

La CI sélectionne seulement `tests/ci` : elle ne collecte pas les tests privés. Elle ne prouve ni l'exactitude de prévisions réelles ni une validation de l'interface dans un navigateur. Le contrôle Docker importe Chronos et teste FastAPI sans données, sans poids et sans réseau à l'exécution.

## Secrets, checkpoints et déploiement

Les données, modèles et rapports restent exclus de Git et du contexte Docker. Le contrôle examine aussi l'historique accessible de la branche ; les motifs de secrets sont des protections ciblées, pas une garantie de détection universelle. Aucun upload d'artefact contenant données ou poids, aucun runner auto-hébergé et aucune clé de production dans le workflow. Le conteneur de test utilise une clé aléatoire temporaire jamais affichée.

L'image 18c expose le moteur Chronos V1 et l'interface existants. Les actifs V1 devront être montés en lecture seule à l'exécution pour des prévisions réelles. Le runtime natif Gemma de l'image complète 18b n'est pas reconstruit par cette recette V1. Le déploiement 18b, ses tâches, ses ports et son notebook sont préservés.

Un déploiement distant ultérieur exigera un serveur autorisé ayant accès aux actifs privés et des secrets gérés hors Git. Cette branche prépare et vérifie l'image ; aucune CD de production n'est activée. Les runners GitHub standard sont utilisés, sans achat ni souscription ; si le quota gratuit est épuisé, ne pas activer de facturation.
