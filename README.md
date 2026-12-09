# PharmaSupply AI

Code technique : PharmaDemand (Chronos-2 Small, LoRA V1 12/24 mois), PharmaSentinel (collecte, BM25 + E5, Gemma 4) et Smart Reorder (décision, stocks locaux, CIP13/ATC3).

```text
front/                          Streamlit, vues, composants et accès HTTP
src/pharmasupply/
  api/                          FastAPI, routes, schémas et sécurité
  pharmademand/                 Chronos V1 et préparation mensuelle
  pharmasentinel/               RAG hybride, Gemma et veille
  smart_reorder/                Décision, import et calculs de stocks
  ingestion/                    Collecteurs et qualification des sources
  application/                  Jobs, workers, planification et intégration partagée
  infrastructure/, referentiels/, schemas/
config/                         Configuration technique versionnée
data/, models/                  Actifs privés locaux, exclus de Git
notebooks/                      Notebooks originaux locaux, préservés
notebook_code/                  Code Python des notebooks, sans Markdown ni sorties
scripts/, tests/, deploy/, docs/, .github/workflows/
app/                            Entrées historiques, outils CLI et config compatible
cloud/                          Entrée et dépendances légères Streamlit Cloud
```

Les implémentations déplacées ne sont pas dupliquées. `app/*.py` et les anciens modules `application.api`, `schemas`, `security`, `stocks_locaux` et `decision` conservent les imports et commandes des notebooks, conteneurs et tâches Windows. Les routes restent regroupées dans la factory `api/main.py` pour préserver leur injection de dépendances. `application/client.py` reste partagé avec les workers ; `front/client.py` donne accès au même client sans importer de moteur. `app/config.json` reste à son chemin historique pour les jobs existants. Ces écarts évitent de modifier les contrats déployés.

Python 3.11, uv 0.13.6 et Docker Linux x86_64. Versions et empreintes : `uv.lock`. Gemma est utilisé avec le RAG, sans fine-tuning.

Le [parcours des notebooks](docs/parcours_notebooks.md) recense les carnets conservés et les retraits justifiés. Les originaux pédagogiques restent locaux ; leurs cellules de calcul sont exportées sans Markdown ni sorties dans `notebook_code/`.

```sh
uv sync --frozen --extra app --extra corpus --extra sources --group test
uv run --frozen --no-sync python -m pytest tests/ci -q
docker build -t pharmasupply-v1:ci -f deploy/pharmasupply18c/Dockerfile .
python scripts/verifier_image18c.py --image pharmasupply-v1:ci
```

L'inférence locale nécessite les extras `chronos`/`rag` et les actifs privés existants ; elle ne démarre aucun entraînement. Entrées canoniques : `pharmasupply.api.main:app` et `front/streamlit_app.py`. Les commandes historiques continuent de fonctionner. Les tests privés du 18b restent séparés des tests CI.

Frontend Community Cloud : branche `main`, entrée `cloud/streamlit_app.py`, Python 3.11, dépendances légères `cloud/requirements.txt`. Configurer `PHARMASUPPLY_API_URL` et `PHARMASUPPLY_API_KEY` dans les secrets Streamlit.

Backend : Docker sur Windows, modèles et données conservés localement ; HTTPS temporaire par Cloudflare Quick Tunnel. Démarrage : `powershell -ExecutionPolicy Bypass -File scripts/demarrer_demo.ps1` depuis le projet local avec ses actifs privés. L'URL du tunnel change à sa recréation : actualiser alors le secret Streamlit. Le PC doit rester allumé.

Aucune donnée, aucun poids, corpus, index ou secret inclus. Les stocks restent en mémoire de session ; la démonstration publique demande une confirmation et des données fictives. Les entraînements nécessitent leurs données locales ; les scripts ne constituent pas un lancement global automatique. La refactorisation reste sur sa branche de validation : aucun changement de main ou de production avant accord.
