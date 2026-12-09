# PharmaSupply AI

PharmaDemand (Chronos-2 Small, LoRA V1 12/24 mois), PharmaSentinel (collecte, BM25 + E5, Gemma 4) et Smart Reorder (décision, stocks locaux, CIP13/ATC3).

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

L’interface communique avec FastAPI par HTTP. Les jobs, workers et planificateurs sont regroupés dans `application/` ; les routes et schémas API sont dans `api/`.

Python 3.11, uv 0.13.6 et Docker Linux x86_64. Versions et empreintes : `uv.lock`. Gemma est utilisé avec le RAG, sans fine-tuning.

```sh
uv sync --frozen --extra app --extra corpus --extra sources --group test
uv run --frozen --no-sync python -m pytest tests/ci -q
docker build -t pharmasupply-v1:ci -f deploy/pharmasupply18c/Dockerfile .
python scripts/verifier_image18c.py --image pharmasupply-v1:ci
```

Frontend Community Cloud : branche `main`, entrée `cloud/streamlit_app.py`, Python 3.11, dépendances légères `cloud/requirements.txt`. 

Backend : Docker sur Windows, modèles et données conservés localement ; HTTPS temporaire par Cloudflare Quick Tunnel. 
