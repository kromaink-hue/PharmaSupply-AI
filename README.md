# PharmaSupply AI

Code technique : PharmaDemand (Chronos-2 Small, LoRA V1 12/24 mois), PharmaSentinel (collecte, BM25 + E5, Gemma 4) et Smart Reorder (décision, stocks locaux, CIP13/ATC3).

`src/` contient les implémentations ; `scripts/` les entraînements et évaluations ; `notebook_code/` le code des étapes originales, sans Markdown ni sorties. Les appels aux modules ne dupliquent pas leurs implémentations. QLoRA reste expérimental : aucun résultat validé n'est revendiqué.

Frontend Community Cloud : branche `main`, entrée `cloud/streamlit_app.py`, Python 3.11, dépendances légères `cloud/requirements.txt`. Configurer `PHARMASUPPLY_API_URL` et `PHARMASUPPLY_API_KEY` dans les secrets Streamlit.

Backend : Docker sur Windows, modèles et données conservés localement ; HTTPS temporaire par Cloudflare Quick Tunnel. Démarrage : `powershell -ExecutionPolicy Bypass -File scripts/demarrer_demo.ps1` depuis le projet local avec ses actifs privés. L'URL du tunnel change à sa recréation : actualiser alors le secret Streamlit. Le PC doit rester allumé.

Aucune donnée, aucun poids, corpus, index ou secret inclus. Stocks d'officine : mémoire de session locale uniquement ; import public désactivé. Les entraînements nécessitent leurs données locales ; les cellules restent des scripts d'étape, pas un lancement global automatique.
