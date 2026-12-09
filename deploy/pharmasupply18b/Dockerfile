ARG PHARMASUPPLY_BASE=pharmasupply-ai:local
FROM ${PHARMASUPPLY_BASE}
# Réutiliser les dépendances Chronos/FastAPI déjà installées, sans données ni poids dans l'image.
COPY --chown=pharma:pharma src /workspace/src
COPY --chown=pharma:pharma config /workspace/config
COPY --chown=pharma:pharma app /workspace/app
EXPOSE 8000 8501
