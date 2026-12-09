ARG PHARMASUPPLY_BASE=pharmasupply-ai:local
FROM ${PHARMASUPPLY_BASE}
USER root
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /workspace/
# Réutiliser l'environnement système existant et conserver les paquets des autres modules.
RUN UV_PROJECT_ENVIRONMENT=/usr/local UV_LINK_MODE=copy uv sync --frozen --extra chronos --extra app --extra corpus --inexact --no-install-project
# Réutiliser les dépendances Chronos/FastAPI déjà installées, sans données ni poids dans l'image.
COPY --chown=pharma:pharma src /workspace/src
COPY --chown=pharma:pharma config /workspace/config
COPY --chown=pharma:pharma app /workspace/app
COPY --chown=pharma:pharma front /workspace/front
USER pharma
EXPOSE 8000 8501
