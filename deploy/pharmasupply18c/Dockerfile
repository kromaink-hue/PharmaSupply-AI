# syntax=docker/dockerfile:1
# Image autonome du moteur V1 : aucun FROM pharmasupply-ai:local.
FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
COPY --from=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=3 \
    PATH=/opt/venv/bin:$PATH PYTHONPATH=/workspace/src:/workspace \
    PHARMASUPPLY_ROOT=/workspace PHARMASUPPLY_API_KEY_FILE=/state/api.key \
    PHARMASUPPLY_DEMAND_PYTHON=/opt/venv/bin/python \
    HF_HOME=/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false TZ=Europe/Paris
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
# Même verrou que 18b ; aucune compilation ni installation depuis un environnement local.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra chronos --extra app --extra corpus --extra sources --extra rag
COPY src ./src
COPY config ./config
COPY app ./app
COPY front ./front
COPY scripts ./scripts
RUN useradd --uid 1000 --create-home pharma && \
    mkdir -p /state /workspace/data /cache/huggingface && \
    chown -R pharma:pharma /state /workspace/data /cache/huggingface
USER pharma
EXPOSE 8000 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python", "-m", "uvicorn", "pharmasupply.application.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
