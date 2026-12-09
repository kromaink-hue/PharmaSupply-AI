FROM python:3.11-slim-bookworm AS llama_build
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && apt-get -o Acquire::Retries=3 update && apt-get -o Acquire::Retries=3 install -y --no-install-recommends git cmake build-essential ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /build
# Même révision llama.cpp b12110 que le runtime Windows, compilée pour Linux.
COPY app/telecharger_sources_llama.py /build/telecharger_sources_llama.py
RUN python /build/telecharger_sources_llama.py --destination /build/llama
RUN cmake -S llama -B llama/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_NUMBER=12110 -DLLAMA_BUILD_COMMIT=cd959bae99ff4bed22bef2604f45241c09bbb8c8 -DLLAMA_BUILD_SERVER=ON && cmake --build llama/build --target llama-server -j 2

FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 \
    PYTHONPATH=/workspace/src:/workspace PHARMASUPPLY_ROOT=/workspace \
    PHARMASUPPLY_DEMAND_PYTHON=/usr/local/bin/python \
    PHARMASUPPLY_SENTINEL_PYTHON=/usr/local/bin/python \
    PHARMASUPPLY_GEMMA_SERVER=/opt/llama/bin/llama-server \
    PHARMASUPPLY_GEMMA_RUNTIME=/opt/llama/runtime.json \
    PHARMASUPPLY_API_KEY_FILE=/state/api.key HF_HOME=/cache/huggingface \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0 USE_FLAX=0 \
    TOKENIZERS_PARALLELISM=false TZ=Europe/Paris \
    PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 PIP_RESUME_RETRIES=10 PIP_PROGRESS_BAR=off
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && apt-get -o Acquire::Retries=3 update && apt-get -o Acquire::Retries=3 install -y --no-install-recommends libgomp1 ca-certificates tzdata && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY app/requirements.txt /tmp/app-requirements.txt
COPY scripts/requirements-chronos16.txt /tmp/chronos-requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip==26.3
RUN python -m pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir -r /tmp/app-requirements.txt -r /tmp/chronos-requirements.txt \
      pandas==3.1.0 numpy==2.4.6 pyarrow==26.0.1 pydantic==2.14.2 requests==2.34.2 \
      beautifulsoup4==4.15.0 pypdf==7.0.0 rank-bm25==0.2.2 sentencepiece==0.2.1 regex==2024.11.6
COPY --from=llama_build /build/llama/build/bin/llama-server /opt/llama/bin/llama-server
COPY app/requirements-officine.txt /tmp/officine-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/officine-requirements.txt
COPY src ./src
COPY config ./config
COPY app ./app
COPY front ./front
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN python app/runtime_manifest.py --server /opt/llama/bin/llama-server --output /opt/llama/runtime.json && \
    useradd --uid 1000 --create-home pharma && mkdir -p /state /workspace/data /workspace/models && \
    chown -R pharma:pharma /state /workspace
USER pharma
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "pharmasupply.application.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
