# One image for both the API and the Streamlit UI (docker-compose picks the command).
#
#   docker build -t knowledgeflow .                          # offline-capable image (LSA embedder + lexical reranker)
#   docker build -t knowledgeflow --build-arg WITH_MODELS=1 .  # also bundles BGE embeddings + BGE reranker
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    KF_DATA_DIR=/data KF_QDRANT_PATH=/data/qdrant HF_HOME=/opt/hf

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

ARG WITH_MODELS=0
RUN pip install ".[ui]" \
 && if [ "$WITH_MODELS" = "1" ]; then \
      pip install --extra-index-url https://download.pytorch.org/whl/cpu torch sentence-transformers \
   && python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"; \
    fi

# Run as an unprivileged user; /data is the only writable location.
RUN useradd --create-home --uid 10001 kf && mkdir -p /data && chown -R kf /data /opt
USER kf
VOLUME /data
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=4).status == 200 else 1)" || exit 1

CMD ["uvicorn", "knowledgeflow.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
