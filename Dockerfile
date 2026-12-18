# Serving image for the completion and explore API (FastAPI on uvicorn).
#
# Installs only the project's runtime dependencies, with CPU-only torch, and
# bakes the query embedding model into the image. The SQLite database is not
# copied in: mount the directory holding new4.db at /app/data.
#
#   docker build -t policy-tracer-api .
#   docker run -p 5000:5000 -v /srv/policy-tracer/data:/app/data \
#     --env-file .env policy-tracer-api

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv \
    HF_HOME=/opt/hf

WORKDIR /build
COPY pyproject.toml uv.lock ./

# Export the locked runtime set without the pipeline and dev groups. torch is
# pruned (with its CUDA wheels) and installed from the CPU-only index at the
# locked version, then everything else is installed at its locked version.
RUN uv venv "$VIRTUAL_ENV" \
    && TORCH_VERSION="$(uv export --locked --no-default-groups --no-emit-project \
        --no-hashes --no-annotate --no-header | sed -n 's/^torch==//p')" \
    && test -n "$TORCH_VERSION" \
    && uv export --locked --no-default-groups --no-emit-project \
        --no-hashes --no-annotate --no-header --prune torch > requirements.txt \
    && uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
    && uv pip install -r requirements.txt

# Download the query embedding model so containers start without network access
# to Hugging Face. Must match the model in enrichment/embedding.py.
ARG EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
RUN "$VIRTUAL_ENV/bin/python" -c \
    "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"


FROM python:${PYTHON_VERSION}-slim-bookworm

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_ANSWER_GENERATOR=openai

RUN useradd --create-home --uid 1000 app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /opt/hf /opt/hf

WORKDIR /app
COPY --chown=app:app ddd_policy_tracer ./ddd_policy_tracer
RUN mkdir -p /app/data && chown app:app /app/data

USER app
EXPOSE 5000
CMD ["uvicorn", "ddd_policy_tracer.app:app", "--host", "0.0.0.0", "--port", "5000", "--workers", "1"]
