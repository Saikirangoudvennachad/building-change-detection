# syntax=docker/dockerfile:1
# Web service image: FastAPI + onnxruntime CPU. No torch, no model files: mount the model at run time, e.g.
#   docker run -p 8000:8000 -v "$PWD/exports/siamese_unet/int8_static:/models:ro" bcd-service
# Base images are pinned by digest (multi-arch indexes; amd64 and arm64).

ARG PYTHON_IMAGE=python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.28@sha256:0f36cb9361a3346885ca3677e3767016687b5a170c1a6b88465ec14aefec90aa

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
# Only the locked "serve" dependency group (hash-checked), not the training stack.
RUN uv export --frozen --only-group serve --no-emit-project -o /tmp/requirements.txt \
 && uv venv /opt/venv \
 && uv pip install --python /opt/venv/bin/python --require-hashes -r /tmp/requirements.txt
COPY src ./src
RUN uv pip install --python /opt/venv/bin/python --no-deps . \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} +

FROM ${PYTHON_IMAGE}
# rasterio's manylinux wheel bundles GDAL but links the system libexpat, which the slim image lacks.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libexpat1 \
 && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app && mkdir -p /models /var/log/bcd && chown app /var/log/bcd
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2 \
    BCD_MODEL=/models/model.onnx \
    BCD_LOG_DIR=/var/log/bcd
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "--factory", "bcd.service:create_app", "--host", "0.0.0.0", "--port", "8000"]
