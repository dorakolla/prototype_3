# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps (grpc/protobuf may need build tools on some bases; slim has them via pip wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install project
COPY pyproject.toml README.md ./
COPY src ./src
COPY proto ./proto
COPY scripts ./scripts

# First install runtime deps so protoc tool is on PATH, then generate
# the gRPC stubs, then install the project itself.
RUN pip install --upgrade pip \
    && pip install grpcio-tools protobuf \
    && bash scripts/gen_proto.sh \
    && pip install .

# Non-root
RUN useradd -m -u 10001 app && chown -R app:app /app
USER app

EXPOSE 8000 50051

# Default command; overridden per-service in docker-compose
CMD ["uvicorn", "sentinelrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
