"""Typed application settings loaded from environment variables.

All configuration is centralised here so that tests and alternate entry
points (worker, gRPC server) can share the exact same resolution logic.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core
    app_env: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    api_token: str = Field("dev-token", description="Static bearer token for demo/dev.")

    # Redis + Streams
    redis_url: str = "redis://localhost:6379/0"
    ingest_stream: str = "sentinelrag.ingest"
    ingest_dlq_stream: str = "sentinelrag.ingest.dlq"
    ingest_consumer_group: str = "ingest-workers"
    ingest_max_retries: int = 5
    ingest_batch_size: int = 16
    ingest_block_ms: int = 5000

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "sentinelrag_chunks"
    embedding_dim: int = 1536

    # LLM / Embeddings (OpenAI-compatible)
    openai_api_key: str = "sk-replace-me"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    llm_timeout_s: float = 30.0

    # Retrieval / generation defaults
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieve_top_k: int = 5

    # Telemetry
    otel_service_name: str = "sentinelrag-api"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    otel_enabled: bool = True

    # gRPC
    grpc_port: int = 50051


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton accessor."""
    return Settings()
