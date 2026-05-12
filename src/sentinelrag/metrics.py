"""Prometheus metric definitions.

Kept in one module so metric *names* are defined exactly once across the
API, worker, and gRPC processes. Labels stay bounded (low cardinality).
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ---- HTTP / API ----
HTTP_REQUESTS = Counter(
    "sentinelrag_http_requests_total",
    "HTTP requests processed, by route and status.",
    labelnames=("method", "route", "status"),
)

HTTP_LATENCY = Histogram(
    "sentinelrag_http_request_duration_seconds",
    "HTTP request latency.",
    labelnames=("method", "route"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)

# ---- Ingestion pipeline ----
INGEST_ENQUEUED = Counter(
    "sentinelrag_ingest_enqueued_total",
    "Documents accepted and published to the ingest stream.",
    labelnames=("tenant",),
)

INGEST_PROCESSED = Counter(
    "sentinelrag_ingest_processed_total",
    "Documents fully processed (chunked + embedded + upserted).",
    labelnames=("tenant", "outcome"),  # outcome: success|retry|dlq
)

INGEST_STAGE_LATENCY = Histogram(
    "sentinelrag_ingest_stage_duration_seconds",
    "Per-stage latency within the ingest pipeline.",
    labelnames=("stage",),  # chunk|embed|upsert
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)

INGEST_INFLIGHT = Gauge(
    "sentinelrag_ingest_inflight",
    "Messages currently being processed by workers.",
)

# ---- RAG query path ----
QUERY_LATENCY = Histogram(
    "sentinelrag_query_duration_seconds",
    "End-to-end query latency (retrieve + synthesize).",
    labelnames=("transport",),  # rest|graphql|grpc
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)

QUERY_RETRIEVED_CHUNKS = Histogram(
    "sentinelrag_query_retrieved_chunks",
    "Number of chunks retrieved per query.",
    buckets=(0, 1, 2, 3, 5, 8, 13, 21),
)

LLM_TOKENS = Counter(
    "sentinelrag_llm_tokens_total",
    "LLM tokens consumed.",
    labelnames=("direction",),  # prompt|completion
)

# ---- Infra health ----
DEPENDENCY_UP = Gauge(
    "sentinelrag_dependency_up",
    "1 if the dependency healthcheck succeeded, else 0.",
    labelnames=("dependency",),  # redis|qdrant|llm
)
