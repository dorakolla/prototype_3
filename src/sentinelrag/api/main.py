"""FastAPI application entrypoint.

- Wires in middleware (metrics, rate limit).
- Mounts REST + GraphQL routers.
- Exposes /metrics for Prometheus.
- Bootstraps OpenTelemetry + FastAPI instrumentation.
- On startup: ensures Qdrant collection + Redis consumer group exist.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import Response
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..config import get_settings
from ..infra.redis_client import ensure_consumer_group
from ..infra.vector_store import ensure_collection
from ..logging_setup import configure_logging, get_logger
from ..telemetry import init_tracing
from .graphql_schema import graphql_router
from .middleware import PrometheusMiddleware, RateLimitMiddleware
from .rest import health_router, router as rest_router

_log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings = get_settings()
    init_tracing(settings.otel_service_name)

    # Instrument third-party clients once the tracer provider is set.
    HTTPXClientInstrumentor().instrument()
    RedisInstrumentor().instrument()

    # Provision downstream resources lazily (idempotent).
    await ensure_collection()
    await ensure_consumer_group(settings.ingest_stream, settings.ingest_consumer_group)

    _log.info("api_ready", service=settings.otel_service_name, env=settings.app_env)
    yield
    _log.info("api_shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="SentinelRAG",
        version="0.1.0",
        description="Production-grade async RAG platform.",
        lifespan=lifespan,
    )

    app.add_middleware(PrometheusMiddleware)
    app.add_middleware(RateLimitMiddleware, max_requests=120, window_seconds=60)

    app.include_router(rest_router)
    app.include_router(health_router)
    app.include_router(graphql_router, prefix="")

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # Instrument the app after it's constructed.
    FastAPIInstrumentor.instrument_app(app)
    return app


app = create_app()


def run() -> None:  # entrypoint for `sentinelrag-api`
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "sentinelrag.api.main:app",
        host="0.0.0.0",
        port=8000,
        log_level=settings.log_level.lower(),
    )
