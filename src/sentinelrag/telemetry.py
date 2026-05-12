"""OpenTelemetry bootstrap.

We configure the tracer provider and OTLP exporter once per process.
Instrumentations (FastAPI, httpx, redis, grpc) are wired explicitly at
each entry point so workers don't drag in web-only deps at import time.
"""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from .config import get_settings
from .logging_setup import get_logger

_log = get_logger(__name__)
_initialised = False


def init_tracing(service_name: str | None = None) -> trace.Tracer:
    """Initialise (idempotently) the global tracer provider.

    Returns a tracer scoped to `service_name` so callers can create
    spans without re-fetching the provider.
    """
    global _initialised
    settings = get_settings()
    svc = service_name or settings.otel_service_name

    if not _initialised:
        resource = Resource.create(
            {
                "service.name": svc,
                "service.version": "0.1.0",
                "deployment.environment": settings.app_env,
            }
        )
        provider = TracerProvider(resource=resource)

        if settings.otel_enabled:
            try:
                exporter = OTLPSpanExporter(
                    endpoint=settings.otel_exporter_otlp_endpoint,
                    insecure=True,
                )
                provider.add_span_processor(BatchSpanProcessor(exporter))
            except Exception as exc:  # pragma: no cover - defensive
                _log.warning("otel_exporter_init_failed", error=str(exc))

        trace.set_tracer_provider(provider)
        _initialised = True

    return trace.get_tracer(svc)


def tracer(name: str = "sentinelrag") -> trace.Tracer:
    """Return a tracer, initialising the provider lazily if needed."""
    if not _initialised:
        init_tracing()
    return trace.get_tracer(name)
