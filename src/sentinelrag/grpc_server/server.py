"""gRPC server entrypoint (grpc.aio).

Starts an async server, registers the RagService implementation,
bootstraps OpenTelemetry + gRPC instrumentation, handles graceful
shutdown on SIGINT/SIGTERM.
"""

from __future__ import annotations

import asyncio
import signal

import grpc
from opentelemetry.instrumentation.grpc import GrpcAioInstrumentorServer

from ..config import get_settings
from ..infra.redis_client import ensure_consumer_group
from ..infra.vector_store import ensure_collection
from ..logging_setup import configure_logging, get_logger
from ..telemetry import init_tracing
from ._generated import rag_pb2_grpc
from .service import RagServicer

_log = get_logger(__name__)


def _maybe_register_health(server: grpc.aio.Server) -> None:
    """Register the standard gRPC health service if the optional
    package `grpcio-health-checking` is available — useful for
    Kubernetes gRPC probes."""
    try:
        from grpc_health.v1 import health_pb2, health_pb2_grpc  # type: ignore

        class _HealthServicer(health_pb2_grpc.HealthServicer):
            async def Check(self, request, context):
                return health_pb2.HealthCheckResponse(
                    status=health_pb2.HealthCheckResponse.SERVING
                )

        health_pb2_grpc.add_HealthServicer_to_server(_HealthServicer(), server)
        _log.info("grpc_health_service_registered")
    except Exception as exc:  # optional dependency
        _log.info("grpc_health_service_skipped", reason=str(exc))


async def _serve() -> None:
    configure_logging()
    settings = get_settings()
    init_tracing(settings.otel_service_name)

    GrpcAioInstrumentorServer().instrument()

    await ensure_collection()
    await ensure_consumer_group(settings.ingest_stream, settings.ingest_consumer_group)

    server = grpc.aio.server()
    rag_pb2_grpc.add_RagServiceServicer_to_server(RagServicer(), server)

    # Optional: standard gRPC health service (useful for k8s probes).
    _maybe_register_health(server)

    bind_addr = f"[::]:{settings.grpc_port}"
    server.add_insecure_port(bind_addr)
    await server.start()
    _log.info("grpc_server_started", addr=bind_addr)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    await stop.wait()
    _log.info("grpc_server_stopping")
    await server.stop(grace=10)
    _log.info("grpc_server_stopped")


def run() -> None:
    asyncio.run(_serve())


if __name__ == "__main__":
    run()
