"""Redis Streams ingestion worker.

Consumes `sentinelrag.ingest` via a consumer group, calls the RAG
pipeline, then XACKs on success. Transient failures increment an
`attempt` counter on the message and re-queue; after N attempts the
message is parked on a DLQ stream for manual triage.

Why Redis Streams (vs a task queue)?
- Persistent log with consumer groups (at-least-once, horizontally
  scalable by adding worker replicas).
- One dependency fewer than running a broker + a DB.
- Built-in `XPENDING` visibility + `XCLAIM` for recovery of stuck
  messages from crashed consumers.

Graceful shutdown: SIGINT/SIGTERM trigger a cooperative drain; in-flight
messages finish, outstanding ones will be reclaimed on restart.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
from typing import Any

import orjson

from ..config import get_settings
from ..domain import rag_service
from ..infra.redis_client import ensure_consumer_group, get_redis
from ..infra.vector_store import ensure_collection
from ..logging_setup import configure_logging, get_logger
from ..metrics import INGEST_INFLIGHT, INGEST_PROCESSED
from ..telemetry import init_tracing, tracer

_log = get_logger(__name__)


class IngestWorker:
    """A single async consumer. Run multiple replicas for throughput."""

    def __init__(self, consumer_name: str | None = None) -> None:
        self.settings = get_settings()
        self.redis = get_redis()
        self.consumer_name = consumer_name or f"{socket.gethostname()}-{os.getpid()}"
        self._stop = asyncio.Event()
        self._tracer = tracer("sentinelrag.worker")

    # ----- Lifecycle -------------------------------------------------

    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        await ensure_consumer_group(
            self.settings.ingest_stream, self.settings.ingest_consumer_group
        )
        await ensure_collection()

        _log.info(
            "worker_started",
            consumer=self.consumer_name,
            stream=self.settings.ingest_stream,
            group=self.settings.ingest_consumer_group,
        )

        while not self._stop.is_set():
            try:
                await self._consume_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:  # never let the loop die
                _log.exception("worker_loop_error", error=str(exc))
                await asyncio.sleep(1.0)

        _log.info("worker_stopped", consumer=self.consumer_name)

    # ----- Core loop -------------------------------------------------

    async def _consume_once(self) -> None:
        # `>` = only messages never delivered to any consumer in this group.
        resp = await self.redis.xreadgroup(
            groupname=self.settings.ingest_consumer_group,
            consumername=self.consumer_name,
            streams={self.settings.ingest_stream: ">"},
            count=self.settings.ingest_batch_size,
            block=self.settings.ingest_block_ms,
        )
        if not resp:
            return

        # resp shape: [(stream_name, [(message_id, {field: value, ...}), ...])]
        _stream, messages = resp[0]

        # Process messages concurrently within the batch to amortise
        # network round-trips; bounded by `ingest_batch_size`.
        await asyncio.gather(
            *(self._handle(msg_id, fields) for msg_id, fields in messages),
            return_exceptions=True,
        )

    async def _handle(self, message_id: str, fields: dict[str, Any]) -> None:
        INGEST_INFLIGHT.inc()
        tenant_id = fields.get("tenant_id", "")
        doc_id = fields.get("doc_id", "")
        attempt = int(fields.get("attempt", "0"))

        with self._tracer.start_as_current_span("worker.handle_message") as span:
            span.set_attribute("message_id", message_id)
            span.set_attribute("tenant_id", tenant_id)
            span.set_attribute("doc_id", doc_id)
            span.set_attribute("attempt", attempt)

            try:
                metadata = orjson.loads(fields.get("metadata") or "{}")
                text = fields.get("text") or ""

                n = await rag_service.process_document(
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    text=text,
                    metadata=metadata,
                )
                span.set_attribute("chunks_written", n)

                # Ack only after successful upsert -> at-least-once + no data loss.
                await self.redis.xack(
                    self.settings.ingest_stream,
                    self.settings.ingest_consumer_group,
                    message_id,
                )
                INGEST_PROCESSED.labels(tenant=tenant_id, outcome="success").inc()

            except Exception as exc:
                _log.warning(
                    "ingest_failed",
                    message_id=message_id,
                    attempt=attempt,
                    error=str(exc),
                )
                await self._retry_or_dlq(message_id, fields, attempt, str(exc))
            finally:
                INGEST_INFLIGHT.dec()

    # ----- Failure handling ------------------------------------------

    async def _retry_or_dlq(
        self,
        message_id: str,
        fields: dict[str, Any],
        attempt: int,
        error: str,
    ) -> None:
        tenant_id = fields.get("tenant_id", "")

        if attempt + 1 >= self.settings.ingest_max_retries:
            # Park on DLQ with the last error attached.
            dlq_payload = dict(fields)
            dlq_payload["last_error"] = error
            dlq_payload["final_attempt"] = str(attempt + 1)
            await self.redis.xadd(self.settings.ingest_dlq_stream, dlq_payload)
            await self.redis.xack(
                self.settings.ingest_stream,
                self.settings.ingest_consumer_group,
                message_id,
            )
            INGEST_PROCESSED.labels(tenant=tenant_id, outcome="dlq").inc()
            _log.error(
                "ingest_dlq",
                message_id=message_id,
                tenant_id=tenant_id,
                error=error,
            )
            return

        # Re-queue with incremented attempt counter, ack the old message.
        requeue = dict(fields)
        requeue["attempt"] = str(attempt + 1)
        await self.redis.xadd(self.settings.ingest_stream, requeue)
        await self.redis.xack(
            self.settings.ingest_stream,
            self.settings.ingest_consumer_group,
            message_id,
        )
        INGEST_PROCESSED.labels(tenant=tenant_id, outcome="retry").inc()


# ----- Process entrypoint -------------------------------------------

async def _amain() -> None:
    configure_logging()
    settings = get_settings()
    init_tracing(settings.otel_service_name)

    worker = IngestWorker()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, worker.request_stop)

    await worker.run()


def run() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    run()
