"""Publishes ingest jobs onto the Redis Stream.

The API path is intentionally thin: validate + enqueue + return 202. All
heavy lifting is deferred to the worker so we can accept traffic bursts
without blocking request threads or losing data on pod restarts
(streams are persisted in Redis AOF).
"""

from __future__ import annotations

import orjson

from ..config import get_settings
from ..domain.models import IngestRequest
from ..infra.redis_client import get_redis
from ..metrics import INGEST_ENQUEUED


async def publish_ingest(req: IngestRequest) -> str:
    r = get_redis()
    settings = get_settings()
    payload = {
        "tenant_id": req.tenant_id,
        "doc_id": req.doc_id,
        "text": req.text,
        "metadata": orjson.dumps(req.metadata).decode("utf-8"),
        "attempt": "0",
    }
    message_id = await r.xadd(
        settings.ingest_stream,
        payload,
        maxlen=100_000,  # cap stream length; protects disk usage
        approximate=True,
    )
    INGEST_ENQUEUED.labels(tenant=req.tenant_id).inc()
    return str(message_id)
