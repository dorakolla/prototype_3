"""REST routes: ingest, query, health."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from ..domain import rag_service
from ..domain.models import (
    HealthStatus,
    IngestAccepted,
    IngestRequest,
    QueryAnswer,
    QueryRequest,
)
from ..infra.llm import ping_llm
from ..infra.redis_client import ping_redis
from ..infra.vector_store import ping_qdrant
from .auth import require_token
from .stream_publisher import publish_ingest

router = APIRouter(prefix="/v1", tags=["sentinelrag"])


@router.post(
    "/ingest",
    response_model=IngestAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue a document for asynchronous ingestion.",
)
async def ingest(body: IngestRequest, _token: str = Depends(require_token)) -> IngestAccepted:
    message_id = await publish_ingest(body)
    return IngestAccepted(message_id=message_id, doc_id=body.doc_id)


@router.post(
    "/query",
    response_model=QueryAnswer,
    summary="Retrieve + synthesize an answer grounded in the corpus.",
)
async def query(body: QueryRequest, _token: str = Depends(require_token)) -> QueryAnswer:
    return await rag_service.answer(
        tenant_id=body.tenant_id,
        question=body.question,
        top_k=body.top_k,
        doc_id=body.doc_id,
        synthesize=body.synthesize,
        transport="rest",
    )


# ---- Health / liveness / readiness -----------------------------------

health_router = APIRouter(tags=["health"])


@health_router.get("/livez", summary="Liveness probe (process is up).")
async def livez() -> dict[str, str]:
    return {"status": "ok"}


@health_router.get(
    "/healthz",
    response_model=HealthStatus,
    summary="Readiness probe (dependencies are reachable).",
)
async def healthz() -> HealthStatus:
    redis_ok, qdrant_ok, llm_ok = (
        await ping_redis(),
        await ping_qdrant(),
        await ping_llm(),
    )
    overall = "ok" if all((redis_ok, qdrant_ok)) else "degraded"
    return HealthStatus(
        status=overall,
        dependencies={"redis": redis_ok, "qdrant": qdrant_ok, "llm": llm_ok},
    )
