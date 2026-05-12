"""gRPC service implementation.

Mirrors the REST/GraphQL capabilities so internal callers can use
whichever transport suits them. Protobuf stubs are imported lazily
from `_generated` to keep import-time side effects (and failures on
a missing `grpc_tools.protoc` run) contained.
"""

from __future__ import annotations

from typing import AsyncIterator

import grpc
import orjson

from ..config import get_settings
from ..domain import rag_service
from ..domain.models import IngestRequest as IngestRequestModel
from ..infra.redis_client import get_redis
from ..logging_setup import get_logger
from ..metrics import INGEST_ENQUEUED
from ._generated import rag_pb2, rag_pb2_grpc

_log = get_logger(__name__)


class RagServicer(rag_pb2_grpc.RagServiceServicer):
    async def Ask(
        self,
        request: rag_pb2.AskRequest,
        context: grpc.aio.ServicerContext,
    ) -> rag_pb2.AskResponse:
        try:
            ans = await rag_service.answer(
                tenant_id=request.tenant_id,
                question=request.question,
                top_k=request.top_k or 5,
                doc_id=request.doc_id or None,
                synthesize=request.synthesize,
                transport="grpc",
            )
        except Exception as exc:
            _log.exception("grpc_ask_failed", error=str(exc))
            await context.abort(grpc.StatusCode.INTERNAL, "internal error")

        return rag_pb2.AskResponse(
            question=ans.question,
            answer=ans.answer,
            grounded=ans.grounded,
            latency_ms=ans.latency_ms,
            citations=[
                rag_pb2.Citation(
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                    score=c.score,
                    snippet=c.snippet,
                )
                for c in ans.citations
            ],
        )

    async def StreamRetrieve(
        self,
        request: rag_pb2.AskRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[rag_pb2.RetrievedChunk]:
        # Reuse the full answer path but stream citations back as they
        # become available. For simplicity we run retrieval once then
        # fan out — a richer impl could stream incremental top-k.
        ans = await rag_service.answer(
            tenant_id=request.tenant_id,
            question=request.question,
            top_k=request.top_k or 5,
            doc_id=request.doc_id or None,
            synthesize=False,  # pure retrieval for the stream endpoint
            transport="grpc",
        )
        for c in ans.citations:
            yield rag_pb2.RetrievedChunk(
                doc_id=c.doc_id,
                chunk_id=c.chunk_id,
                score=c.score,
                text=c.snippet,
            )

    async def Ingest(
        self,
        request: rag_pb2.IngestRequest,
        context: grpc.aio.ServicerContext,
    ) -> rag_pb2.IngestAck:
        metadata: dict = {}
        if request.metadata_json:
            try:
                metadata = orjson.loads(request.metadata_json)
            except orjson.JSONDecodeError:
                metadata = {}

        req = IngestRequestModel(
            tenant_id=request.tenant_id,
            doc_id=request.doc_id,
            text=request.text,
            metadata=metadata,
        )

        settings = get_settings()
        r = get_redis()
        message_id = await r.xadd(
            settings.ingest_stream,
            {
                "tenant_id": req.tenant_id,
                "doc_id": req.doc_id,
                "text": req.text,
                "metadata": orjson.dumps(req.metadata).decode("utf-8"),
                "attempt": "0",
            },
            maxlen=100_000,
            approximate=True,
        )
        INGEST_ENQUEUED.labels(tenant=req.tenant_id).inc()

        return rag_pb2.IngestAck(
            message_id=str(message_id),
            doc_id=req.doc_id,
            accepted=True,
        )
