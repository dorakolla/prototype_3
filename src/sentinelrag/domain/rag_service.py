"""Core RAG orchestration.

`answer()` is the read-side entry point used by REST, GraphQL, and gRPC.
`process_document()` is the write-side, invoked by ingestion workers.

Design notes:
- Every stage (embed, retrieve, synthesize) is its own span so p50/p99
  slow-downs can be attributed without guesswork.
- If the LLM call fails we still return retrieved context — clients
  render a "context-only" answer rather than a hard error.
- Prompts always include an explicit "say you don't know" guard to keep
  the model grounded in the retrieved passages.
"""

from __future__ import annotations

import time
from typing import Any

from opentelemetry import trace

from ..config import get_settings
from ..infra import llm as llm_client
from ..infra import vector_store
from ..infra.vector_store import RetrievedChunk
from ..logging_setup import get_logger
from ..metrics import (
    INGEST_STAGE_LATENCY,
    QUERY_LATENCY,
    QUERY_RETRIEVED_CHUNKS,
)
from ..telemetry import tracer
from .chunking import chunk_text
from .models import Citation, QueryAnswer

_log = get_logger(__name__)
_tracer: trace.Tracer = tracer("sentinelrag.rag")


# ---------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------

async def process_document(
    tenant_id: str,
    doc_id: str,
    text: str,
    metadata: dict[str, Any],
) -> int:
    """Chunk -> embed -> upsert. Returns number of chunks written."""
    settings = get_settings()

    with _tracer.start_as_current_span("rag.process_document") as span:
        span.set_attribute("tenant_id", tenant_id)
        span.set_attribute("doc_id", doc_id)

        # Chunk
        t0 = time.perf_counter()
        chunks = chunk_text(
            text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        INGEST_STAGE_LATENCY.labels(stage="chunk").observe(time.perf_counter() - t0)
        span.set_attribute("chunks", len(chunks))
        if not chunks:
            return 0

        # Embed
        t0 = time.perf_counter()
        vectors = await llm_client.embed(chunks)
        INGEST_STAGE_LATENCY.labels(stage="embed").observe(time.perf_counter() - t0)

        # Upsert
        t0 = time.perf_counter()
        triples = [
            (chunk, vec, {**metadata, "chunk_index": idx})
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        n = await vector_store.upsert_chunks(tenant_id, doc_id, triples)
        INGEST_STAGE_LATENCY.labels(stage="upsert").observe(time.perf_counter() - t0)

        _log.info(
            "document_processed",
            tenant_id=tenant_id,
            doc_id=doc_id,
            chunks=n,
        )
        return n


# ---------------------------------------------------------------------
# Read path
# ---------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are SentinelRAG, a careful assistant. Answer ONLY from the provided "
    "context. If the context is insufficient, reply exactly: "
    "\"I don't have enough information to answer that.\" "
    "Cite supporting chunks inline as [#1], [#2], etc."
)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[#{i}] (doc={c.doc_id}) {c.text}")
    return "\n\n".join(parts)


def _to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    out: list[Citation] = []
    for c in chunks:
        snippet = c.text if len(c.text) <= 280 else c.text[:277] + "..."
        out.append(
            Citation(
                doc_id=c.doc_id,
                chunk_id=c.chunk_id,
                score=c.score,
                snippet=snippet,
            )
        )
    return out


async def answer(
    *,
    tenant_id: str,
    question: str,
    top_k: int,
    doc_id: str | None = None,
    synthesize: bool = True,
    transport: str = "rest",
) -> QueryAnswer:
    """Run the full RAG query pipeline."""
    start = time.perf_counter()

    with _tracer.start_as_current_span("rag.answer") as span:
        span.set_attribute("tenant_id", tenant_id)
        span.set_attribute("transport", transport)
        span.set_attribute("top_k", top_k)

        # 1. Embed the question.
        with _tracer.start_as_current_span("rag.embed_query"):
            q_vecs = await llm_client.embed([question])
        if not q_vecs:
            return QueryAnswer(
                question=question,
                answer="",
                citations=[],
                grounded=False,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 2. Vector search.
        with _tracer.start_as_current_span("rag.retrieve") as rspan:
            chunks = await vector_store.search(
                tenant_id=tenant_id,
                query_vector=q_vecs[0],
                top_k=top_k,
                doc_id=doc_id,
            )
            rspan.set_attribute("hits", len(chunks))
            QUERY_RETRIEVED_CHUNKS.observe(len(chunks))

        if not chunks:
            QUERY_LATENCY.labels(transport=transport).observe(time.perf_counter() - start)
            return QueryAnswer(
                question=question,
                answer="I don't have enough information to answer that.",
                citations=[],
                grounded=False,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 3. Synthesize (optional / graceful).
        generated = ""
        grounded = False
        if synthesize:
            with _tracer.start_as_current_span("rag.synthesize") as sspan:
                try:
                    ctx = _format_context(chunks)
                    msgs = [
                        llm_client.ChatMessage(role="system", content=_SYSTEM_PROMPT),
                        llm_client.ChatMessage(
                            role="user",
                            content=f"Context:\n{ctx}\n\nQuestion: {question}",
                        ),
                    ]
                    generated = await llm_client.chat(msgs)
                    grounded = bool(generated)
                    sspan.set_attribute("grounded", grounded)
                except Exception as exc:
                    _log.warning("llm_synthesis_failed", error=str(exc))
                    sspan.set_attribute("error", True)
                    # Graceful degradation — surface context, explain failure.
                    generated = (
                        "LLM synthesis is currently unavailable. "
                        "Returning retrieved context for manual review."
                    )

        latency = time.perf_counter() - start
        QUERY_LATENCY.labels(transport=transport).observe(latency)

        return QueryAnswer(
            question=question,
            answer=generated,
            citations=_to_citations(chunks),
            grounded=grounded,
            latency_ms=latency * 1000,
        )
