"""Qdrant-backed vector store (async).

Responsibilities:
- Lazy collection bootstrap (idempotent).
- Upsert chunks with tenant-scoped payloads.
- Filtered similarity search by tenant.

We keep the surface small and domain-shaped so the rest of the app
never talks to Qdrant types directly — makes the backend swappable
(e.g., pgvector, Weaviate, Milvus) with no call-site changes.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from ..config import get_settings
from ..logging_setup import get_logger
from ..metrics import DEPENDENCY_UP

_log = get_logger(__name__)


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    score: float
    metadata: dict[str, Any]


@lru_cache(maxsize=1)
def _client() -> AsyncQdrantClient:
    settings = get_settings()
    return AsyncQdrantClient(url=settings.qdrant_url, prefer_grpc=False)


async def ensure_collection() -> None:
    """Create the collection on first use. Safe to call repeatedly."""
    settings = get_settings()
    client = _client()

    exists = await client.collection_exists(settings.qdrant_collection)
    if exists:
        return

    await client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qm.VectorParams(
            size=settings.embedding_dim,
            distance=qm.Distance.COSINE,
        ),
    )
    # Payload indexes we'll filter on — big win for multi-tenant scale.
    await client.create_payload_index(
        collection_name=settings.qdrant_collection,
        field_name="tenant_id",
        field_schema=qm.PayloadSchemaType.KEYWORD,
    )
    await client.create_payload_index(
        collection_name=settings.qdrant_collection,
        field_name="doc_id",
        field_schema=qm.PayloadSchemaType.KEYWORD,
    )
    _log.info("qdrant_collection_created", collection=settings.qdrant_collection)


async def upsert_chunks(
    tenant_id: str,
    doc_id: str,
    chunks: Sequence[tuple[str, list[float], dict[str, Any]]],
) -> int:
    """Upsert (chunk_text, embedding, metadata) triples.

    Returns the number of points written.
    """
    if not chunks:
        return 0

    settings = get_settings()
    client = _client()

    points: list[qm.PointStruct] = []
    for text, vector, meta in chunks:
        chunk_id = str(uuid.uuid4())
        payload = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "text": text,
            **meta,
        }
        points.append(qm.PointStruct(id=chunk_id, vector=vector, payload=payload))

    await client.upsert(
        collection_name=settings.qdrant_collection,
        points=points,
        wait=True,
    )
    return len(points)


async def search(
    tenant_id: str,
    query_vector: list[float],
    top_k: int,
    doc_id: str | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    client = _client()

    must: list[qm.FieldCondition] = [
        qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id)),
    ]
    if doc_id:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)))

    res = await client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=top_k,
        query_filter=qm.Filter(must=must),
        with_payload=True,
    )

    out: list[RetrievedChunk] = []
    for hit in res:
        p = hit.payload or {}
        out.append(
            RetrievedChunk(
                chunk_id=str(p.get("chunk_id", hit.id)),
                doc_id=str(p.get("doc_id", "")),
                tenant_id=str(p.get("tenant_id", tenant_id)),
                text=str(p.get("text", "")),
                score=float(hit.score),
                metadata={
                    k: v
                    for k, v in p.items()
                    if k not in {"chunk_id", "doc_id", "tenant_id", "text"}
                },
            )
        )
    return out


async def ping_qdrant() -> bool:
    try:
        await _client().get_collections()
        DEPENDENCY_UP.labels(dependency="qdrant").set(1)
        return True
    except Exception:
        DEPENDENCY_UP.labels(dependency="qdrant").set(0)
        return False
