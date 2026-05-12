"""GraphQL schema (Strawberry) exposing the same capabilities as REST.

Why both REST and GraphQL? Different consumers prefer different shapes:
UI teams love GraphQL's selective fields + single round-trip; backend/
CLI consumers prefer REST's simplicity. Exposing both from one core
service avoids the usual drift between them.
"""

from __future__ import annotations

from typing import Any

import strawberry
from strawberry.fastapi import GraphQLRouter

from ..domain import rag_service
from ..domain.models import IngestRequest as IngestRequestModel
from .stream_publisher import publish_ingest


@strawberry.type
class Citation:
    doc_id: str
    chunk_id: str
    score: float
    snippet: str


@strawberry.type
class QueryAnswer:
    question: str
    answer: str
    grounded: bool
    latency_ms: float
    citations: list[Citation]


@strawberry.type
class IngestAck:
    message_id: str
    doc_id: str
    accepted: bool


@strawberry.input
class IngestInput:
    tenant_id: str
    doc_id: str
    text: str
    metadata_json: str | None = None  # JSON-encoded string, kept simple


@strawberry.type
class Query:
    @strawberry.field
    async def ask(
        self,
        tenant_id: str,
        question: str,
        top_k: int = 5,
        doc_id: str | None = None,
        synthesize: bool = True,
    ) -> QueryAnswer:
        ans = await rag_service.answer(
            tenant_id=tenant_id,
            question=question,
            top_k=top_k,
            doc_id=doc_id,
            synthesize=synthesize,
            transport="graphql",
        )
        return QueryAnswer(
            question=ans.question,
            answer=ans.answer,
            grounded=ans.grounded,
            latency_ms=ans.latency_ms,
            citations=[
                Citation(
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                    score=c.score,
                    snippet=c.snippet,
                )
                for c in ans.citations
            ],
        )


@strawberry.type
class Mutation:
    @strawberry.mutation
    async def ingest_document(self, input: IngestInput) -> IngestAck:
        import orjson

        meta: dict[str, Any] = {}
        if input.metadata_json:
            try:
                meta = orjson.loads(input.metadata_json)
            except orjson.JSONDecodeError:
                meta = {}
        req = IngestRequestModel(
            tenant_id=input.tenant_id,
            doc_id=input.doc_id,
            text=input.text,
            metadata=meta,
        )
        msg_id = await publish_ingest(req)
        return IngestAck(message_id=msg_id, doc_id=req.doc_id, accepted=True)


schema = strawberry.Schema(query=Query, mutation=Mutation)
graphql_router = GraphQLRouter(schema, path="/graphql")
