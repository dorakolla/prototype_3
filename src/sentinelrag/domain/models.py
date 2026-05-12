"""Domain models shared across API, gRPC, and workers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1, max_length=128)
    doc_id: str = Field(..., min_length=1, max_length=256)
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestAccepted(BaseModel):
    accepted: bool = True
    message_id: str
    doc_id: str


class QueryRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1, max_length=128)
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None
    synthesize: bool = True


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    score: float
    snippet: str


class QueryAnswer(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool  # False if LLM was skipped or unavailable
    latency_ms: float


class HealthStatus(BaseModel):
    status: str
    dependencies: dict[str, bool]
