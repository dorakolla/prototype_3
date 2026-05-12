"""LLM + embeddings client (OpenAI-compatible HTTP API).

Using httpx directly (instead of the official SDK) keeps the footprint
small and makes it trivial to point at any OpenAI-compatible server:
Azure OpenAI, Ollama, vLLM, LM Studio, together.ai, etc.

Exponential backoff with tenacity for resilience against transient 5xx/
429 responses, which is essential for any LLM integration in prod.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..config import get_settings
from ..logging_setup import get_logger
from ..metrics import DEPENDENCY_UP, LLM_TOKENS

_log = get_logger(__name__)


@dataclass(slots=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@lru_cache(maxsize=1)
def _http_client() -> httpx.AsyncClient:
    settings = get_settings()
    return httpx.AsyncClient(
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_s,
        headers={
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        },
    )


_RETRYABLE = (
    httpx.TimeoutException,
    httpx.TransportError,
    httpx.HTTPStatusError,
)


async def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    client = _http_client()

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=8.0),
        retry=retry_if_exception_type(_RETRYABLE),
        reraise=True,
    ):
        with attempt:
            resp = await client.post(path, json=payload)
            # Retry on 429 + 5xx; raise for the rest.
            if resp.status_code in (429,) or 500 <= resp.status_code < 600:
                raise httpx.HTTPStatusError(
                    f"LLM provider {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            return resp.json()

    raise RuntimeError("unreachable")  # pragma: no cover


async def embed(texts: list[str]) -> list[list[float]]:
    """Return an embedding vector per input text."""
    if not texts:
        return []
    settings = get_settings()
    data = await _post(
        "/embeddings",
        {"model": settings.embedding_model, "input": texts},
    )
    vectors = [item["embedding"] for item in data["data"]]

    usage = data.get("usage") or {}
    if "prompt_tokens" in usage:
        LLM_TOKENS.labels(direction="prompt").inc(usage["prompt_tokens"])
    return vectors


async def chat(
    messages: list[ChatMessage],
    *,
    temperature: float = 0.2,
    max_tokens: int = 512,
) -> str:
    settings = get_settings()
    data = await _post(
        "/chat/completions",
        {
            "model": settings.llm_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )

    usage = data.get("usage") or {}
    if "prompt_tokens" in usage:
        LLM_TOKENS.labels(direction="prompt").inc(usage["prompt_tokens"])
    if "completion_tokens" in usage:
        LLM_TOKENS.labels(direction="completion").inc(usage["completion_tokens"])

    choices = data.get("choices") or []
    if not choices:
        return ""
    return str(choices[0]["message"]["content"]).strip()


async def ping_llm() -> bool:
    """Cheap healthcheck — just lists models. Providers that don't
    support /models return 404; we treat that as 'up' since the API
    surface responded."""
    try:
        client = _http_client()
        resp = await client.get("/models", timeout=5.0)
        up = resp.status_code < 500
        DEPENDENCY_UP.labels(dependency="llm").set(1 if up else 0)
        return up
    except Exception:
        DEPENDENCY_UP.labels(dependency="llm").set(0)
        return False
