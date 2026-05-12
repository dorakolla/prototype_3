"""HTTP middleware: metrics + naive in-memory rate limiting.

The rate limiter is a simple fixed-window token bucket per-client. For
real multi-instance deployments swap the backing store for Redis (INCR
with TTL) — the surface stays identical.
"""

from __future__ import annotations

import time
from collections import defaultdict

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from ..metrics import HTTP_LATENCY, HTTP_REQUESTS


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Record per-route latency + request count."""

    async def dispatch(self, request: Request, call_next) -> Response:
        route = request.url.path
        # Skip metrics-endpoint churn so it doesn't dominate its own histogram.
        if route == "/metrics":
            return await call_next(request)

        start = time.perf_counter()
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            status_code = 500
            raise
        finally:
            elapsed = time.perf_counter() - start
            HTTP_LATENCY.labels(method=request.method, route=route).observe(elapsed)
            HTTP_REQUESTS.labels(
                method=request.method, route=route, status=str(status_code)
            ).inc()
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Fixed-window rate limit by client IP (or X-Forwarded-For)."""

    def __init__(self, app, *, max_requests: int = 120, window_seconds: int = 60) -> None:
        super().__init__(app)
        self.max_requests = max_requests
        self.window = window_seconds
        self._buckets: dict[str, list[float]] = defaultdict(list)

    def _client_key(self, request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "anonymous"

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path in {"/metrics", "/healthz", "/livez"}:
            return await call_next(request)

        key = self._client_key(request)
        now = time.monotonic()
        bucket = self._buckets[key]
        cutoff = now - self.window
        # Drop expired timestamps.
        while bucket and bucket[0] < cutoff:
            bucket.pop(0)

        if len(bucket) >= self.max_requests:
            retry_after = int(self.window - (now - bucket[0])) + 1
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded."},
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)
        return await call_next(request)
