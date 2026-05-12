"""Async Redis client factory.

A single `Redis` instance is shared per process. It exposes both the
regular command surface and Streams primitives (XADD/XREADGROUP/XACK).
"""

from __future__ import annotations

from functools import lru_cache

import redis.asyncio as aioredis

from ..config import get_settings
from ..metrics import DEPENDENCY_UP


@lru_cache(maxsize=1)
def get_redis() -> aioredis.Redis:
    settings = get_settings()
    return aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
        health_check_interval=30,
    )


async def ensure_consumer_group(stream: str, group: str) -> None:
    """Create the consumer group if it does not exist.

    Uses MKSTREAM so the group can be created even before the first
    message is produced.
    """
    r = get_redis()
    try:
        await r.xgroup_create(name=stream, groupname=group, id="0", mkstream=True)
    except aioredis.ResponseError as exc:
        # BUSYGROUP means the group already exists — that's fine.
        if "BUSYGROUP" not in str(exc):
            raise


async def ping_redis() -> bool:
    try:
        r = get_redis()
        pong = await r.ping()
        DEPENDENCY_UP.labels(dependency="redis").set(1 if pong else 0)
        return bool(pong)
    except Exception:
        DEPENDENCY_UP.labels(dependency="redis").set(0)
        return False
