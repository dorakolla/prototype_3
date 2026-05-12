"""Lightweight bearer-token auth.

For production, replace with OAuth/OIDC or mTLS. The interface
(`require_token`) is already a FastAPI dependency so the call sites
don't have to change.
"""

from __future__ import annotations

from fastapi import Header, HTTPException, status

from ..config import get_settings


async def require_token(authorization: str | None = Header(default=None)) -> str:
    settings = get_settings()
    expected = f"Bearer {settings.api_token}"
    if authorization != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return settings.api_token
