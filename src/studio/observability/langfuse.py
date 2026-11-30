"""Construct a Langfuse client only when both keys are set."""

from __future__ import annotations

from typing import Any

from studio.config import Settings


def build_langfuse_client(settings: Settings) -> Any | None:
    if not settings.langfuse_enabled:
        return None
    from langfuse import Langfuse

    assert settings.langfuse_public_key is not None
    assert settings.langfuse_secret_key is not None
    return Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_host,
    )
