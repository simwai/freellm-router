"""Shared fixtures and mock clients for freellm-router tests."""

from __future__ import annotations

from typing import Any

import pytest

from freellm_router import FreeLlmRouter, LLMUnavailable, ModelHealth

NIM_SLUG = "nvidia/test-fast"
OR_SLUG = "vendor/model:free"


class _ScriptedClient:
    """A mock LLMClient that replays scripted responses per (model, attempt).

    Each entry in a model's queue is one call attempt. Exceptions count as
    failed attempts; the client walks the queue until success or exhaustion,
    mirroring a real client's max_attempts behavior.
    """

    def __init__(
        self,
        script: dict[str, list],
        provider_label: str = "test",
        max_attempts: int = 5,
    ) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []
        self.provider_label = provider_label
        self.enabled = True
        self._closed = False
        self.max_attempts = max_attempts

    def head_model(self, model: str) -> str:
        return model

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
        response_format: dict | None = None,
    ) -> dict[str, Any] | None:
        result = await self._walk(model, parse=False)
        return result

    async def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 12000,
    ) -> dict | None:
        result = await self._walk(model, parse=True)
        return result

    async def _walk(self, model: str, parse: bool) -> dict[str, Any] | None:
        """Walk the script queue for one model; succeed on first non-exception."""
        queue = self.script.get(model, [])
        attempts = 0
        for item in queue:
            if attempts >= self.max_attempts:
                break
            attempts += 1
            self.calls.append(model)
            if isinstance(item, Exception):
                if parse:
                    continue  # try next attempt
                return None  # chat: non-raising, just fail this attempt
            return item
        # exhausted
        if parse:
            raise LLMUnavailable(
                f"{self.provider_label} exhausted: {model}",
                outcomes=[(model, "transient", 0.0)] * attempts,
            )
        return None

    async def close(self) -> None:
        self._closed = True


def _ok(body: dict) -> dict:
    return body


def _dead(model: str, n: int = 10) -> list[Exception]:
    return [LLMUnavailable(f"{model}: 503 overloaded", outcomes=[(model, "transient", 0.0)])] * n


def _router(
    primary_script: dict,
    fallback_script: dict | None = None,
    fallback_model: str | None = OR_SLUG,
    health: ModelHealth | None = None,
    auto_select: bool = True,
    **kw,
) -> tuple[FreeLlmRouter, _ScriptedClient, _ScriptedClient | None]:
    primary = _ScriptedClient(primary_script, provider_label="NIM")
    fallback: _ScriptedClient | None = None
    if fallback_script is not None:
        fallback = _ScriptedClient(
            fallback_script or {}, provider_label="OpenRouter"
        )
    router = FreeLlmRouter(
        primary,
        fallback,
        fallback_model=fallback_model,
        health=health,
        auto_select=auto_select,
        **kw,
    )
    return router, primary, fallback


@pytest.fixture
def health() -> ModelHealth:
    return ModelHealth()
