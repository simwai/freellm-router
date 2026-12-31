"""Provider-agnostic LLM client protocol and shared exceptions.

``LLMClient`` is a structural protocol (`@runtime_checkable`): any class that
implements `enabled`, `provider_label`, `head_model`, `chat`, `chat_json`, and
`close` can be plugged into :class:`freellm_router.router.FreeLlmRouter` as a
primary or fallback leg. No dependency on NIM, OpenRouter, httpx, or any SDK.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class LLMUnavailable(RuntimeError):
    """No LLM could answer; the chain is exhausted.

    Raised by ``chat_json`` when every routed provider is exhausted (or the
    surviving one is). The combined message carries each provider's own attempt
    log so the caller sees failures separately. ``chat`` keeps the legacy
    non-raising contract: it returns None when no provider could answer.

    ``outcomes`` carries per-attempt ``(model, class, latency)`` triples so
    callers can classify failures without parsing text.
    """

    def __init__(
        self,
        message: str,
        outcomes: list[tuple[str, str, float]] | None = None,
    ):
        super().__init__(message)
        self.outcomes = outcomes or []


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic LLM client interface.

    Implement this protocol (or just provide the same members) to use your
    provider with FreeLlmRouter. The router only touches:

    - ``enabled`` -- is this leg available right now?
    - ``provider_label`` -- name used in exhaustion messages
    - ``head_model(model)`` -- the slug this leg should be dialed on first
      (pins, pool selection, etc. live in your implementation)
    - ``chat`` / ``chat_json`` -- make the call; return the parsed/body dict
      or None on exhaustion (chat) / raise LLMUnavailable (chat_json)
    - ``close`` -- cleanup aiohttp/httpx clients, persist telemetry, etc.
    """

    @property
    def enabled(self) -> bool:
        ...

    @property
    def provider_label(self) -> str:
        ...

    def head_model(self, model: str) -> str:
        ...

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
        response_format: dict | None = None,
    ) -> dict[str, Any] | None:
        ...

    async def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 12000,
    ) -> dict | None:
        ...

    async def close(self) -> None:
        ...


__all__ = ["LLMClient", "LLMUnavailable"]
