"""FreeLlmRouter: multiple LLM providers behind one client-shaped facade.

Routes calls across a primary provider and an optional fallback, promotes a
proven-faster fallback ahead of the primary on measured evidence only
("demote, never drop"), and keeps per-model latency/stability telemetry in a
shared :class:`~freellm_router.health.ModelHealth` sidecar.

Zero provider coupling: the router depends on the structural
:class:`~freellm_router.client.LLMClient` protocol, not on NIM, OpenRouter,
httpx, or any SDK. Bring your own clients.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

from .client import LLMClient, LLMUnavailable
from .health import ModelHealth

logger = logging.getLogger(__name__)


class FreeLlmRouter:
    """Route LLM calls across providers, stats-based promotion, shared health.

    ``chat_json`` raises ``LLMUnavailable`` only when every routed provider is
    exhausted; the combined message carries each provider's own attempt log.
    ``chat`` keeps the legacy non-raising contract: returns None when no
    provider could answer.

    The fallback leg's head is resolved by the fallback client's own
    ``head_model`` (a pinned slug, the quality ladder's best-evidenced
    candidate, or the declared slug). The router orchestrates order; ranking
    lives in the client and the health sidecar.
    """

    def __init__(
        self,
        primary: LLMClient,
        fallback: LLMClient | None = None,
        fallback_model: str | None = None,
        health: ModelHealth | None = None,
        health_path: str | None = None,
        auto_select: bool = True,
        registry_path: str | None = None,
        probe_ttl_hours: float = 24.0,
        probe_total_cap_seconds: float = 300.0,
        probe_parallel: int = 4,
        probe_limit: int = 25,
        probe_fn: Callable[..., Awaitable[dict]] | None = None,
        discover_fn: Callable[..., Awaitable[dict]] | None = None,
        probe_quality: bool = True,
    ):
        self.primary = primary
        self.fallback = fallback
        self.fallback_model = fallback_model
        self.health = health
        self.health_path = health_path
        self.auto_select = bool(auto_select)
        self.registry_path = registry_path
        self.probe_ttl_hours = float(probe_ttl_hours)
        self.probe_total_cap_seconds = float(probe_total_cap_seconds)
        self.probe_parallel = int(probe_parallel)
        self.probe_limit = int(probe_limit)
        self._probe_fn = probe_fn
        self._discover_fn = discover_fn
        self.probe_quality = bool(probe_quality)
        self._maintenance_started = False
        self._maintenance_task: asyncio.Task | None = None
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self.primary.enabled or self._fallback_ready

    @property
    def _fallback_ready(self) -> bool:
        return bool(self.fallback is not None and self.fallback.enabled and self.fallback_model)

    def _route_order(self, model: str) -> list[tuple[LLMClient, str]]:
        """Providers to try, in order: declared order, or stats-promoted.

        The primary leg is dialed on the requested model. The fallback leg's
        head is the client's own answer -- a pinned slug, else the quality
        ladder's best-evidenced candidate, else the declared slug -- so the
        router orchestrates order and never ranks.

        The fallback candidate moves ahead of the primary only when both sides
        have measured scores and the fallback's is strictly better -- a
        promotion on equal or missing evidence would be a guess, not a
        measurement.
        """
        declared: list[tuple[LLMClient, str]] = []
        if self.primary.enabled:
            # Resolve "free" to the best available model from the health sidecar
            if model == "free" and self.health is not None:
                best = self.health.best_model()
                if best is not None:
                    model = best
            declared.append((self.primary, model))
        if self._fallback_ready and self.fallback is not None:
            head = self.fallback.head_model(self.fallback_model or "")
            declared.append((self.fallback, head))
        if len(declared) < 2 or not (self.auto_select and self.health is not None):
            return declared
        fallback_score = self.health.score(declared[1][1])
        primary_score = self.health.score(declared[0][1])
        if fallback_score is None or primary_score is None:
            return declared
        if fallback_score < primary_score:
            return [declared[1], declared[0]]
        return declared

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
        response_format: dict | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_maintenance_task()
        for client, slug in self._route_order(model):
            started = time.monotonic()
            try:
                body = await client.chat(slug, messages, temperature, max_tokens, response_format)
            except Exception:
                latency = time.monotonic() - started
                self._record(slug, latency, "transient")
                continue
            latency = time.monotonic() - started
            if body is not None:
                self._record(slug, latency, "ok")
                return body
            self._record(slug, latency, "unparsable")
        return None

    async def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 12000,
    ) -> dict | None:
        self._ensure_maintenance_task()
        providers = self._route_order(model)
        if not providers:
            return None
        attempts: list[str] = []
        outcomes: list[tuple[str, str, float]] = []
        for client, slug in providers:
            started = time.monotonic()
            try:
                body = await client.chat_json(slug, messages, temperature, max_tokens)
            except LLMUnavailable as e:
                latency = time.monotonic() - started
                attempts.append(f"{client.provider_label}: {e}")
                outcomes.extend(e.outcomes)
                for m, cls, lat in e.outcomes:
                    self._record(m, lat, cls)
                # also record the aggregate attempt
                self._record(slug, latency, "transient")
                continue
            latency = time.monotonic() - started
            self._record(slug, latency, "ok")
            return body
        if not self.primary.enabled:
            attempts.insert(0, f"{self.primary.provider_label}: disabled (no API key)")
        if not self._fallback_ready:
            attempts.append("fallback: not configured (set fallback client and fallback_model)")
        raise LLMUnavailable(
            f"FreeLlmRouter exhausted after {len(attempts)} attempt group(s): "
            + "; ".join(attempts),
            outcomes=outcomes,
        )

    def _record(self, model: str, latency: float, outcome: str) -> None:
        if self.health is not None:
            self.health.record(model, latency, outcome)

    def _ensure_maintenance_task(self) -> None:
        """One bounded maintenance pass per process, spawned on the first
        routed call: refresh the registry when stale, then sweep the
        candidates into the health sidecar.

        Wired only when the router carries a persistent health sidecar: ad-hoc
        test routers (no sidecar) never touch the network here.
        """
        if self._maintenance_started or self.health is None or self.health_path is None:
            return
        if not self._fallback_ready or self.fallback is None:
            return
        if not (self._registry_stale() or self._candidates_stale()):
            return
        self._maintenance_started = True
        self._maintenance_task = asyncio.get_running_loop().create_task(self._run_maintenance())

    def _registry_stale(self) -> bool:
        if not self.registry_path:
            return False
        if self._discover_fn is None:
            return False
        try:
            import json as _json
            from pathlib import Path as _Path
            age_hours = None
            p = _Path(self.registry_path)
            if p.exists():
                try:
                    reg = _json.loads(p.read_text(encoding="utf-8"))
                    ts = reg.get("discovered_at") if isinstance(reg, dict) else None
                    if isinstance(ts, (int, float)) and ts > 0:
                        age_hours = (time.time() - float(ts)) / 3600.0
                except (_json.JSONDecodeError, OSError):
                    pass
            return age_hours is None or age_hours > self.probe_ttl_hours
        except Exception:
            return True

    def _candidates_stale(self) -> bool:
        health = self.health
        fallback = self.fallback
        if health is None or fallback is None:
            return False
        now = time.time()
        fallback_models = getattr(fallback, "fallback_models", None) or []
        candidates = [self.fallback_model or "", *fallback_models]
        candidates = [m for m in dict.fromkeys(m for m in candidates if m) if m]
        return any(
            not health.probe_fresh(m, self.probe_ttl_hours, now=now)
            and not health.is_quarantined(m, now=now)
            for m in candidates
        )

    async def _run_maintenance(self) -> None:
        health = self.health
        fallback = self.fallback
        if health is None or fallback is None:
            return
        fallback_models = getattr(fallback, "fallback_models", None) or []
        try:
            if self.registry_path and self._registry_stale():
                if self._discover_fn is not None:
                    fresh = await self._discover_fn()
                    import json as _json
                    _json.dump(fresh, open(self.registry_path, "w", encoding="utf-8"), indent=2)
            candidates = [self.fallback_model or "", *fallback_models]
            candidates = [m for m in dict.fromkeys(m for m in candidates if m) if m]
            if self._probe_fn is not None:
                await self._probe_fn(
                    models=candidates,
                    registry_path=self.registry_path,
                    health=health,
                    limit=self.probe_limit,
                    parallel=self.probe_parallel,
                    ttl_hours=self.probe_ttl_hours,
                    total_cap_seconds=self.probe_total_cap_seconds,
                    quality=self.probe_quality,
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # maintenance failure is endpoint weather, never a batch error:
            # the sidecar keeps whatever the attempts recorded before the crash
            logger.warning("router maintenance failed err=%s: %s", type(e).__name__, e)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._maintenance_task is not None and not self._maintenance_task.done():
            self._maintenance_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._maintenance_task
        # persist the batch's real-call stats for both providers
        if self.health is not None and self.health_path:
            self.health.save(self.health_path)
        await self.primary.close()
        if self.fallback is not None:
            await self.fallback.close()


__all__ = ["FreeLlmRouter"]
