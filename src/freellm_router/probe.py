"""OpenRouter candidate probe: entitlement, JSON compliance, latency.

Measures whether the free tier may call a slug, whether it emits one raw JSON
object, and how long that takes. Writes verdicts into the shared
:class:`~freellm_router.health.ModelHealth` sidecar that auto-selection ranks
from.

Bounded by design: configured candidates only (never a catalog sweep),
TTL-gated freshness, bounded parallelism, a total wall-clock cap. A probe
failure is endpoint weather, never an error the operator must fix.

Requires ``httpx`` (install with ``pip install "freellm-router[http]"``).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import httpx

from .client import LLMUnavailable
from .health import ModelHealth
from .registry import load_registry

DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"

# The probe asks for a trivial object ON PURPOSE: it measures whether the
# model emits one raw JSON body at all (entitlement, compliance, latency),
# not hypothesis quality.
PROBE_MESSAGES = [
    {
        "role": "system",
        "content": "OUTPUT CONTRACT: reply with exactly one raw JSON object and nothing else.",
    },
    {"role": "user", "content": 'Return exactly this JSON object: {"ok": true}'},
]
PROBE_MAX_TOKENS = 3000
PROBE_TIMEOUT_SECONDS = 90.0

# probe verdict -> the health-counter outcome the underlying attempt produced
_OUTCOME_FOR = {
    "ok": "ok",
    "non_compliant": "unparsable",
    "not_entitled": "permanent",
    "timeout": "timeout",
    "transient": "transient",
}


def _classify(outcomes: list[tuple[str, str, float]]) -> str:
    """One probe verdict from the per-attempt classes of a single-model chain."""
    classes = {c for _, c, _ in outcomes}
    if "permanent" in classes:
        return "not_entitled"
    if "timeout" in classes:
        return "timeout"
    if "unparsable" in classes:
        return "non_compliant"
    return "transient"


async def _probe_one(
    model: str,
    *,
    client_factory: Callable[[], Any],
) -> tuple[str, float]:
    """Probe one model. Returns (class, latency)."""
    client = client_factory()
    started = time.monotonic()
    try:
        body = await client.chat_json(model, PROBE_MESSAGES, max_tokens=PROBE_MAX_TOKENS)
    except LLMUnavailable as e:
        return _classify(getattr(e, "outcomes", None) or []), time.monotonic() - started
    finally:
        await client.close()
    latency = time.monotonic() - started
    if isinstance(body, dict):
        return "ok", latency
    return "non_compliant", latency


async def probe_openrouter(
    *,
    models: list[str],
    registry_path: str | None = None,
    health: ModelHealth | None = None,
    health_path: str = "model_health.json",
    limit: int = 25,
    parallel: int = 4,
    ttl_hours: float = 24.0,
    total_cap_seconds: float = 300.0,
    api_key: str | None = None,
    force: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    client_factory: Callable[[], Any] | None = None,
) -> dict:
    """Probe OpenRouter slugs for entitlement, compliance, latency.

    The candidate set is the given ``models`` plus, when ``registry_path``
    points at a discover-openrouter scrape, every free-catalog slug -- bounded
    by ``limit`` per run, never-probed slugs first.

    ``health`` (caller-owned store) is recorded into but NOT saved -- the
    router persists the shared sidecar on close; passing None loads and saves
    ``health_path`` directly.
    """
    owned = health is None
    store = health if health is not None else ModelHealth.load(health_path)

    candidates = [m for m in dict.fromkeys(m for m in models if m)]
    if registry_path:
        reg = load_registry(registry_path)
        entries = reg.get("data", []) if isinstance(reg, dict) else []
        candidates += [
            str(m.get("id") or m.get("name"))
            for m in entries
            if isinstance(m, dict) and (m.get("id") or m.get("name"))
        ]
        candidates = [m for m in dict.fromkeys(candidates) if m]

    if force:
        due = [m for m in candidates if not store.is_quarantined(m)]
    else:
        due = [
            m
            for m in candidates
            if not store.probe_fresh(m, ttl_hours) and not store.is_quarantined(m)
        ]
    # never-probed models carry the most information per call
    due.sort(key=lambda m: (store.probe_at(m) is not None, store.probe_at(m) or 0.0, m))
    due = due[: max(0, limit)]

    semaphore = asyncio.Semaphore(max(1, parallel))
    deadline = time.monotonic() + max(0.0, total_cap_seconds)
    results: list[dict] = []
    skipped_cap = 0

    if client_factory is None:
        # default factory: build a short-lived client per probe
        def _default_factory() -> Any:
            # Imported lazily to avoid hard httpx dependency at import time

            # The caller is expected to provide their own client factory;
            # this default is a placeholder that requires httpx-based clients.
            raise RuntimeError(
                "client_factory is required for probe_openrouter; "
                "provide a callable that returns an LLMClient-compatible client"
            )

        client_factory = _default_factory

    async def one(mid: str) -> None:
        nonlocal skipped_cap
        if time.monotonic() >= deadline:
            skipped_cap += 1
            return
        async with semaphore:
            if time.monotonic() >= deadline:
                skipped_cap += 1
                return
            cls, latency = await _probe_one(mid, client_factory=client_factory)
        store.record(mid, latency, _OUTCOME_FOR[cls])
        store.set_probe(mid, cls, latency)
        results.append({"id": mid, "class": cls, "latency": round(latency, 3)})

    if due:
        await asyncio.gather(*(one(m) for m in due))
    if owned:
        store.save(health_path)

    by_class = {
        c: sum(1 for r in results if r["class"] == c)
        for c in ("ok", "non_compliant", "not_entitled", "timeout", "transient")
    }
    return {
        "candidates": len(candidates),
        "due": len(due),
        "probed": len(results),
        "skipped_cap": skipped_cap,
        "by_class": by_class,
        "results": results,
    }


__all__ = [
    "DEFAULT_OPENROUTER_BASE",
    "PROBE_MAX_TOKENS",
    "PROBE_MESSAGES",
    "PROBE_TIMEOUT_SECONDS",
    "probe_openrouter",
]
