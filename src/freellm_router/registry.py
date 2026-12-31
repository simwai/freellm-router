"""OpenRouter free-model registry discovery.

Scrapes the public OpenRouter ``/models`` catalog, keeps only the zero-cost
entries (prompt AND completion priced at ``"0"``), and writes a registry in
the same ``{"data": [{"id": ...}]}`` shape used throughout the library.

The catalog rotates often; a stale slug is skipped at probe and route time
(never a 404 mid-loop), and re-running discovery refreshes the list.

Requires ``httpx`` (install with ``pip install "freellm-router[http]"``).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_FREE_REGISTRY = "openrouter_registry.json"


def _is_free(pricing: Any) -> bool:
    """Zero prompt AND zero completion cost; anything else is not free."""
    if not isinstance(pricing, dict):
        return False
    prompt = str(pricing.get("prompt", "1")).strip()
    completion = str(pricing.get("completion", "1")).strip()
    return prompt in ("0", "0.0", "0.00") and completion in ("0", "0.0", "0.00")


def free_registry(payload: dict) -> dict:
    """Filter the /models payload down to the free tier, library-registry shape."""
    entries = payload.get("data", []) if isinstance(payload, dict) else []
    data: list[dict[str, Any]] = []
    for m in entries:
        if not isinstance(m, dict) or not m.get("id") or not _is_free(m.get("pricing")):
            continue
        mid = str(m["id"])
        entry: dict[str, Any] = {
            "id": mid,
            "object": "model",
            "created": m.get("created", 0),
            "owned_by": mid.split("/", 1)[0] if "/" in mid else mid,
            "context_length": m.get("context_length"),
        }
        for key in ("benchmarks", "supported_parameters", "expiration_date"):
            if key in m:
                entry[key] = m[key]
        data.append(entry)
    return {"object": "list", "discovered_at": time.time(), "data": data}


def registry_age_hours(reg: dict, now: float | None = None) -> float | None:
    """Hours since the catalog scrape; None when unknown (never scraped)."""
    if not isinstance(reg, dict):
        return None
    ts = reg.get("discovered_at")
    if not isinstance(ts, (int, float)) or ts <= 0:
        return None
    now = time.time() if now is None else now
    return (now - float(ts)) / 3600.0


def load_registry(registry_path: str) -> dict[str, Any]:
    """Load a registry JSON file; missing file returns empty dict."""
    import json
    from pathlib import Path

    p = Path(registry_path)
    if not p.exists():
        return {}
    try:
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {}


async def discover_openrouter_models(
    base_url: str = DEFAULT_OPENROUTER_BASE,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    """Scrape /models and return the free-tier registry dict.

    The catalog endpoint is public (no key); transient failures get a few
    backoff attempts, a persistent one propagates.
    """
    payload: dict | None = None
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"), timeout=60.0, transport=transport
    ) as client:
        for attempt in range(3):
            try:
                r = await client.get("/models")
                r.raise_for_status()
                payload = r.json()
                break
            except (httpx.TimeoutException, httpx.TransportError) as e:
                if attempt == 2:
                    raise RuntimeError(
                        f"openrouter discovery transport failure after 3 attempts: {e}"
                    ) from e
                await asyncio.sleep(2.0 * (attempt + 1))
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                # retryable statuses
                if status in {408, 409, 425, 429, 500, 502, 503, 504} and attempt < 2:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"openrouter discovery failed: HTTP {status}") from e
    if payload is None:
        raise RuntimeError("openrouter discovery exhausted retries without a verdict")
    return free_registry(payload)


__all__ = [
    "DEFAULT_OPENROUTER_BASE",
    "DEFAULT_FREE_REGISTRY",
    "discover_openrouter_models",
    "free_registry",
    "load_registry",
    "registry_age_hours",
]
