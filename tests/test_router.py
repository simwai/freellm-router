"""FreeLlmRouter: provider-agnostic fallback routing contract.

Pins the routing behavior:
* a primary success never touches the fallback
* exhaustion of the whole primary chain hands the request to the fallback under
  the fallback's own model slug (no catalog translation)
* both providers exhausted raises LLMUnavailable carrying BOTH attempt logs
* a disabled primary falls through to a configured fallback
* a router with no provider enabled returns None and never dials
* chat keeps the legacy non-raising contract across the route
* stats-based promotion: a proven-faster fallback moves ahead of primary
* no evidence on both sides keeps the declared order
"""

from __future__ import annotations

import json
import time

import pytest
from conftest import NIM_SLUG, OR_SLUG, _dead, _ok, _router, _ScriptedClient  # noqa: E402

from freellm_router import FreeLlmRouter, LLMUnavailable, ModelHealth

# -- basic routing -----------------------------------------------------------


async def test_primary_success_never_touches_fallback():
    router, primary, fallback = _router(
        {NIM_SLUG: [_ok({"verdict": "accept"})]},
        {OR_SLUG: [_ok({})]},
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"verdict": "accept"}
    assert fallback is not None and fallback.calls == []


async def test_primary_exhaustion_falls_back():
    router, primary, fallback = _router(
        {NIM_SLUG: _dead(NIM_SLUG)},
        {OR_SLUG: [_ok({"verdict": "accept"})]},
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"verdict": "accept"}
    assert fallback is not None and fallback.calls == [OR_SLUG]
    assert NIM_SLUG not in fallback.calls
    assert primary.calls.count(NIM_SLUG) == 5


async def test_both_exhausted_raises_combined_log():
    router, _, _ = _router(
        {NIM_SLUG: _dead(NIM_SLUG)}, {OR_SLUG: _dead(OR_SLUG)}
    )
    with pytest.raises(LLMUnavailable) as ei:
        await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    msg = str(ei.value)
    assert "FreeLlmRouter exhausted" in msg
    assert "NIM:" in msg and "nvidia/test-fast" in msg
    assert "OpenRouter:" in msg and "vendor/model:free" in msg
    models = {model for model, _, _ in ei.value.outcomes}
    assert models == {NIM_SLUG, OR_SLUG}


async def test_primary_disabled_fallback_serves():
    router = FreeLlmRouter(
        _ScriptedClient({}, provider_label="NIM"),
        _ScriptedClient({OR_SLUG: [_ok({"verdict": "accept"})]}, provider_label="OpenRouter"),
        fallback_model=OR_SLUG,
    )
    # disable primary
    router.primary.enabled = False
    assert router.enabled
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"verdict": "accept"}
    # fallback was dialed under its own slug
    assert router.fallback.calls == [OR_SLUG]


async def test_neither_enabled_returns_none_and_never_dials():
    router = FreeLlmRouter(
        _ScriptedClient({}, provider_label="NIM"),
        None,
        None,
    )
    router.primary.enabled = False
    assert not router.enabled
    assert await router.chat_json(NIM_SLUG, []) is None
    assert await router.chat(NIM_SLUG, []) is None
    assert router.primary.calls == []


async def test_chat_falls_back_on_primary_exhaustion():
    router, _, fallback = _router(
        {NIM_SLUG: _dead(NIM_SLUG)},
        {OR_SLUG: [_ok({"ok": 1})]},
    )
    body = await router.chat(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body is not None
    assert fallback is not None and fallback.calls == [OR_SLUG]


async def test_chat_json_disabled_fallback_reports_not_configured():
    router, _, _ = _router({NIM_SLUG: _dead(NIM_SLUG, 2)}, None, fallback_model=None)
    with pytest.raises(LLMUnavailable, match="not configured"):
        await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])


# -- stats-based selection ---------------------------------------------------


async def test_stats_promote_a_proven_faster_fallback():
    health = ModelHealth()
    health.record(NIM_SLUG, 120.0, "ok")
    health.record(OR_SLUG, 10.0, "ok")
    router, primary, fallback = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "or"}
    assert fallback.calls == [OR_SLUG]
    assert primary.calls == []


async def test_no_fallback_stats_keeps_declared_order():
    health = ModelHealth()
    health.record(NIM_SLUG, 120.0, "ok")
    router, primary, fallback = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "nim"}
    assert fallback.calls == []


async def test_auto_select_off_always_keeps_primary_first():
    health = ModelHealth()
    health.record(NIM_SLUG, 120.0, "ok")
    health.record(OR_SLUG, 10.0, "ok")
    router, primary, fallback = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=health,
        auto_select=False,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "nim"}
    assert fallback.calls == []


async def test_an_unstable_fallback_is_not_promoted():
    health = ModelHealth()
    health.record(NIM_SLUG, 12.0, "ok")
    health.record(OR_SLUG, 10.0, "ok")
    health.record(OR_SLUG, 10.0, "timeout")  # stability 0.5 -> score 20 > 12
    router, primary, fallback = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "nim"}
    assert fallback.calls == []


# -- maintenance (discovery + sweep) + persistence --------------------------


async def test_first_routed_call_maintains_stale_candidates(tmp_path):
    probed: list[dict] = []
    scraped: list[list[str]] = []

    async def fake_probe(**kwargs):
        probed.append(dict(kwargs))
        return {}

    async def fake_discover(**kwargs):
        scraped.append(list(kwargs.get("models", [])))
        return {"object": "list", "data": []}

    router, _, _ = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=ModelHealth(),
        health_path=str(tmp_path / "h.json"),
        registry_path=None,
        probe_fn=fake_probe,
        discover_fn=fake_discover,
    )
    await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert router._maintenance_task is not None
    await router._maintenance_task
    assert len(probed) == 1
    assert probed[0]["models"] == [OR_SLUG]
    assert scraped == []
    # one pass per process: second call does not re-spawn
    await router.chat_json(NIM_SLUG, [])
    assert len(probed) == 1


async def test_maintenance_refreshes_stale_registry_and_sweeps_catalog(tmp_path):
    reg_path = tmp_path / "openrouter_registry.json"
    scraped: list[list[str]] = []

    async def fake_probe(**kwargs):
        return {}

    async def fake_discover(**kwargs):
        scraped.append(list(kwargs.get("models", [])))
        return {
            "object": "list",
            "discovered_at": time.time(),
            "data": [{"id": "vendor/fast:free"}, {"id": "vendor/alt:free"}],
        }

    health = ModelHealth()
    health.set_probe(OR_SLUG, "ok", 1.0)
    router, _, _ = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=health,
        health_path=str(tmp_path / "h.json"),
        registry_path=str(reg_path),
        probe_fn=fake_probe,
        discover_fn=fake_discover,
    )
    await router.chat_json(NIM_SLUG, [])
    assert router._maintenance_task is not None
    await router._maintenance_task
    assert scraped == [[]]
    fresh = json.loads(reg_path.read_text(encoding="utf-8"))
    assert [m["id"] for m in fresh["data"]] == ["vendor/fast:free", "vendor/alt:free"]


async def test_maintenance_skipped_when_registry_and_candidates_fresh(tmp_path):
    async def fake_probe(**kwargs):
        raise AssertionError("everything is fresh: no probe expected")

    async def fake_discover(**kwargs):
        raise AssertionError("registry is fresh: no scrape expected")

    health = ModelHealth()
    health.set_probe(OR_SLUG, "ok", 1.0)
    reg_path = tmp_path / "or_registry.json"
    reg_path.write_text(
        json.dumps({"object": "list", "discovered_at": time.time(), "data": []}),
        encoding="utf-8",
    )
    router, _, _ = _router(
        {NIM_SLUG: [_ok({"v": "nim"})]},
        {OR_SLUG: [_ok({"v": "or"})]},
        health=health,
        health_path=str(tmp_path / "h.json"),
        registry_path=str(reg_path),
        probe_fn=fake_probe,
        discover_fn=fake_discover,
    )
    await router.chat_json(NIM_SLUG, [])
    assert router._maintenance_task is None


async def test_close_persists_shared_health(tmp_path):
    health = ModelHealth()
    router, primary, _ = _router(
        {NIM_SLUG: [_ok({"v": 1})]},
        None,
        None,
        health=health,
        health_path=str(tmp_path / "h.json"),
    )
    await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    await router.close()
    await router.close()  # idempotent
    reloaded = ModelHealth.load(tmp_path / "h.json")
    assert reloaded.ewma(NIM_SLUG) is not None


# -- fallback head resolution (pins, pool, declared) ------------------------


PIN_SLUG = "vendor/pinned:free"
POOL_SLUG = "vendor/pool:free"
CHAMPION_SLUG = "vendor/champion-70b:free"
CHALLENGER_SLUG = "vendor/challenger:free"


def _registry_file(tmp_path, ids):
    p = tmp_path / "or_registry.json"
    p.write_text(
        json.dumps({"object": "list", "data": [{"id": i, "object": "model"} for i in ids]}),
        encoding="utf-8",
    )
    return str(p)


def _proven(h, slug, latency):
    h.record(slug, latency, "ok")
    h.set_probe(slug, "ok", latency)


class _PoolClient:
    """Mock fallback client with pool_select-style head resolution."""

    def __init__(
        self,
        script,
        reg_path,
        health,
        pinned_models=None,
        pool_select=False,
        fallback_models=None,
    ) -> None:
        self._script_client = _ScriptedClient(script, provider_label="OpenRouter")
        self.registry_path = reg_path
        self.health = health
        self.pinned_models = pinned_models or []
        self.pool_select = pool_select
        self.quality_ladder = True
        self.fallback_models = fallback_models or []
        self.provider_label = "OpenRouter"
        self.enabled = True

    @property
    def calls(self):
        return self._script_client.calls

    def head_model(self, model: str) -> str:
        if self.pinned_models:
            return self.pinned_models[0]
        if self.pool_select and self.health is not None:
            ranked = self.health.best_of(
                registry_ids=None,
                meta=None,
                cap=3,
                require_compliance=True,
                is_degraded=self.is_degraded,
            )
            if ranked:
                return ranked[0]
        return model

    def is_degraded(self, model: str) -> bool:
        return False

    async def chat(self, *args, **kwargs):
        return await self._script_client.chat(*args, **kwargs)

    async def chat_json(self, model: str, messages, temperature=0.2, max_tokens=12000):
        """Try head slug first, then declared fallbacks, then the declared model."""
        head = self.head_model(model)
        slugs = [head] + [m for m in self.fallback_models if m not in (head, model)] + [model]
        slugs = list(dict.fromkeys(slugs))  # dedup, preserve order
        attempts = []
        outcomes = []
        for slug in slugs:
            try:
                return await self._script_client.chat_json(slug, messages, temperature, max_tokens)
            except LLMUnavailable as e:
                attempts.append(f"{self.provider_label}: {e}")
                outcomes.extend(e.outcomes)
        raise LLMUnavailable(
            f"{self.provider_label} exhausted after {len(attempts)} attempt(s)",
            outcomes=outcomes,
        )

    async def close(self) -> None:
        await self._script_client.close()


def _pool_fallback(
    script,
    reg_path,
    health,
    pinned_models=None,
    pool_select=False,
    fallback_models=None,
) -> _PoolClient:
    return _PoolClient(
        script,
        reg_path,
        health,
        pinned_models=pinned_models,
        pool_select=pool_select,
        fallback_models=fallback_models or [],
    )


async def test_pinned_head_wins_over_pool_evidence(tmp_path):
    reg_path = _registry_file(tmp_path, [PIN_SLUG, POOL_SLUG])
    health = ModelHealth()
    _proven(health, POOL_SLUG, 10.0)
    _proven(health, PIN_SLUG, 500.0)
    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: _dead(NIM_SLUG)}, provider_label="NIM"),
        _pool_fallback(
            {PIN_SLUG: [_ok({"v": "pinned"})]},
            reg_path,
            health,
            pinned_models=[PIN_SLUG],
            pool_select=True,
        ),
        OR_SLUG,
        health=health,
    )
    order = router._route_order(NIM_SLUG)
    assert [(c.provider_label, slug) for c, slug in order] == [
        ("NIM", NIM_SLUG),
        ("OpenRouter", PIN_SLUG),
    ]
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "pinned"}
    assert router.fallback.calls == [PIN_SLUG]


async def test_pool_select_puts_best_evidenced_slug_on_fallback_head(tmp_path):
    reg_path = _registry_file(tmp_path, [CHAMPION_SLUG, CHALLENGER_SLUG])
    or_script = {CHAMPION_SLUG: [_ok({"v": "champion"})]}
    health = ModelHealth()
    _proven(health, CHAMPION_SLUG, 400.0)
    _proven(health, CHALLENGER_SLUG, 5.0)
    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: _dead(NIM_SLUG)}, provider_label="NIM"),
        _pool_fallback(or_script, reg_path, health, pool_select=True),
        OR_SLUG,
        health=health,
    )
    order = router._route_order(NIM_SLUG)
    assert [(c.provider_label, slug) for c, slug in order] == [
        ("NIM", NIM_SLUG),
        ("OpenRouter", CHAMPION_SLUG),
    ]
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "champion"}
    assert router.fallback.calls == [CHAMPION_SLUG]


async def test_pool_head_exhaustion_still_dials_declared_slug(tmp_path):
    """Demote, never drop covers the resolved head, not just the declared one."""
    reg_path = _registry_file(tmp_path, [CHAMPION_SLUG])
    health = ModelHealth()
    _proven(health, CHAMPION_SLUG, 400.0)
    health.set_probe(OR_SLUG, "ok", 1.0)

    or_script = {
        CHAMPION_SLUG: _dead(CHAMPION_SLUG, 5),
        OR_SLUG: [_ok({"v": "declared"})],
    }
    nim_script = {NIM_SLUG: _dead(NIM_SLUG)}

    router = FreeLlmRouter(
        _ScriptedClient(nim_script, provider_label="NIM"),
        _pool_fallback(or_script, reg_path, health, pool_select=True, fallback_models=[OR_SLUG]),
        OR_SLUG,
        health=health,
    )
    order = router._route_order(NIM_SLUG)
    assert [(c.provider_label, slug) for c, slug in order] == [
        ("NIM", NIM_SLUG),
        ("OpenRouter", CHAMPION_SLUG),
    ]
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "declared"}
    assert router.fallback.calls[0] == CHAMPION_SLUG
    assert router.fallback.calls[-1] == OR_SLUG


async def test_cold_start_keeps_declared_slug(tmp_path):
    reg_path = _registry_file(tmp_path, [POOL_SLUG])
    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: _dead(NIM_SLUG)}, provider_label="NIM"),
        _pool_fallback({OR_SLUG: [_ok({"v": "declared"})]}, reg_path, ModelHealth()),
        OR_SLUG,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "declared"}
    assert router.fallback.calls == [OR_SLUG]


async def test_cross_provider_swap_stays_strictly_better_only(tmp_path):
    reg_path = _registry_file(tmp_path, [POOL_SLUG])
    health = ModelHealth()
    _proven(health, NIM_SLUG, 10.0)
    _proven(health, POOL_SLUG, 10.0)  # equal evidence is not strictly better
    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: [_ok({"v": "nim"})]}, provider_label="NIM"),
        _pool_fallback({POOL_SLUG: [_ok({"v": "or"})]}, reg_path, health),
        OR_SLUG,
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "nim"}
    assert router.fallback.calls == []


async def test_strictly_better_pool_head_promoted(tmp_path):
    reg_path = _registry_file(tmp_path, [POOL_SLUG])
    health = ModelHealth()
    _proven(health, NIM_SLUG, 120.0)
    _proven(health, POOL_SLUG, 10.0)
    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: [_ok({"v": "nim"})]}, provider_label="NIM"),
        _pool_fallback({POOL_SLUG: [_ok({"v": "or"})]}, reg_path, health, pool_select=True),
        OR_SLUG,
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "or"}
    assert router.fallback.calls == [POOL_SLUG]
    assert router.primary.calls == []


async def test_primary_success_never_dials_pool_head(tmp_path):
    reg_path = _registry_file(tmp_path, [POOL_SLUG])
    health = ModelHealth()
    _proven(health, NIM_SLUG, 10.0)
    _proven(health, POOL_SLUG, 90.0)
    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: [_ok({"v": "nim"})]}, provider_label="NIM"),
        _pool_fallback({POOL_SLUG: [_ok({"v": "or"})]}, reg_path, health),
        OR_SLUG,
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "nim"}
    assert router.fallback.calls == []


async def test_degraded_pool_head_skipped_declared_slug_serves(tmp_path):
    reg_path = _registry_file(tmp_path, [POOL_SLUG])
    or_script = {OR_SLUG: [_ok({"v": "declared"})]}
    health = ModelHealth()
    _proven(health, POOL_SLUG, 10.0)

    # Simulate degradation: the pool head is in cooldown
    fallback = _pool_fallback(or_script, reg_path, health)
    # Mark pool head as degraded via a custom is_degraded on the health side
    # We simulate by making health.ewma return None for the pool head
    # Actually simpler: use the health.quarantine approach
    health.quarantine(POOL_SLUG, "degraded")

    router = FreeLlmRouter(
        _ScriptedClient({NIM_SLUG: _dead(NIM_SLUG)}, provider_label="NIM"),
        fallback,
        OR_SLUG,
        health=health,
    )
    body = await router.chat_json(NIM_SLUG, [{"role": "user", "content": "x"}])
    assert body == {"v": "declared"}
    assert router.fallback.calls == [OR_SLUG]
