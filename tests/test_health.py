"""Unit tests for ModelHealth telemetry."""

from __future__ import annotations

import time

import pytest

from freellm_router.health import QUARANTINE_SECONDS, ModelHealth, parse_param_billions

# -- parse_param_billions -----------------------------------------------------


@pytest.mark.parametrize(
    "slug,expected",
    [
        ("nemotron-3-ultra-550b-a55b", (550.0, 55.0)),
        ("xing4.0-29b-a4b:free", (29.0, 4.0)),
        ("mistral-7b", (7.0, None)),
        ("llama-3.1-8b", (8.0, None)),
        ("dbrx-8x7b", (56.0, None)),
        ("dots-3-note-preview", None),
        ("openrouter/free", None),
        ("8bit-model", None),  # "8bit" is quantization, not 8B
        ("no-size-here", None),
    ],
)
def test_parse_param_billions(slug, expected):
    assert parse_param_billions(slug) == expected


# -- recording + queries ------------------------------------------------------


def test_record_ok_and_ewma():
    h = ModelHealth()
    h.record("model-a", 10.0, "ok")
    h.record("model-a", 20.0, "ok")
    assert h.models["model-a"]["samples"] == 2
    assert h.ewma("model-a") is not None
    assert h.stability("model-a") == 1.0
    assert h.score("model-a") is not None


def test_record_mixed_outcomes():
    h = ModelHealth()
    h.record("model-a", 10.0, "ok")
    h.record("model-a", 10.0, "timeout")
    h.record("model-a", 10.0, "permanent")
    assert h.stability("model-a") == 1 / 3  # 1 ok out of 3
    assert h.is_quarantined("model-a") is True  # permanent quarantines


def test_quarantine_expires():
    h = ModelHealth()
    h.quarantine("model-a", "404 not entitled", now=1000.0)
    assert h.is_quarantined("model-a", now=1000.0) is True
    assert h.is_quarantined("model-a", now=1000.0 + QUARANTINE_SECONDS + 1) is False


def test_score_no_samples():
    h = ModelHealth()
    assert h.ewma("never-seen") is None
    assert h.score("never-seen") is None
    assert h.stability("never-seen") is None


def test_persist_roundtrip(tmp_path):
    h = ModelHealth()
    h.record("model-a", 42.0, "ok")
    h.set_probe("model-a", "ok", 42.0)
    path = tmp_path / "health.json"
    h.save(path)
    loaded = ModelHealth.load(path)
    assert loaded.ewma("model-a") == 42.0
    assert loaded.probe_at("model-a") is not None


def test_corrupt_sidecar_loads_empty(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not valid json", encoding="utf-8")
    h = ModelHealth.load(path)
    assert h.models == {}


def test_missing_sidecar_loads_empty(tmp_path):
    path = tmp_path / "nonexistent.json"
    h = ModelHealth.load(path)
    assert h.models == {}


# -- probe freshness ----------------------------------------------------------


def test_probe_fresh_ttl():
    h = ModelHealth()
    now = time.time()
    h.set_probe("model-a", "ok", 1.0, at=now)
    assert h.probe_fresh("model-a", 24.0, now=now) is True
    assert h.probe_fresh("model-a", 24.0, now=now + 25 * 3600) is False
    assert h.probe_fresh("unknown", 24.0, now=now) is False


# -- rank_forward -------------------------------------------------------------


def test_rank_forward_strictly_faster_only():
    h = ModelHealth()
    h.record("preferred", 100.0, "ok")
    h.set_probe("preferred", "ok", 100.0)
    h.record("faster", 10.0, "ok")
    h.set_probe("faster", "ok", 10.0)
    h.record("slower", 200.0, "ok")
    h.set_probe("slower", "ok", 200.0)
    h.record("no_samples", 0.0, "ok")

    result = h.rank_forward(
        registry_ids=None,
        preferred="preferred",
        budget_seconds=50.0,
        cap=3,
        require_compliance=True,
    )
    assert result == ["faster"]  # only faster ranks; slower is excluded


def test_rank_forward_no_data_no_demotion():
    h = ModelHealth()
    # no samples on preferred -> no demotion
    result = h.rank_forward(
        registry_ids=None,
        preferred="preferred",
        budget_seconds=50.0,
        cap=3,
    )
    assert result == []


# -- best_of ------------------------------------------------------------------


def test_best_of_evidence_tiers():
    h = ModelHealth()
    # model with published param count
    h.record("model-70b", 50.0, "ok")
    h.set_probe("model-70b", "ok", 50.0)
    # model with no param count, no quality -> ranks last
    h.record("mystery", 10.0, "ok")
    h.set_probe("mystery", "ok", 10.0)

    result = h.best_of(registry_ids=None, meta=None, cap=3, require_compliance=True)
    assert result[0] == "model-70b"  # param count beats no evidence


# -- demote_needed ------------------------------------------------------------


def test_demote_needed_over_budget():
    h = ModelHealth()
    h.record("slow", 100.0, "ok")
    assert h.demote_needed("slow", 50.0) is True
    assert h.demote_needed("slow", 200.0) is False
    assert h.demote_needed("unknown", 50.0) is False  # no data -> no demotion
