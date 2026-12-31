"""Model health telemetry: per-model latency, stability, and quality records.

Keeps the measured truth about each model slug in a JSON sidecar so
auto-selection can rank candidates the endpoint has actually proven --
entitled, JSON-compliant, and fast -- rather than guessing from a catalog
listing.

Deliberately domain-free: nothing here knows about DSL, hypotheses, or any
trading/research pipeline. It is pure infrastructure telemetry.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

# Weight of the newest sample; 0.3 smooths a single slow call while reacting
# to a genuinely degraded endpoint within a handful of attempts.
EWMA_ALPHA = 0.3

# Floor for the stability divisor in score(): a nearly-dead model's penalty
# saturates at 5x its latency instead of diverging.
STABILITY_FLOOR = 0.2

# An account-level permanent failure (404 not-entitled, auth) recovers when
# the provider fixes entitlements or the key changes. A day is longer than
# either usually takes and short enough that a stale quarantine self-heals.
QUARANTINE_SECONDS = 24 * 3600

_OUTCOMES = ("ok", "permanent", "transient", "timeout", "unparsable")

# The capability-battery items, in the order the battery runs them: partial
# credit is the share of these a model passed.
_QUALITY_ITEMS = ("literal_ok", "dsl_admissible", "domain_ok")

# A slug like ``xing4.0-29b-a4b:free`` publishes 29B total with 4B active per
# token. MoE variants publish their active count separately (``-a4b``).
_VARIANT_SUFFIX = re.compile(r":[a-z0-9._-]+$")
_TOTAL_PARAMS = re.compile(r"(?<![0-9a-z.])(\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)?)b(?![a-z])", re.I)
_ACTIVE_PARAMS = re.compile(r"-a(\d+(?:\.\d+)?)b", re.I)

# Sanity ceiling: anything above it is a mis-parse (build number, context
# length, date), not a model size.
MAX_PARAM_BILLIONS = 2000.0


def _dense_billions(token: str) -> float:
    """``8x7`` is a dense product (56), not a malformed number."""
    if "x" in token:
        left, _, right = token.partition("x")
        return float(left) * float(right)
    return float(token)


def parse_param_billions(slug: str) -> tuple[float, float | None] | None:
    """(total, active) parameter count in billions from a model slug, or None.

    A slug that publishes no parseable size returns None: the caller treats
    that as no evidence, never as a small model.
    """
    base = _VARIANT_SUFFIX.sub("", slug)
    total_match = _TOTAL_PARAMS.search(base)
    if total_match is None:
        return None
    total = _dense_billions(total_match.group(1))
    if total <= 0 or total > MAX_PARAM_BILLIONS:
        return None
    active_match = _ACTIVE_PARAMS.search(base)
    active = _dense_billions(active_match.group(1)) if active_match else None
    if active is not None and (active <= 0 or active > total):
        return None
    return total, active


def _empty_record() -> dict[str, Any]:
    rec: dict[str, Any] = {k: 0 for k in _OUTCOMES}
    rec.update(
        ewma_latency=None,
        samples=0,
        not_before=None,
        permanent_detail=None,
        last_ok=None,
        probe=None,
        quality=None,
    )
    return rec


class ModelHealth:
    """Per-model latency/compliance telemetry with persistence.

    Records every real API attempt (latency + outcome class) and persists to
    a JSON sidecar so ranking survives restarts. A missing or corrupt sidecar
    degrades to an empty store: telemetry never takes the batch down.
    """

    def __init__(self, models: dict[str, dict[str, Any]] | None = None):
        self.models: dict[str, dict[str, Any]] = models or {}

    # -- recording -----------------------------------------------------------

    def record(
        self,
        model: str,
        latency: float,
        outcome: str,
        now: float | None = None,
    ) -> None:
        """Fold one real API attempt into the model's samples."""
        if outcome not in _OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        now = time.time() if now is None else now
        rec = self.models.setdefault(model, _empty_record())
        latency = float(latency)
        if latency >= 0:
            ew = rec["ewma_latency"]
            rec["ewma_latency"] = (
                latency if ew is None else EWMA_ALPHA * latency + (1 - EWMA_ALPHA) * ew
            )
        rec["samples"] += 1
        rec[outcome] += 1
        if outcome == "ok":
            rec["last_ok"] = now
            rec["not_before"] = None
        elif outcome == "permanent":
            rec["not_before"] = now + QUARANTINE_SECONDS

    def quarantine(self, model: str, detail: str, now: float | None = None) -> None:
        """Mark a model as temporarily unavailable until ``now + QUARANTINE_SECONDS``."""
        now = time.time() if now is None else now
        rec = self.models.setdefault(model, _empty_record())
        rec["not_before"] = now + QUARANTINE_SECONDS
        rec["permanent_detail"] = detail

    def set_quality(
        self,
        model: str,
        quality: dict[str, Any],
        at: float | None = None,
    ) -> None:
        """Record one capability-battery verdict (overwrites the last one)."""
        rec = self.models.setdefault(model, _empty_record())
        rec["quality"] = {**quality, "at": time.time() if at is None else at}

    def set_probe(
        self,
        model: str,
        cls: str,
        latency: float | None,
        at: float | None = None,
    ) -> None:
        """Record one compliance-probe verdict (class + latency)."""
        rec = self.models.setdefault(model, _empty_record())
        rec["probe"] = {"class": cls, "latency": latency, "at": time.time() if at is None else at}

    # -- queries -------------------------------------------------------------

    def is_quarantined(self, model: str, now: float | None = None) -> bool:
        rec = self.models.get(model)
        if not rec:
            return False
        nb = rec.get("not_before")
        return nb is not None and nb > (time.time() if now is None else now)

    def ewma(self, model: str) -> float | None:
        """Exponentially-weighted moving average latency, or None without samples."""
        rec = self.models.get(model)
        return None if not rec else rec.get("ewma_latency")

    def stability(self, model: str) -> float | None:
        """Share of attempts that produced a usable answer (None without samples)."""
        rec = self.models.get(model)
        if not rec:
            return None
        samples = int(rec.get("samples", 0) or 0)
        if samples <= 0:
            return None
        return int(rec.get("ok", 0) or 0) / samples

    def score(self, model: str) -> float | None:
        """Latency penalized by instability; lower is the better candidate.

        effective = ewma / stability: a model that answers in half the time
        but fails half its calls is not faster once retries pay for every
        failure. No samples means no score.
        """
        ew = self.ewma(model)
        if ew is None:
            return None
        st = self.stability(model)
        if st is None:
            return float(ew)
        return float(ew) / max(st, STABILITY_FLOOR)

    def probe_fresh(self, model: str, ttl_hours: float, now: float | None = None) -> bool:
        probe = (self.models.get(model) or {}).get("probe")
        if not probe:
            return False
        now = time.time() if now is None else now
        at = probe.get("at")
        return at is not None and (now - at) < ttl_hours * 3600

    def probe_at(self, model: str) -> float | None:
        probe = (self.models.get(model) or {}).get("probe")
        return None if not probe else probe.get("at")

    def quality_class(self, model: str) -> str | None:
        """Battery verdict for a model: "ok", "fail", or None (never measured)."""
        quality = (self.models.get(model) or {}).get("quality")
        if not quality:
            return None
        return "ok" if quality.get("passed") else "fail"

    def quality_score(self, model: str) -> float | None:
        """Partial credit from the battery record (None without one).

        The share of the three battery items a model passed.
        """
        quality = (self.models.get(model) or {}).get("quality")
        if not quality:
            return None
        return sum(1 for item in _QUALITY_ITEMS if quality.get(item)) / len(_QUALITY_ITEMS)

    def quality_fresh(self, model: str, ttl_hours: float, now: float | None = None) -> bool:
        quality = (self.models.get(model) or {}).get("quality")
        if not quality:
            return False
        now = time.time() if now is None else now
        at = quality.get("at")
        return at is not None and (now - at) < ttl_hours * 3600

    def demote_needed(self, preferred: str, budget_seconds: float) -> bool:
        """True when the preferred model's measured latency is over budget.

        No data means no demotion: selection acts only on evidence.
        """
        ew = self.ewma(preferred)
        return ew is not None and ew > budget_seconds

    def rank_forward(
        self,
        *,
        registry_ids: set[str] | None,
        preferred: str,
        budget_seconds: float,
        cap: int,
        require_compliance: bool = True,
        require_quality: bool = False,
        is_degraded: Any = None,
    ) -> list[str]:
        """Proven candidates faster than the preferred model, fastest first.

        Only models with positive evidence rank: probed JSON-compliant (when
        required), battery-verified (when quality is required), never
        quarantined, at least one latency sample -- and strictly faster than
        the preferred tier. Ties break by id so two runs over the same sidecar
        agree.
        """
        now = time.time()
        preferred_ew = self.ewma(preferred)
        scored: list[tuple[float, str]] = []
        for mid, rec in self.models.items():
            if mid == preferred:
                continue
            if registry_ids and mid not in registry_ids:
                continue
            nb = rec.get("not_before")
            if nb is not None and nb > now:
                continue
            if require_compliance:
                probe = rec.get("probe") or {}
                if probe.get("class") != "ok":
                    continue
            if require_quality and self.quality_class(mid) != "ok":
                continue
            ew = rec.get("ewma_latency")
            if not isinstance(ew, (int, float)) or ew <= 0:
                continue
            if preferred_ew is not None and ew >= preferred_ew:
                continue
            if is_degraded is not None and is_degraded(mid):
                continue
            scored.append((float(self.score(mid) or ew), mid))
        scored.sort(key=lambda t: (t[0], t[1]))
        return [mid for _, mid in scored[: max(0, cap)]]

    def best_of(
        self,
        *,
        registry_ids: set[str] | None = None,
        meta: dict[str, dict[str, Any]] | None = None,
        cap: int = 3,
        require_compliance: bool = True,
        is_degraded: Any = None,
    ) -> list[str]:
        """Best-evidenced candidates, strongest evidence first.

        Evidence tiers: published parameter count > published benchmark index
        > capability-battery partial score > abstention. Inside a tier, the
        stability-penalized score decides and the id breaks ties.
        """
        now = time.time()
        catalog = meta or {}
        scored: list[tuple[int, float, float, str]] = []
        for mid, rec in self.models.items():
            if registry_ids and mid not in registry_ids:
                continue
            nb = rec.get("not_before")
            if nb is not None and nb > now:
                continue
            if require_compliance and (rec.get("probe") or {}).get("class") != "ok":
                continue
            ew = rec.get("ewma_latency")
            if not isinstance(ew, (int, float)) or ew <= 0:
                continue
            if is_degraded is not None and is_degraded(mid):
                continue
            score = float(self.score(mid) or 0.0)
            params = parse_param_billions(mid)
            if params is not None:
                scored.append((0, -params[0], score, mid))
                continue
            entry = catalog.get(mid)
            benchmarks = entry.get("benchmarks") if isinstance(entry, dict) else None
            analysis = (
                benchmarks.get("artificial_analysis")
                if isinstance(benchmarks, dict)
                else None
            )
            index = analysis.get("intelligence_index") if isinstance(analysis, dict) else None
            if isinstance(index, (int, float)) and not isinstance(index, bool):
                scored.append((1, -float(index), score, mid))
                continue
            quality = self.quality_score(mid)
            if quality is not None:
                scored.append((2, -quality, score, mid))
                continue
            scored.append((3, 0.0, score, mid))
        scored.sort()
        return [mid for *_, mid in scored[: max(0, cap)]]

    def best_model(self, registry_ids: set[str] | None = None) -> str | None:
        """The single best-evidenced, compliant model, or None.

        Picks the model with the lowest stability-penalized score among those
        with a passing probe (compliance required) and a positive latency
        sample. Returns None when nothing has proven itself. Used to resolve
        ``model="free"`` to a concrete slug.
        """
        best = self.best_of(
            registry_ids=registry_ids,
            cap=1,
            require_compliance=True,
        )
        return best[0] if best else None

    # -- persistence ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, "models": self.models}

    def save(self, path: str | Path) -> None:
        """Atomically persist the sidecar to disk."""
        tmp_path = str(path) + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: str | Path) -> ModelHealth:
        """Load the sidecar; a missing or corrupt file is an empty store."""
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            with p.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return cls()
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            return cls()
        return cls({k: v for k, v in models.items() if isinstance(v, dict)})


__all__ = [
    "ModelHealth",
    "EWMA_ALPHA",
    "STABILITY_FLOOR",
    "QUARANTINE_SECONDS",
    "parse_param_billions",
]
