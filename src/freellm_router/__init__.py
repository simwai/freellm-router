"""freellm-router: provider-agnostic LLM fallback router.

Public API:
- :class:`freellm_router.router.FreeLlmRouter` -- route across providers
- :class:`freellm_router.client.LLMClient` -- provider client protocol
- :class:`freellm_router.client.LLMUnavailable` -- all providers exhausted
- :class:`freellm_router.health.ModelHealth` -- per-model telemetry sidecar
"""

from .client import LLMClient, LLMUnavailable
from .health import ModelHealth
from .router import FreeLlmRouter

__all__ = ["FreeLlmRouter", "LLMClient", "LLMUnavailable", "ModelHealth"]

__version__ = "0.1.0"
