# freellm-router

Provider-agnostic LLM fallback router with stats-based auto-selection and shared health telemetry.

Routes LLM calls across multiple providers (primary + fallback), promotes a
proven-faster fallback ahead of the primary on measured evidence only
("demote, never drop"), and persists per-model latency/stability stats into a
shared sidecar so routing decisions are grounded in real calls, not guesses.

## Install

```bash
pip install freellm-router
```

With OpenRouter discovery/probe batteries included:

```bash
pip install "freellm-router[http]"
```

## Quick start

```python
import asyncio
from freellm_router import FreeLlmRouter, LLMUnavailable, ModelHealth
from freellm_router.client import LLMClient

# Your client implements the LLMClient protocol (chat, chat_json, close,
# enabled, head_model, provider_label). No dependency on any specific SDK.
class MyClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.provider_label = "my-provider"

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def head_model(self, model: str) -> str:
        return model

    async def chat(self, model, messages, temperature=0.2, max_tokens=1500,
                   response_format=None):
        # ... your provider call ...
        return None

    async def chat_json(self, model, messages, temperature=0.2, max_tokens=12000):
        # ... your provider call ...
        return None

    async def close(self) -> None:
        pass


health = ModelHealth()
primary = MyClient(api_key="...")
fallback = MyClient(api_key="...")

router = FreeLlmRouter(
    primary=primary,
    fallback=fallback,
    fallback_model="vendor/model:free",
    health=health,
    health_path="model_health.json",
    auto_select=True,
)

async def main():
    try:
        result = await router.chat_json(
            model="primary/model",
            messages=[{"role": "user", "content": "Say hello"}],
        )
        print(result)
    except LLMUnavailable as e:
        print(f"All providers exhausted: {e}")
    finally:
        await router.close()  # persists health sidecar


asyncio.run(main())
```

## Design

- **Zero provider coupling**: the router depends on a structural `LLMClient`
  protocol, not on NIM, OpenRouter, or any SDK. Bring your own clients.
- **Stats-based promotion**: a fallback moves ahead of the primary only when
  both sides have measured latency/stability scores and the fallback's is
  strictly better. No evidence means the declared order stands.
- **Shared health sidecar**: `ModelHealth` records every real attempt
  (latency, outcome class) so both providers are scored from the same
  telemetry store.
- **Bounded maintenance**: on the first routed call, an optional discovery +
  probe sweep refreshes stale catalogs and warms up fallback stats, then runs
  once per process.

## License

MIT
