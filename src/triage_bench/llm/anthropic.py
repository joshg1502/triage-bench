"""``anthropic`` provider: the Claude API directly, for anyone with their own Console key.

The key is read from the project ``.env`` (or the environment) via pydantic-settings.
Structured output uses ``output_config.format`` with a JSON schema. Sampling parameters
such as ``temperature`` are not sent: current API versions reject them on every model.
"""

from __future__ import annotations

import time
from typing import Any

from triage_bench.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    ProviderUnavailableError,
    RateLimitedError,
    parse_json_text,
)
from triage_bench.llm.cost import api_cost_usd


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        prices: dict[str, Any],
        effort: str | None = "low",
        client: Any = None,
    ) -> None:
        if client is None:
            if not api_key:
                raise ProviderUnavailableError(
                    "The anthropic provider needs ANTHROPIC_API_KEY in your project .env."
                )
            import anthropic

            client = anthropic.Anthropic(api_key=api_key, max_retries=2)
        self.client = client
        self.model = model
        self.prices = prices
        self.effort = effort

    def complete(self, request: LLMRequest) -> LLMResponse:
        import anthropic

        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        start = time.perf_counter()
        try:
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=request.max_tokens,
                system=[
                    {"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}
                ],
                messages=[{"role": "user", "content": request.user}],
                output_config=output_config,
            )
        except anthropic.RateLimitError as e:
            raise RateLimitedError(str(e)) from e
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise RateLimitedError(f"server error {e.status_code}") from e
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RateLimitedError(f"connection error: {e}") from e
        latency_ms = 1000 * (time.perf_counter() - start)
        if msg.stop_reason == "refusal":
            raise LLMError("model refused the request")
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        tin = int(
            u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
        )
        tout = int(u.output_tokens)
        return LLMResponse(
            text=text,
            parsed=parse_json_text(text),
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=api_cost_usd(self.prices, self.model, tin, tout),
            latency_ms=latency_ms,
            model_id=str(msg.model),
        )
