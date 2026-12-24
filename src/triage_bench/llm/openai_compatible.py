"""``openai_compatible`` provider: any Chat Completions endpoint (other vendors, local models).

Base URL and key come from ``OPENAI_COMPATIBLE_BASE_URL`` and ``OPENAI_COMPATIBLE_API_KEY``
in the project ``.env``.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from triage_bench.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    ProviderUnavailableError,
    RateLimitedError,
    parse_json_text,
)
from triage_bench.llm.cost import api_cost_usd


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(
        self,
        model: str,
        base_url: str | None,
        api_key: str | None,
        prices: dict[str, Any],
        http: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise ProviderUnavailableError(
                "The openai_compatible provider needs OPENAI_COMPATIBLE_BASE_URL in your .env."
            )
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.prices = prices
        self.http = http or httpx.Client(timeout=120.0)

    def complete(self, request: LLMRequest) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": request.task, "schema": request.json_schema},
            }
        start = time.perf_counter()
        try:
            r = self.http.post(self.url, json=body, headers=self.headers)
        except httpx.HTTPError as e:
            raise RateLimitedError(f"connection error: {e}") from e
        latency_ms = 1000 * (time.perf_counter() - start)
        if r.status_code == 429 or r.status_code >= 500:
            raise RateLimitedError(f"HTTP {r.status_code}")
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        return LLMResponse(
            text=text,
            parsed=parse_json_text(text),
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=api_cost_usd(self.prices, self.model, tin, tout),
            latency_ms=latency_ms,
            model_id=str(data.get("model", self.model)),
        )
