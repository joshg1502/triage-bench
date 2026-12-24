"""Provider interface and request/response records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """A provider call failed in a way that retrying the same request will not fix."""


class RateLimitedError(LLMError):
    """The provider asked us to slow down. Retried with backoff."""


class ProviderUnavailableError(LLMError):
    """The provider cannot run here (missing binary, missing key, unsafe environment)."""


@dataclass(frozen=True)
class LLMRequest:
    """One prompt. ``label`` names it in errors (e.g. ``llm_zeroshot/val/train-17``).

    ``meta`` carries data that must not reach a real model (the mock provider reads the gold
    label from it). It is excluded from the cache key.
    """

    task: str
    template_version: str
    system: str
    user: str
    json_schema: dict[str, Any] | None = None
    temperature: float | None = None
    sample_index: int = 0
    max_tokens: int = 1024
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def prompt_hash(self) -> str:
        blob = json.dumps(
            {"system": self.system, "user": self.user, "schema": self.json_schema},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode()).hexdigest()


@dataclass
class LLMResponse:
    text: str
    parsed: dict[str, Any] | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    model_id: str
    cached: bool = False


class Provider(Protocol):
    name: str
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


def parse_json_text(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model text, tolerating a fenced code block."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(t[start : end + 1])
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None
