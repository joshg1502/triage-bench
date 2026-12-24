"""Deterministic mock provider for tests and CI. Never touches the network.

For ``classify`` requests it returns the gold intent (``meta["gold_intent"]``) for 80% of
prompts, chosen by a hash of the prompt, and a fixed wrong intent otherwise. Confidence is
higher when it is right, so calibration and escalation code has something to work with.
Other tasks return ``meta["mock_response"]`` verbatim.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from triage_bench.labels import INTENTS
from triage_bench.llm.base import LLMRequest, LLMResponse


def _bucket(text: str, mod: int) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % mod


class MockProvider:
    name = "mock"

    def __init__(self, model: str = "mock", accuracy: float = 0.8) -> None:
        self.model = model
        self.accuracy = accuracy
        self.calls = 0

    def _classify(self, req: LLMRequest) -> dict[str, Any]:
        gold = req.meta.get("gold_intent")
        h = _bucket(req.user, 1000)
        sample_flip = req.sample_index > 0 and _bucket(f"{req.user}#{req.sample_index}", 10) == 0
        right = gold is not None and h < 1000 * self.accuracy and not sample_flip
        if right:
            intent = str(gold)
        else:
            gi = INTENTS.index(gold) if gold in INTENTS else h % len(INTENTS)
            intent = INTENTS[(gi + 1 + h % 5) % len(INTENTS)]
        conf = 0.6 + 0.39 * (h % 100) / 100 if right else 0.3 + 0.5 * (h % 100) / 100
        others = [i for i in INTENTS if i != intent]
        alt = [others[(h + k * 7) % len(others)] for k in (1, 2)]
        return {
            "intent": intent,
            "confidence": round(conf, 3),
            "top3": [
                {"intent": intent, "confidence": round(conf, 3)},
                {"intent": alt[0], "confidence": round((1 - conf) * 0.6, 3)},
                {"intent": alt[1], "confidence": round((1 - conf) * 0.3, 3)},
            ],
        }

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if request.task in ("classify", "classify_fewshot"):
            payload = self._classify(request)
        else:
            payload = dict(request.meta.get("mock_response", {}))
        text = json.dumps(payload)
        return LLMResponse(
            text=text,
            parsed=payload,
            input_tokens=(len(request.system) + len(request.user)) // 4,
            output_tokens=len(text) // 4,
            cost_usd=0.0,
            latency_ms=1.0,
            model_id=self.model,
        )
