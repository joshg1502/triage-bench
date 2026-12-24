"""LLM client: cache modes, concurrency, retries, usage tracking and the usage gate.

Modes:
- ``live``: always call the provider (results are still written to the cache).
- ``replay``: cache only. The provider is never constructed. A miss is a hard error.
- ``auto``: cache on a hit, provider on a miss.

The usage gate: before any batch with uncached calls to a real provider it prints a rough
estimate and needs ``--yes`` (or an interactive yes). It then runs a pilot of 20 calls,
projects the total from their real cost, prints that, and aborts if the projection exceeds
the budget cap.
"""

from __future__ import annotations

import random
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from triage_bench.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    Provider,
    RateLimitedError,
)
from triage_bench.llm.cache import ResponseCache, cache_key
from triage_bench.llm.cost import api_cost_usd

MODES = ("live", "replay", "auto")
ROUGH_OUTPUT_TOKENS = 200
# Used only for the pre-pilot estimate when a CLI alias has no entry in prices.yaml.
ALIAS_PRICES = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}


class CacheMissError(LLMError):
    """Replay mode needed a response that is not in the committed cache."""


class UsageNotConfirmedError(RuntimeError):
    pass


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    failures: int = 0
    model_ids: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, resp: LLMResponse) -> None:
        with self._lock:
            if resp.cached:
                self.cache_hits += 1
            else:
                self.calls += 1
            self.input_tokens += resp.input_tokens
            self.output_tokens += resp.output_tokens
            if resp.cost_usd == resp.cost_usd:  # skip NaN (unknown price)
                self.cost_usd += resp.cost_usd
            self.model_ids.add(resp.model_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "live_calls": self.calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "api_equivalent_cost_usd": round(self.cost_usd, 6),
            "failures": self.failures,
            "model_ids": sorted(self.model_ids),
        }


Result = LLMResponse | LLMError


class LLMClient:
    def __init__(
        self,
        provider_name: str,
        model: str,
        cache: ResponseCache,
        mode: str = "auto",
        provider_factory: Callable[[], Provider] | None = None,
        concurrency: int = 4,
        max_retries: int = 4,
        backoff_s: float = 2.0,
        prices: dict[str, Any] | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.provider_name = provider_name
        self.model = model
        self.cache = cache
        self.mode = mode
        self._factory = provider_factory
        self._provider: Provider | None = None
        self._provider_lock = threading.Lock()
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.prices = prices or {}
        self.usage = Usage()

    # ------------------------------------------------------------------ basics

    def key(self, req: LLMRequest) -> str:
        return cache_key(self.provider_name, self.model, req)

    def is_cached(self, req: LLMRequest) -> bool:
        return self.mode != "live" and self.key(req) in self.cache

    def provider(self) -> Provider:
        if self.mode == "replay":
            raise CacheMissError("replay mode never calls a provider")
        with self._provider_lock:
            if self._provider is None:
                if self._factory is None:
                    raise LLMError("no provider configured")
                self._provider = self._factory()
            return self._provider

    @property
    def is_real(self) -> bool:
        return self.provider_name != "mock"

    def complete(self, req: LLMRequest) -> LLMResponse:
        key = self.key(req)
        if self.mode != "live":
            hit = self.cache.get(key)
            if hit is not None:
                self.usage.add(hit)
                return hit
            if self.mode == "replay":
                raise CacheMissError(
                    f"replay mode: no cached response for {req.label or req.task} "
                    f"(template {req.template_version}, sample {req.sample_index}, "
                    f"key {key[:12]}). Run with --llm-mode auto and a key to fill it."
                )
        provider = self.provider()
        for attempt in range(self.max_retries + 1):
            try:
                resp = provider.complete(req)
                break
            except RateLimitedError:
                if attempt == self.max_retries:
                    raise
                time.sleep(self.backoff_s * (2**attempt) * (0.5 + random.random()))
        self.cache.put(key, self.provider_name, self.model, req, resp)
        self.usage.add(resp)
        return resp

    # Live calls that failed were never cached, so a replay cannot tell them from calls that
    # never ran. `verify` sets this to treat a miss as the failure it was in the live run and
    # reports the count; any miss that was not a live failure changes the results and fails
    # the diff.
    misses_as_failures: bool = False
    replay_misses: int = 0
    miss_labels: tuple[str, ...] = ()

    def _safe(self, req: LLMRequest) -> Result:
        try:
            return self.complete(req)
        except CacheMissError as e:
            if not self.misses_as_failures:
                raise
            with self.usage._lock:
                self.replay_misses += 1
                self.miss_labels = (
                    *self.miss_labels,
                    f"{req.label} ({req.template_version}, sample {req.sample_index})",
                )
                self.usage.failures += 1
            return e
        except LLMError as e:
            with self.usage._lock:
                self.usage.failures += 1
            return e

    def complete_many(self, reqs: Sequence[LLMRequest]) -> list[Result]:
        if not reqs:
            return []
        if self.concurrency <= 1 or len(reqs) == 1:
            return [self._safe(r) for r in reqs]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(self._safe, reqs))

    # ------------------------------------------------------------------ usage gate

    def rough_estimate(self, reqs: Sequence[LLMRequest]) -> tuple[int, float]:
        tokens_in = sum((len(r.system) + len(r.user)) // 4 for r in reqs)
        tokens_out = ROUGH_OUTPUT_TOKENS * len(reqs)
        price_model = ALIAS_PRICES.get(self.model, self.model)
        return tokens_in + tokens_out, api_cost_usd(self.prices, price_model, tokens_in, tokens_out)

    def gated_run(
        self,
        reqs: Sequence[LLMRequest],
        *,
        yes: bool,
        budget_usd: float,
        pilot_calls: int = 20,
        log: Callable[[str], None] = print,
        confirm: Callable[[str], bool] | None = None,
        what: str = "LLM calls",
    ) -> list[Result]:
        """Run ``reqs`` behind the usage gate. Cached requests never count toward usage."""
        missing = [r for r in reqs if not self.is_cached(r)]
        if not missing or not self.is_real or self.mode == "replay":
            return self.complete_many(reqs)

        self.provider()  # fail fast on an unusable provider before printing any estimate
        tokens, est = self.rough_estimate(missing)
        log(
            f"{what}: {len(missing)} of {len(reqs)} requests are not cached and need "
            f"{self.provider_name}/{self.model}. Rough estimate before the pilot: "
            f"~{tokens:,} tokens, ~${est:.2f} API-equivalent."
        )
        interactive = confirm is not None and sys.stdin.isatty()
        if not yes and not (interactive and confirm and confirm("Run a pilot and continue?")):
            raise UsageNotConfirmedError("Not confirmed. Re-run with --yes to proceed.")

        pilot = missing[:pilot_calls]
        before = self.usage.cost_usd
        start = time.perf_counter()
        pilot_results = self.complete_many(pilot)
        spent = self.usage.cost_usd - before
        per_call = spent / max(len(pilot), 1)
        rest = len(missing) - len(pilot)
        projected = spent + per_call * rest
        wall = (time.perf_counter() - start) / max(len(pilot), 1) * rest
        log(
            f"Pilot: {len(pilot)} calls cost ${spent:.4f} API-equivalent "
            f"(${per_call:.5f}/call). Projected total for this step: ${projected:.2f} "
            f"API-equivalent, about {wall / 60:.0f} more minutes. Budget cap: ${budget_usd:.2f}."
        )
        if projected > budget_usd:
            raise BudgetExceededError(
                f"Projected ${projected:.2f} exceeds the budget cap ${budget_usd:.2f}. "
                "Reduce the sample size or raise --budget. The pilot responses are cached."
            )
        if not yes and interactive and confirm and not confirm("Continue with the full run?"):
            raise UsageNotConfirmedError("Stopped after the pilot.")
        # Reuse the pilot's results so their cost is not counted a second time as cache hits.
        done = {id(r): res for r, res in zip(pilot, pilot_results, strict=True)}
        rest_reqs = [r for r in reqs if id(r) not in done]
        rest_iter = iter(self.complete_many(rest_reqs))
        return [done[id(r)] if id(r) in done else next(rest_iter) for r in reqs]
