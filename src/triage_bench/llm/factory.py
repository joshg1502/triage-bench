"""Build an ``LLMClient`` from config, ``.env`` and the chosen mode."""

from __future__ import annotations

from datetime import UTC, datetime

from triage_bench.config import Config
from triage_bench.llm.base import Provider
from triage_bench.llm.cache import ResponseCache
from triage_bench.llm.client import ALIAS_PRICES, LLMClient

PROVIDERS = ("claude_code", "anthropic", "openai_compatible", "mock")


def resolve_provider(cfg: Config, mode: str) -> tuple[str, str]:
    """(provider, model). Replay always uses the provider and model recorded in config, so
    a user's own ``.env`` cannot make the committed cache miss."""
    provider = str(cfg.get("llm.provider"))
    model = str(cfg.get("llm.model"))
    if mode != "replay":
        s = cfg.secrets
        if s.triage_llm_provider:
            provider = s.triage_llm_provider
            if provider != str(cfg.get("llm.provider")):
                model = s.triage_llm_model or ALIAS_PRICES.get(model, model)
        if s.triage_llm_model:
            model = s.triage_llm_model
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose one of {PROVIDERS}")
    return provider, model


def make_client(cfg: Config, mode: str, run_id: str | None = None) -> LLMClient:
    provider, model = resolve_provider(cfg, mode)
    run_id = run_id or f"{datetime.now(UTC):%Y%m%d}-{provider}-{model}".replace("/", "_")
    cache = ResponseCache(cfg.results_dir / "llm_cache", run_id)
    effort = cfg.get("llm.effort", "low")

    def factory() -> Provider:
        if provider == "mock":
            from triage_bench.llm.mock import MockProvider

            return MockProvider(model)
        if provider == "claude_code":
            from triage_bench.llm.claude_code import ClaudeCodeProvider

            return ClaudeCodeProvider(model, effort=effort)
        if provider == "anthropic":
            from triage_bench.llm.anthropic import AnthropicProvider

            key = cfg.secrets.anthropic_api_key
            return AnthropicProvider(
                model, key.get_secret_value() if key else None, cfg.prices, effort=effort
            )
        from triage_bench.llm.openai_compatible import OpenAICompatibleProvider

        okey = cfg.secrets.openai_compatible_api_key
        return OpenAICompatibleProvider(
            model,
            cfg.secrets.openai_compatible_base_url,
            okey.get_secret_value() if okey else None,
            cfg.prices,
        )

    return LLMClient(
        provider,
        model,
        cache,
        mode=mode,
        provider_factory=factory,
        concurrency=int(cfg.get("llm.concurrency", 4)),
        max_retries=int(cfg.get("llm.max_retries", 4)),
        prices=cfg.prices,
    )
