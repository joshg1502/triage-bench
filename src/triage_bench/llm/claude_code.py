"""``claude_code`` provider: the owner's local Claude Code CLI in headless mode.

PERSONAL, LOCAL USE ONLY. This provider runs ``claude -p`` on the owner's machine, which
authenticates with the owner's logged-in Claude subscription. It exists so the owner can
produce the benchmark and showcase caches without an API key. It must never be used in the
hosted demo or offered to other users: Anthropic does not allow subscription credentials to
be used on other people's behalf. Anyone else should use the ``anthropic`` or
``openai_compatible`` provider with their own key.

Each call runs from a fresh, empty temporary directory with tools disabled, no session
persistence, no MCP servers, no settings sources and a replacement system prompt, so the
project's files, ``CLAUDE.md`` and MCP servers cannot leak into the prompt. ``--bare`` is
not used: bare mode needs an API key and ignores the subscription login.

Latency here includes process start-up and Claude Code's own overhead, so it is reported
separately and never compared with direct API latency. Cost is the CLI's ``total_cost_usd``,
an API-equivalent figure, not what the owner pays.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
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

API_KEY_MESSAGE = (
    "ANTHROPIC_API_KEY is set in your environment. The claude_code provider refuses to run, "
    "because the Claude Code CLI would bill that key at API rates instead of using your "
    "subscription login. Unset it (`unset ANTHROPIC_API_KEY`) to use claude_code, or choose "
    "the `anthropic` provider deliberately (TRIAGE_LLM_PROVIDER=anthropic)."
)


def check_environment(env: dict[str, str] | None = None) -> str:
    """Fail fast on an unsafe environment; return the path of the ``claude`` binary."""
    env = dict(os.environ) if env is None else env
    if env.get("ANTHROPIC_API_KEY"):
        raise ProviderUnavailableError(API_KEY_MESSAGE)
    binary = shutil.which("claude", path=env.get("PATH"))
    if binary is None:
        raise ProviderUnavailableError(
            "The `claude` CLI was not found on PATH. Install Claude Code and log in "
            "(https://code.claude.com), or use the anthropic / openai_compatible provider."
        )
    return binary


def build_command(binary: str, model: str, req: LLMRequest, effort: str | None) -> list[str]:
    cmd = [
        binary,
        "-p",
        "--output-format",
        "json",
        "--model",
        model,
        "--tools",
        "",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--system-prompt",
        req.system,
        "--max-turns",
        "3",
    ]
    if effort:
        cmd += ["--effort", effort]
    if req.json_schema is not None:
        cmd += ["--json-schema", json.dumps(req.json_schema, separators=(",", ":"))]
    return cmd


def parse_payload(stdout: str) -> tuple[dict[str, Any] | None, str, int, int, float, str]:
    """Return (structured, text, input_tokens, output_tokens, cost_usd, model_id)."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise LLMError(f"claude CLI returned non-JSON output: {stdout[:200]!r}") from e
    if payload.get("is_error"):
        msg = str(payload.get("result") or payload.get("api_error_status") or "unknown error")
        if "rate" in msg.lower() or "429" in msg or "limit" in msg.lower():
            raise RateLimitedError(f"claude CLI: {msg[:300]}")
        raise LLMError(f"claude CLI reported an error: {msg[:300]}")
    usage = payload.get("usage") or {}
    input_tokens = int(
        usage.get("input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0)
        + usage.get("cache_read_input_tokens", 0)
    )
    output_tokens = int(usage.get("output_tokens", 0))
    model_usage = payload.get("modelUsage") or {}
    model_id = (
        max(model_usage, key=lambda m: model_usage[m].get("outputTokens", 0))
        if model_usage
        else "unknown"
    )
    structured = payload.get("structured_output")
    text = payload.get("result") or ""
    if isinstance(structured, dict):
        text = json.dumps(structured, ensure_ascii=False)
    else:
        structured = parse_json_text(text)
    return (
        structured,
        text,
        input_tokens,
        output_tokens,
        float(payload.get("total_cost_usd") or 0.0),
        model_id,
    )


class ClaudeCodeProvider:
    name = "claude_code"

    def __init__(self, model: str = "haiku", effort: str | None = "low", timeout_s: float = 180):
        self.model = model
        self.effort = effort
        self.timeout_s = timeout_s
        self.binary = check_environment()

    def complete(self, request: LLMRequest) -> LLMResponse:
        check_environment()  # re-check: the environment can change during a long run
        cmd = build_command(self.binary, self.model, request, self.effort)
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="triage-cc-") as empty_dir:
            try:
                proc = subprocess.run(
                    cmd,
                    input=request.user,
                    capture_output=True,
                    text=True,
                    cwd=empty_dir,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as e:
                raise RateLimitedError(f"claude CLI timed out after {self.timeout_s}s") from e
        latency_ms = 1000 * (time.perf_counter() - start)
        if proc.returncode != 0 and not proc.stdout.strip():
            raise LLMError(f"claude CLI exited {proc.returncode}: {proc.stderr.strip()[:300]}")
        structured, text, tin, tout, cost, model_id = parse_payload(proc.stdout)
        return LLMResponse(
            text=text,
            parsed=structured,
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=cost,
            latency_ms=latency_ms,
            model_id=model_id,
        )
