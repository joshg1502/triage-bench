"""On-disk LLM response cache: one JSON Lines file per run under ``results/llm_cache/``.

Key: (provider, model, prompt template version, prompt hash, temperature, sample index).
Each line holds the key fields, the raw response text, token counts, cost, latency, a
timestamp and the model ID the provider reported. Nothing secret is ever written: no keys,
no headers, no environment.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from triage_bench.llm.base import LLMRequest, LLMResponse, parse_json_text


def cache_key(provider: str, model: str, req: LLMRequest) -> str:
    parts = [
        provider,
        model,
        req.template_version,
        req.prompt_hash(),
        "default" if req.temperature is None else f"{req.temperature:g}",
        str(req.sample_index),
    ]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _open_lines(path: Path) -> Iterator[str]:
    opener: Any = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        yield from f


class ResponseCache:
    """Reads every cache file in ``directory``; appends new entries to ``<run_id>.jsonl``."""

    def __init__(self, directory: Path, run_id: str) -> None:
        self.directory = directory
        self.run_id = run_id
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._fh: TextIO | None = None
        self.used_files: set[str] = set()
        self._file_of: dict[str, str] = {}
        if directory.exists():
            for path in sorted(directory.glob("*.jsonl*")):
                for line in _open_lines(path):
                    if line.strip():
                        entry = json.loads(line)
                        self._entries[entry["key"]] = entry
                        self._file_of[entry["key"]] = path.name

    @property
    def path(self) -> Path:
        return self.directory / f"{self.run_id}.jsonl"

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def get(self, key: str) -> LLMResponse | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        with self._lock:
            self.used_files.add(self._file_of.get(key, self.path.name))
        text = entry["response_text"]
        return LLMResponse(
            text=text,
            parsed=parse_json_text(text),
            input_tokens=int(entry["input_tokens"]),
            output_tokens=int(entry["output_tokens"]),
            cost_usd=float(entry["cost_usd"]),
            latency_ms=float(entry["latency_ms"]),
            model_id=str(entry["model_id"]),
            cached=True,
        )

    def put(self, key: str, provider: str, model: str, req: LLMRequest, resp: LLMResponse) -> None:
        entry = {
            "key": key,
            "provider": provider,
            "model": model,
            "task": req.task,
            "template_version": req.template_version,
            "prompt_hash": req.prompt_hash(),
            "temperature": req.temperature,
            "sample_index": req.sample_index,
            "label": req.label,
            "response_text": resp.text,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost_usd": resp.cost_usd,
            "latency_ms": round(resp.latency_ms, 1),
            "model_id": resp.model_id,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with self._lock:
            if self._fh is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                self._fh = self.path.open("a", encoding="utf-8")
            self._fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            self._fh.flush()
            self._entries[key] = entry
            self._file_of[key] = self.path.name
            self.used_files.add(self.path.name)

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
