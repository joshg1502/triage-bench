"""Configuration: YAML defaults in ``config/`` plus secrets from ``.env`` or the environment.

Secrets are read with pydantic-settings and held as ``SecretStr`` so they are never
printed by accident. They are only needed by the API-key providers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root(start: Path | None = None) -> Path:
    """Return the project root: ``$TRIAGE_HOME`` if set, else the nearest parent with config/."""
    env = os.environ.get("TRIAGE_HOME")
    if env:
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "config" / "default.yaml").exists():
            return candidate
    # Fall back to the source checkout this package lives in.
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "config" / "default.yaml").exists():
        return pkg_root
    return here


class Secrets(BaseSettings):
    """Keys and provider choice. Read from a project-local ``.env`` first, then the environment."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_file_encoding="utf-8")

    anthropic_api_key: SecretStr | None = None
    openai_compatible_api_key: SecretStr | None = None
    openai_compatible_base_url: str | None = None
    triage_llm_provider: str | None = None
    triage_llm_model: str | None = None


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def banking77(self) -> Path:
        return self.data / "banking77"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def llm_cache(self) -> Path:
        return self.results / "llm_cache"

    @property
    def kb(self) -> Path:
        return self.root / "kb"

    @property
    def embed_cache(self) -> Path:
        return self.root / ".cache" / "embeddings"


class Config:
    """Merged view of ``config/default.yaml`` and the other YAML files."""

    def __init__(self, root: Path | None = None, results_dir: Path | None = None) -> None:
        self.paths = Paths(root or find_project_root())
        self._results_override = results_dir
        with (self.paths.config / "default.yaml").open() as f:
            self.raw: dict[str, Any] = yaml.safe_load(f)

    @property
    def results_dir(self) -> Path:
        return self._results_override or self.paths.results

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @cached_property
    def always_human(self) -> list[str]:
        with (self.paths.config / "always_human_intents.yaml").open() as f:
            return list(yaml.safe_load(f)["always_human"])

    @cached_property
    def prices(self) -> dict[str, Any]:
        with (self.paths.config / "prices.yaml").open() as f:
            data: dict[str, Any] = yaml.safe_load(f)
        return data

    @cached_property
    def secrets(self) -> Secrets:
        env_file = self.paths.root / ".env"
        return Secrets(_env_file=env_file if env_file.exists() else None)  # type: ignore[call-arg]
