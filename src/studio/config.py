"""Runtime settings.

Provider selection is explicit. ``auto`` uses OpenAI when ``OPENAI_API_KEY`` is
set, otherwise Anthropic, otherwise the offline fake model. Missing Langfuse
keys keep tracing on the local recorder.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["auto", "fake", "openai", "anthropic"]
CheckpointBackend = Literal["memory", "sqlite"]


def repo_root() -> Path:
    """Directory that holds ``prompts/`` and ``data/``.

    Editable checkouts keep those folders next to ``src/``. A Docker image
    keeps them in the working directory. Walk both before falling back to the
    source tree's grandparent.
    """
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), *here.parents]
    for candidate in candidates:
        has_prompts = (candidate / "prompts").is_dir()
        has_dataset = (candidate / "data" / "eval_dataset.json").is_file()
        if has_prompts and has_dataset:
            return candidate
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-backed settings. Empty strings are treated as unset."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    model_provider: ProviderName = "auto"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-3-5-haiku-latest"

    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
    )

    max_revisions: int = Field(default=2, ge=0, le=5)
    checkpoint_backend: CheckpointBackend = "memory"
    checkpoint_path: str = ".studio/checkpoints.sqlite"
    prompts_dir: Path = Field(default_factory=lambda: Path("prompts"))
    eval_dataset_path: Path = Field(default_factory=lambda: Path("data/eval_dataset.json"))

    @field_validator(
        "openai_api_key",
        "anthropic_api_key",
        "langfuse_public_key",
        "langfuse_secret_key",
        mode="before",
    )
    @classmethod
    def blank_secret(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def resolve_path(self, path: Path | str) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        from_cwd = Path.cwd() / candidate
        if from_cwd.exists():
            return from_cwd
        return repo_root() / candidate

    @property
    def prompts_path(self) -> Path:
        return self.resolve_path(self.prompts_dir)

    @property
    def dataset_path(self) -> Path:
        return self.resolve_path(self.eval_dataset_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
