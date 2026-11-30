"""Versioned prompt registry.

Local YAML under ``prompts/`` is the offline catalog. Each file has an active
version and an immutable history. When a Langfuse client is configured,
``get(name)`` fetches the labeled remote prompt and falls back to the active
local version if the fetch fails or the client returns its own fallback.

An explicit ``version`` always reads the local catalog. That keeps regression
tests pinned to a diffable file even when Langfuse is reachable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from studio.config import Settings

logger = logging.getLogger("studio.prompts")


class PromptNotFoundError(KeyError):
    """Raised when a prompt name or version is not in the local catalog."""


@dataclass
class VersionedPrompt:
    name: str
    version: str
    system: str
    human: str
    description: str = ""
    labels: list[str] = field(default_factory=list)
    source: str = "local"

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "labels": list(self.labels),
            "source": self.source,
        }


@dataclass
class _CatalogEntry:
    name: str
    description: str
    active: str
    versions: dict[str, dict[str, Any]]


class PromptRegistry:
    def __init__(self, settings: Settings | None = None, *, client: Any | None = None) -> None:
        self._settings = settings or Settings()
        self._client = client
        self._dir = self._settings.prompts_path
        self._catalog = self._load()

    @classmethod
    def local(cls, directory: Path | None = None) -> PromptRegistry:
        settings = Settings()
        if directory is not None:
            settings = settings.model_copy(update={"prompts_dir": directory})
        return cls(settings, client=None)

    def get(
        self,
        name: str,
        *,
        version: str | None = None,
        label: str | None = None,
    ) -> VersionedPrompt:
        if version is not None:
            prompt = self._local(name, version)
            prompt.source = "local"
            return prompt
        if self._client is None:
            prompt = self._local(name, None)
            prompt.source = "local"
            return prompt
        return self._remote_or_fallback(name, label or "production")

    def list_prompts(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for entry in self._catalog.values():
            active = self._local(entry.name, None)
            items.append(
                {
                    "name": entry.name,
                    "description": entry.description,
                    "active": entry.active,
                    "versions": sorted(entry.versions),
                    "source": active.source,
                    "labels": active.labels,
                }
            )
        return items

    def _remote_or_fallback(self, name: str, label: str) -> VersionedPrompt:
        local = self._local(name, None)
        try:
            remote = self._fetch(name, label, local.system)
        except Exception as exc:
            logger.warning("Langfuse prompt %s (%s) failed: %s", name, label, exc)
            local.source = "local-fallback"
            return local
        if remote is None or getattr(remote, "is_fallback", False):
            local.source = "local-fallback"
            return local
        system = _remote_text(remote)
        if f"Agent: {name}" not in system:
            system = f"Agent: {name}\n{system}"
        version = str(getattr(remote, "version", local.version))
        return VersionedPrompt(
            name=name,
            version=version,
            system=system,
            human=local.human,
            description=local.description,
            labels=[label],
            source="langfuse",
        )

    def _fetch(self, name: str, label: str, fallback: str) -> Any:
        try:
            return self._client.get_prompt(
                name,
                label=label,
                fallback=fallback,
                cache_ttl_seconds=0,
                max_retries=0,
            )
        except TypeError:
            return self._client.get_prompt(name, label=label)

    def _local(self, name: str, version: str | None) -> VersionedPrompt:
        entry = self._catalog.get(name)
        if entry is None:
            raise PromptNotFoundError(name)
        selected = version or entry.active
        raw = entry.versions.get(selected)
        if raw is None:
            raise PromptNotFoundError(f"{name}@{selected}")
        return VersionedPrompt(
            name=entry.name,
            version=str(raw["version"]),
            system=str(raw["system"]).strip() + "\n",
            human=str(raw["human"]).strip() + "\n",
            description=entry.description,
            labels=list(raw.get("labels") or []),
            source="local",
        )

    def _load(self) -> dict[str, _CatalogEntry]:
        catalog: dict[str, _CatalogEntry] = {}
        if not self._dir.is_dir():
            raise FileNotFoundError(f"Prompt directory not found: {self._dir}")
        for path in sorted(self._dir.glob("*.yaml")):
            document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            name = str(document["name"])
            versions = {str(item["version"]): item for item in document.get("versions") or []}
            active = str(document["active"])
            if active not in versions:
                raise PromptNotFoundError(f"{name} active version {active} is missing")
            catalog[name] = _CatalogEntry(
                name=name,
                description=str(document.get("description") or ""),
                active=active,
                versions=versions,
            )
        return catalog


def _remote_text(remote: Any) -> str:
    if hasattr(remote, "get_langchain_prompt"):
        return str(remote.get_langchain_prompt())
    text = str(getattr(remote, "prompt", ""))
    return text.replace("{{", "{").replace("}}", "}")
