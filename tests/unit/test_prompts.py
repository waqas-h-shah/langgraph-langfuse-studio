from types import SimpleNamespace

import pytest

from studio.config import Settings
from studio.observability.prompts import PromptNotFoundError, PromptRegistry


def test_local_catalog_versions_and_active_prompt():
    registry = PromptRegistry.local()
    current = registry.get("research")
    previous = registry.get("research", version="1.0.0")
    assert current.version == "1.1.0"
    assert current.source == "local"
    assert "v1.1.0" in current.system
    assert previous.version == "1.0.0"
    assert "v1.0.0" in previous.system
    assert previous.system != current.system
    assert "{task}" in current.human
    assert "{knowledge}" in current.human

    listed = {item["name"]: item for item in registry.list_prompts()}
    assert listed["writer"]["active"] == "1.1.0"
    assert "1.0.0" in listed["writer"]["versions"]


def test_unknown_prompt_and_version():
    registry = PromptRegistry.local()
    with pytest.raises(PromptNotFoundError):
        registry.get("missing")
    with pytest.raises(PromptNotFoundError):
        registry.get("research", version="9.9.9")


def test_langfuse_failure_falls_back_to_local_active_prompt():
    class Offline:
        def get_prompt(self, *args, **kwargs):
            raise RuntimeError("langfuse unreachable")

    settings = Settings(_env_file=None, model_provider="fake")
    registry = PromptRegistry(settings, client=Offline())
    prompt = registry.get("writer")
    assert prompt.source == "local-fallback"
    assert prompt.version == "1.1.0"
    assert "Agent: writer" in prompt.system


def test_langfuse_prompt_overrides_system_and_keeps_local_human_template():
    class Remote:
        def get_prompt(self, name, **kwargs):
            return SimpleNamespace(
                name=name,
                version=7,
                is_fallback=False,
                get_langchain_prompt=lambda **kw: "Remote instructions without a role line.",
            )

    settings = Settings(_env_file=None, model_provider="fake")
    registry = PromptRegistry(settings, client=Remote())
    prompt = registry.get("research", label="production")
    assert prompt.source == "langfuse"
    assert prompt.version == "7"
    assert prompt.system.startswith("Agent: research")
    assert "Remote instructions" in prompt.system
    assert "{knowledge}" in prompt.human

    pinned = registry.get("research", version="1.0.0")
    assert pinned.source == "local"
    assert pinned.version == "1.0.0"


def test_explicit_langfuse_fallback_flag_uses_local_copy():
    class Fallback:
        def get_prompt(self, name, **kwargs):
            return SimpleNamespace(name=name, version=0, is_fallback=True, prompt="ignored")

    settings = Settings(_env_file=None, model_provider="fake")
    registry = PromptRegistry(settings, client=Fallback())
    prompt = registry.get("analyst")
    assert prompt.source == "local-fallback"
    assert "v1.0.0" in prompt.system
