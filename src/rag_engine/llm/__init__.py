"""LLM providers behind a common, task-routed interface."""

from __future__ import annotations

from typing import Any

from rag_engine.llm.base import (
    CHEAP_TASKS,
    ChatMessage,
    LLMError,
    LLMProvider,
    LLMRefusalError,
    LLMRequest,
    LLMResponse,
)
from rag_engine.llm.fake import FakeProvider

PROVIDERS = ("anthropic", "openai", "ollama", "fake")


def get_provider(
    name: str, model: str | None = None, cheap_model: str | None = None, **kwargs: Any
) -> LLMProvider:
    """Build a provider by name; ``None`` model arguments fall back to provider defaults."""
    overrides: dict[str, Any] = {
        k: v for k, v in (("model", model), ("cheap_model", cheap_model)) if v is not None
    }
    if name == "fake":
        return FakeProvider(**kwargs)
    if name == "anthropic":
        from rag_engine.llm.anthropic import AnthropicProvider

        return AnthropicProvider(**overrides, **kwargs)
    if name == "openai":
        from rag_engine.llm.openai import OpenAIProvider

        return OpenAIProvider(**overrides, **kwargs)
    if name == "ollama":
        from rag_engine.llm.ollama import OllamaProvider

        return OllamaProvider(**overrides, **kwargs)
    raise ValueError(f"Unknown LLM provider {name!r}; choose from {', '.join(PROVIDERS)}")


__all__ = [
    "CHEAP_TASKS",
    "PROVIDERS",
    "ChatMessage",
    "FakeProvider",
    "LLMError",
    "LLMProvider",
    "LLMRefusalError",
    "LLMRequest",
    "LLMResponse",
    "get_provider",
]
