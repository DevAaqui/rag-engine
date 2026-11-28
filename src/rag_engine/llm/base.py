"""Provider-agnostic LLM interface with per-task model routing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

# Auxiliary steps that run on the cheaper/faster model when a provider has one configured.
CHEAP_TASKS: frozenset[str] = frozenset(
    {"multi_query", "hyde", "decompose", "rerank", "judge_faithfulness", "judge_relevance"}
)


@dataclass(slots=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(slots=True)
class LLMRequest:
    """A single completion request.

    ``task`` names the pipeline step (``generate``, ``rerank``, ...). Providers use it to
    route cheap steps to a smaller model; it also makes logs and traces readable.
    ``inputs`` carries the structured values the prompt was rendered from. Real providers
    ignore it; :class:`~rag_engine.llm.fake.FakeProvider` uses it to respond deterministically.
    """

    messages: list[ChatMessage]
    system: str = ""
    task: str = "generate"
    max_tokens: int = 1024
    inputs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_prompt(cls, prompt: str, **kwargs: Any) -> LLMRequest:
        return cls(messages=[ChatMessage("user", prompt)], **kwargs)


@dataclass(slots=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMError(RuntimeError):
    """A provider call failed. ``retryable`` hints whether retrying later may succeed."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMRefusalError(LLMError):
    """The model declined the request (e.g. a safety classifier stop)."""


class LLMProvider(ABC):
    name: str = "llm"

    def __init__(self, model: str, cheap_model: str | None = None) -> None:
        self.model = model
        self.cheap_model = cheap_model or model

    def model_for(self, task: str) -> str:
        return self.cheap_model if task in CHEAP_TASKS else self.model

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse: ...
