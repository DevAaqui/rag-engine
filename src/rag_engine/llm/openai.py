"""OpenAI provider (``pip install 'rag-engine[openai]'``)."""

from __future__ import annotations

from typing import Any

from rag_engine.llm.base import LLMError, LLMProvider, LLMRequest, LLMResponse


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions. Model names are configurable; defaults are placeholders you
    should set to whatever models your account uses."""

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-5",
        cheap_model: str | None = "gpt-5-mini",
        *,
        client: Any | None = None,
    ) -> None:
        super().__init__(model, cheap_model)
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "Install the 'openai' extra: pip install 'rag-engine[openai]'"
                ) from exc
            client = OpenAI()
        self.client: Any = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)
        model = self.model_for(request.task)
        try:
            response = self.client.chat.completions.create(
                model=model, messages=messages, max_completion_tokens=request.max_tokens
            )
        except Exception as exc:  # the openai SDK is optional, so match its errors generically
            status = getattr(exc, "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            raise LLMError(f"OpenAI request failed: {exc}", retryable=retryable) from exc
        choice = response.choices[0]
        usage = response.usage
        return LLMResponse(
            text=(choice.message.content or "").strip(),
            model=response.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
