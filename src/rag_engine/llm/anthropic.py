"""Anthropic (Claude) provider (``pip install 'rag-engine[anthropic]'``)."""

from __future__ import annotations

from typing import Any, Literal

from rag_engine.llm.base import (
    CHEAP_TASKS,
    LLMError,
    LLMProvider,
    LLMRefusalError,
    LLMRequest,
    LLMResponse,
)

Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_CHEAP_MODEL = "claude-haiku-5-5"

# Server-side refusal fallback: on a policy decline the API re-runs the request on a
# recommended fallback model within the same call. Only some models support it
# (Haiku does not), so it is applied per model.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = frozenset(
    {
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
    }
)


class AnthropicProvider(LLMProvider):
    """Claude via the official ``anthropic`` SDK.

    Design notes:

    * Generation runs on ``model`` (default Claude Sonnet 5.5); auxiliary steps (query
      rewriting, reranking, judging) run on ``cheap_model`` (default Claude Haiku 5.5).
    * Current Claude models think adaptively; depth is controlled with ``output_config.effort``
      rather than a token budget. Cheap steps default to ``low`` effort.
    * Thinking shares the output budget, so ``max_tokens`` is a generous ceiling rather than
      the expected answer length.
    * Sampling parameters (``temperature`` etc.) are deliberately not sent; current models
      only support the defaults.
    """

    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        cheap_model: str | None = DEFAULT_CHEAP_MODEL,
        *,
        effort: Effort = "medium",
        cheap_effort: Effort = "low",
        max_tokens: int = 16000,
        server_side_fallback: bool = True,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        super().__init__(model, cheap_model)
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "Install the 'anthropic' extra: pip install 'rag-engine[anthropic]'"
                ) from exc
            # Credentials resolve from ANTHROPIC_API_KEY (or an `ant auth login` profile).
            client = anthropic.Anthropic(timeout=timeout, max_retries=max_retries)
        self.client = client
        self.effort = effort
        self.cheap_effort = cheap_effort
        self.max_tokens = max_tokens
        self.server_side_fallback = server_side_fallback

    def _params(self, request: LLMRequest) -> dict[str, Any]:
        model = self.model_for(request.task)
        effort = self.cheap_effort if request.task in CHEAP_TASKS else self.effort
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max(self.max_tokens, request.max_tokens),
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "output_config": {"effort": effort},
        }
        if request.system:
            params["system"] = request.system
        return params

    def complete(self, request: LLMRequest) -> LLMResponse:
        import anthropic

        params = self._params(request)
        try:
            if self.server_side_fallback and params["model"] in _FALLBACK_MODELS:
                response = self.client.beta.messages.create(
                    **params, betas=[_FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self.client.messages.create(**params)
        except anthropic.RateLimitError as exc:
            raise LLMError(f"Anthropic rate limit: {exc.message}", retryable=True) from exc
        except anthropic.APIStatusError as exc:
            retryable = exc.status_code >= 500
            raise LLMError(
                f"Anthropic API error {exc.status_code}: {exc.message}", retryable=retryable
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}", retryable=True) from exc

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusalError(
                f"Claude declined the request (category: {category or 'unspecified'})"
            )

        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if response.stop_reason == "max_tokens" and not text:
            raise LLMError("Response hit max_tokens before producing any text; raise max_tokens")
        return LLMResponse(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
