"""Ollama provider over its local HTTP API (``/api/chat``)."""

from __future__ import annotations

import httpx

from rag_engine.llm.base import LLMError, LLMProvider, LLMRequest, LLMResponse


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        model: str = "llama3.1",
        cheap_model: str | None = None,
        *,
        base_url: str = "http://localhost:11434",
        timeout: float = 300.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(model, cheap_model)
        self.client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def complete(self, request: LLMRequest) -> LLMResponse:
        messages = [{"role": "system", "content": request.system}] if request.system else []
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)
        model = self.model_for(request.task)
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": request.max_tokens},
        }
        try:
            response = self.client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            raise LLMError(
                f"Ollama error {code}: {exc.response.text}", retryable=code >= 500
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach Ollama: {exc}", retryable=True) from exc
        data = response.json()
        return LLMResponse(
            text=data.get("message", {}).get("content", "").strip(),
            model=data.get("model", model),
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )
