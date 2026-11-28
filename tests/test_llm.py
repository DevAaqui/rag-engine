import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from rag_engine.llm import FakeProvider, LLMError, LLMRefusalError, LLMRequest, get_provider
from rag_engine.llm.ollama import OllamaProvider
from rag_engine.llm.openai import OpenAIProvider
from rag_engine.prompts import (
    answer_request,
    cited_markers,
    parse_json_object,
    parse_lines,
    rerank_request,
)


def test_fake_provider_routes_cheap_tasks_and_records_calls() -> None:
    llm = FakeProvider()
    gen = llm.complete(answer_request("What is espresso?", ["Espresso is strong coffee."]))
    rr = llm.complete(rerank_request("espresso", ["Espresso is coffee", "Bikes"]))
    assert gen.model == "fake-model" and rr.model == "fake-model-cheap"
    assert gen.text == "Espresso is strong coffee. [1]"
    assert json.loads(rr.text)["scores"][0] > json.loads(rr.text)["scores"][1]
    assert [c.task for c in llm.calls] == ["generate", "rerank"]


def test_fake_provider_abstains_without_overlap() -> None:
    out = FakeProvider().complete(answer_request("quantum chromodynamics", ["Bikes need oil."]))
    assert out.text.startswith("I don't know")


def test_fake_provider_scripted_responses() -> None:
    llm = FakeProvider({"generate": "scripted", "hyde": lambda req: req.inputs["question"].upper()})
    assert llm.complete(answer_request("q", ["c"])).text == "scripted"
    assert (
        llm.complete(LLMRequest.from_prompt("p", task="hyde", inputs={"question": "abc"})).text
        == "ABC"
    )


def test_parse_json_object_tolerates_prose_and_fences() -> None:
    assert parse_json_object('Sure!\n```json\n{"scores": [1, 2]}\n```') == {"scores": [1, 2]}
    assert parse_json_object('{"a": "}"} trailing {junk}') == {"a": "}"}
    with pytest.raises(ValueError, match="No JSON object"):
        parse_json_object("no json here")


def test_parse_lines_and_citations() -> None:
    assert parse_lines("1. first\n- second\n\n* third\nfourth", limit=3) == [
        "first",
        "second",
        "third",
    ]
    assert cited_markers("A [2]. B [1][2]. C [3]") == [2, 1, 3]


# -- Anthropic ----------------------------------------------------------------------------


class _Recorder:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _message(text: str = "Answer [1]", stop_reason: str = "end_turn", **extra: Any) -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        model="claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
        **extra,
    )


def _anthropic(response: Any) -> tuple[Any, _Recorder, _Recorder]:
    pytest.importorskip("anthropic")
    from rag_engine.llm.anthropic import AnthropicProvider

    stable, beta = _Recorder(response), _Recorder(response)
    client = SimpleNamespace(messages=stable, beta=SimpleNamespace(messages=beta))
    return AnthropicProvider(client=client), stable, beta


def test_anthropic_generation_uses_main_model_with_fallback() -> None:
    provider, stable, beta = _anthropic(_message())
    out = provider.complete(answer_request("q", ["ctx"]))
    assert out.text == "Answer [1]" and out.input_tokens == 120
    assert not stable.calls
    call = beta.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["system"].startswith("You answer questions")
    assert "temperature" not in call


def test_anthropic_cheap_tasks_use_haiku_with_low_effort() -> None:
    provider, stable, beta = _anthropic(_message('{"scores": [3]}'))
    provider.complete(rerank_request("q", ["p"]))
    assert not beta.calls
    assert stable.calls[0]["model"] == "claude-haiku-5-5"
    assert stable.calls[0]["output_config"] == {"effort": "low"}
    assert "system" not in stable.calls[0]


def test_anthropic_refusal_raises() -> None:
    details = SimpleNamespace(category="cyber", explanation="")
    provider, _, _ = _anthropic(_message("", stop_reason="refusal", stop_details=details))
    with pytest.raises(LLMRefusalError, match="cyber"):
        provider.complete(answer_request("q", ["c"]))


def test_anthropic_errors_are_wrapped() -> None:
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    rate_limited = anthropic.RateLimitError(
        "slow down", response=httpx2.Response(429, request=request), body=None
    )
    provider, _, _ = _anthropic(rate_limited)
    with pytest.raises(LLMError) as info:
        provider.complete(answer_request("q", ["c"]))
    assert info.value.retryable

    provider, _, _ = _anthropic(anthropic.APIConnectionError(request=request))
    with pytest.raises(LLMError, match="Could not reach"):
        provider.complete(answer_request("q", ["c"]))


# -- OpenAI / Ollama ------------------------------------------------------------------------


def test_openai_provider_maps_messages() -> None:
    recorder = _Recorder(
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" hi "))],
            model="gpt-x",
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1),
        )
    )
    provider = OpenAIProvider(
        "gpt-x", "gpt-x-mini", client=SimpleNamespace(chat=SimpleNamespace(completions=recorder))
    )
    out = provider.complete(answer_request("q", ["c"]))
    assert out.text == "hi" and out.output_tokens == 1
    call = recorder.calls[0]
    assert call["model"] == "gpt-x"
    assert call["messages"][0]["role"] == "system"


def test_ollama_provider_chat_and_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["model"] == "broken":
            return httpx.Response(500, text="boom")
        return httpx.Response(
            200, json={"model": body["model"], "message": {"content": "ok"}, "eval_count": 2}
        )

    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    assert (
        OllamaProvider("llama3.1", client=client).complete(answer_request("q", ["c"])).text == "ok"
    )
    with pytest.raises(LLMError) as info:
        OllamaProvider("broken", client=client).complete(answer_request("q", ["c"]))
    assert info.value.retryable


def test_get_provider() -> None:
    assert isinstance(get_provider("fake"), FakeProvider)
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        get_provider("parrot")
