"""
Unit tests for Multi-LLM Gateway (Update Plan Task P1.2).

All provider HTTP calls are mocked via httpx.MockTransport so the suite
runs 100% offline with zero network calls or hardcoded API keys.
"""

from __future__ import annotations

import json
from typing import List

import httpx
import pytest
from pydantic import BaseModel, Field

from Backend.core.config import Settings
from Backend.services.llm_gateway import (
    InferencePolicy,
    LLMGateway,
    LLMGatewayError,
    LLMGatewayUnavailableError,
    LLMSchemaError,
    extract_json_payload,
    normalize_lc_message_content,
)


class SampleConceptOutput(BaseModel):
    topic: str = Field(..., min_length=3)
    difficulty: int = Field(..., ge=1, le=5)


def _settings(**kwargs) -> Settings:
    defaults = {
        "_env_file": None,
        "GEMINI_API_KEY": "",
        "GROQ_INFERENCE_TOKEN": "",
        "MISTRAL_API_KEY": "",
        "OPENROUTER_API_KEY": "",
        "OLLAMA_BASE_URL": "",
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def test_gateway_disabled_without_credentials():
    gateway = LLMGateway(settings=_settings())
    assert gateway.is_enabled() is False
    with pytest.raises(LLMGatewayUnavailableError):
        gateway.generate_text("sys", "user")
    with pytest.raises(LLMGatewayUnavailableError):
        gateway.generate_structured("sys", "user", SampleConceptOutput)


def test_profile_routing_uses_configured_primary_adapters():
    recorded_urls: List[str] = []
    recorded_headers: List[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_urls.append(str(request.url))
        recorded_headers.append(dict(request.headers))
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url:
            body = json.loads(request.content.decode("utf-8"))
            gen_cfg = body.get("generationConfig", {})
            reply = (
                '{"topic": "Algorithms", "difficulty": 3}'
                if gen_cfg.get("responseMimeType") == "application/json"
                else "Gemini reply"
            )
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": reply}]}}]},
            )
        if "api.groq.com" in url:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Groq reply"}}]},
            )
        if "api.mistral.ai" in url:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"topic": "Algorithms", "difficulty": 3}'}}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    cfg = _settings(
        GEMINI_API_KEY="gem-test",
        GROQ_INFERENCE_TOKEN="groq-test",
        MISTRAL_API_KEY="mis-test",
        OPENROUTER_API_KEY="or-test",
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    gateway = LLMGateway(settings=cfg, http_client=client)

    fast_resp = gateway.generate_text("tutor", "Explain BFS", profile="fast_chat")
    assert fast_resp.provider == "groq"
    assert fast_resp.text == "Groq reply"

    long_resp = gateway.generate_text("extractor", "Extract text", profile="long_context")
    assert long_resp.provider == "gemini"
    assert long_resp.text == "Gemini reply"
    # Gemini API key must travel in header, never query string
    assert "gem-test" not in recorded_urls[1]
    assert recorded_headers[1]["x-goog-api-key"] == "gem-test"

    struct_resp = gateway.generate_structured("assessor", "Make topic", SampleConceptOutput, profile="assessment_gen")
    assert struct_resp.topic == "Graphs" or struct_resp.topic == "Algorithms"
    assert struct_resp.difficulty == 3
    # Active free-tier providers precede Mistral (which yields HTTP 402 without paid budget)
    assert "generativelanguage.googleapis.com" in recorded_urls[2]


def test_429_and_timeout_immediate_failover_chain():
    attempts: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        attempts.append(url)
        if "api.groq.com" in url:
            return httpx.Response(429, json={"error": "rate_limited"})
        if "generativelanguage.googleapis.com" in url:
            raise httpx.ReadTimeout("Simulated timeout", request=request)
        if "openrouter.ai" in url:
            return httpx.Response(503, json={"error": "upstream unavailable"})
        if "localhost:11434" in url:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Local Ollama fallback succeeded"}}]},
            )
        raise AssertionError(f"Unexpected request: {url}")

    cfg = _settings(
        GROQ_INFERENCE_TOKEN="groq-test",
        GEMINI_API_KEY="gem-test",
        OPENROUTER_API_KEY="or-test",
        OLLAMA_BASE_URL="http://localhost:11434/v1",
    )
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    resp = gateway.generate_text("sys", "Hello", profile="fast_chat")
    assert resp.provider == "ollama"
    assert resp.text == "Local Ollama fallback succeeded"
    assert len(attempts) == 4


def test_json_fence_extraction_and_targeted_llm_repair():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Invalid difficulty (99 > 5) wrapped in markdown fences with trailing comma
            bad_payload = '```json\n{"topic": "Neural Networks", "difficulty": 99,}\n```'
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": bad_payload}]}}]},
            )
        # Second call is the repair call -> returns valid JSON
        repaired_payload = 'Sure, here is the fixed JSON:\n{"topic": "Neural Networks", "difficulty": 4}'
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": repaired_payload}]}}]},
        )

    cfg = _settings(GEMINI_API_KEY="gem-test")
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = gateway.generate_structured("sys", "Extract concept", SampleConceptOutput)
    assert call_count == 2
    assert result.topic == "Neural Networks"
    assert result.difficulty == 4


def test_structured_failover_when_primary_schema_irreparable():
    providers_hit: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url:
            providers_hit.append("gemini")
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "not json at all"}]}}]},
            )
        if "openrouter.ai" in url:
            providers_hit.append("openrouter")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"topic": "Graphs", "difficulty": 2})}}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    cfg = _settings(GEMINI_API_KEY="gem-test", OPENROUTER_API_KEY="or-test")
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = gateway.generate_structured("sys", "Extract graphs", SampleConceptOutput)
    assert result.topic == "Graphs"
    assert result.difficulty == 2
    assert providers_hit == ["gemini", "gemini", "openrouter"]


def test_structured_raises_schema_error_when_all_providers_fail_validation():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"wrong": "fields"}'}}]},
        )

    cfg = _settings(MISTRAL_API_KEY="mis-test")
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(LLMSchemaError):
        gateway.generate_structured("sys", "prompt", SampleConceptOutput)


def test_prompt_caching_prevents_duplicate_http_calls():
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"topic": "Caching", "difficulty": 2}'}}]},
        )

    cfg = _settings(GROQ_INFERENCE_TOKEN="groq-test")
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    first = gateway.generate_structured("sys", "prompt", SampleConceptOutput, profile="fast_chat")
    second = gateway.generate_structured("sys", "prompt", SampleConceptOutput, profile="fast_chat")
    assert http_calls == 1
    assert first == second

    text_1 = gateway.generate_text("sys", "hello", profile="fast_chat")
    text_2 = gateway.generate_text("sys", "hello", profile="fast_chat")
    assert http_calls == 2
    assert text_1.cached is False
    assert text_2.cached is True
    assert text_1.text == text_2.text

    gateway.clear_cache()
    text_3 = gateway.generate_text("sys", "hello", profile="fast_chat")
    assert http_calls == 3
    assert text_3.cached is False


def test_all_providers_exhausted_raises_gateway_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    cfg = _settings(GEMINI_API_KEY="gem-test", MISTRAL_API_KEY="mis-test")
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(LLMGatewayError):
        gateway.generate_text("sys", "prompt", profile="long_context")


def test_extract_json_payload_handles_fences_and_trailing_commas():
    raw = 'Here you go:\n```json\n{"a": 1, "b": [2, 3,],}\n```\nHope this helps!'
    assert json.loads(extract_json_payload(raw)) == {"a": 1, "b": [2, 3]}


def test_billing_402_triggers_failover():
    providers_hit: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.mistral.ai" in url:
            providers_hit.append("mistral")
            return httpx.Response(
                402,
                json={
                    "object": "error",
                    "message": "You need a subscription to access this API.",
                    "type": "billing_no_api_budget_configured",
                    "code": "2314",
                },
            )
        if "openrouter.ai" in url:
            providers_hit.append("openrouter")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"topic": "Stacks", "difficulty": 2}'}}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    cfg = _settings(MISTRAL_API_KEY="mis-test", OPENROUTER_API_KEY="or-test")
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = gateway.generate_structured(
        "sys",
        "Make stack item",
        SampleConceptOutput,
        profile="assessment_gen",
        provider_chain=("mistral", "openrouter"),
    )
    assert res.topic == "Stacks"
    assert res.difficulty == 2
    assert providers_hit == ["mistral", "openrouter"]
    assert gateway.last_telemetry is not None
    assert gateway.last_telemetry["fallback_used"] is True
    assert gateway.last_telemetry["provider"] == "openrouter"

    caps = {c.provider: c for c in gateway.list_provider_capabilities()}
    assert caps["mistral"].status == "billing_blocked"
    assert caps["mistral"].billing_code == "billing_no_api_budget_configured (HTTP 402)"
    # Subsequent default-chain call skips billing-blocked mistral automatically
    assert "mistral" not in gateway.get_provider_chain("assessment_gen")


def test_langchain_adapters_prompt_structured_and_bind_tools():
    from typing import Any, Optional, Type
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.runnables import RunnableLambda
    from langchain_core.tools import tool

    @tool
    def lookup_source(page: int) -> str:
        """Read extracted source page."""
        return f"Page {page}"

    class StubChatModel(BaseChatModel):
        provider_name: str
        mode: str = "ok"

        @property
        def _llm_type(self) -> str:
            return f"stub-{self.provider_name}"

        def _generate(
            self,
            messages: List[BaseMessage],
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            if self.mode == "402":
                raise RuntimeError("402 billing_no_api_budget_configured (2314)")
            if self.mode == "gemini_blocks":
                msg = AIMessage(
                    content=[{"type": "text", "text": "Normalized block response", "extras": {"sig": "x"}}],
                    usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
                )
                return ChatResult(generations=[ChatGeneration(message=msg)])
            msg = AIMessage(
                content=f"{self.provider_name} text ok",
                usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        def bind_tools(self, tools, **kwargs: Any):
            tool_names = [getattr(t, "name", str(t)) for t in tools]
            return RunnableLambda(
                lambda msgs: AIMessage(
                    content="",
                    tool_calls=[{"name": tool_names[0], "args": {"page": 2}, "id": "call_1"}],
                    usage_metadata={"input_tokens": 6, "output_tokens": 4, "total_tokens": 10},
                )
            )

        def with_structured_output(self, schema: Type[BaseModel], include_raw: bool = False, **kwargs: Any):
            if self.mode == "402":
                def raise_402(_msgs):
                    raise RuntimeError("HTTP 402 billing_no_api_budget_configured")
                return RunnableLambda(raise_402)
            def produce(_msgs):
                parsed = schema(topic="LangGraph Agents", difficulty=4)
                raw = AIMessage(
                    content=parsed.model_dump_json(),
                    usage_metadata={"input_tokens": 7, "output_tokens": 5, "total_tokens": 12},
                )
                return {"raw": raw, "parsed": parsed, "parsing_error": None} if include_raw else parsed
            return RunnableLambda(produce)

    def factory(provider: str, model: str, temp: Optional[float], max_tokens: int) -> BaseChatModel:
        if provider == "mistral":
            return StubChatModel(provider_name=provider, mode="402")
        if provider == "gemini":
            return StubChatModel(provider_name=provider, mode="gemini_blocks")
        return StubChatModel(provider_name=provider, mode="ok")

    cfg = _settings(GEMINI_API_KEY="g", GROQ_INFERENCE_TOKEN="q", MISTRAL_API_KEY="m")
    gateway = LLMGateway(settings=cfg, chat_model_factory=factory)

    # 1. Text with Gemini list-block normalization & curly braces in user text (no prompt injection/KeyError)
    txt = gateway.generate_text("System rules", "JSON snippet: {key: value}", profile="long_context")
    assert txt.provider == "gemini"
    assert txt.text == "Normalized block response"
    assert txt.usage == {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}

    # 2. Structured output with 402 failover from forced mistral -> gemini
    so = gateway.generate_structured(
        "Extract topic",
        "Analyze LangGraph agents.",
        SampleConceptOutput,
        profile="structured_json",
        provider_chain=("mistral", "gemini"),
    )
    assert so.topic == "LangGraph Agents"
    assert so.difficulty == 4
    assert gateway.last_telemetry["fallback_used"] is True
    assert gateway.last_telemetry["attempted_providers"] == ["mistral", "gemini"]

    # 3. Tool binding through shared LangChain BaseChatModel
    tool_res = gateway.invoke_messages(
        gateway.build_prompt_messages("Tutor system", "Inspect page 2"),
        tools=[lookup_source],
        profile="fast_chat",
    )
    assert tool_res.provider == "groq"
    assert len(tool_res.tool_calls) == 1
    assert tool_res.tool_calls[0]["name"] == "lookup_source"
    assert tool_res.tool_calls[0]["args"] == {"page": 2}


def test_inference_policy_local_only_and_cloud_only_isolation():
    cfg_cloud_only = _settings(GEMINI_API_KEY="gem-key")
    gw_local_blocked = LLMGateway(settings=cfg_cloud_only)
    assert gw_local_blocked.is_enabled(policy=InferencePolicy.LOCAL_ONLY) is False
    with pytest.raises(LLMGatewayUnavailableError):
        gw_local_blocked.get_chat_model("gemini", policy=InferencePolicy.LOCAL_ONLY)
    with pytest.raises(LLMGatewayUnavailableError):
        gw_local_blocked.generate_text("sys", "user", policy=InferencePolicy.LOCAL_ONLY)

    cfg_both = _settings(GEMINI_API_KEY="gem-key", OLLAMA_BASE_URL="http://localhost:11434/v1")
    gw_both = LLMGateway(settings=cfg_both)
    assert gw_both.get_provider_chain("fast_chat", policy=InferencePolicy.LOCAL_ONLY) == ["ollama"]
    assert gw_both.get_provider_chain("fast_chat", policy=InferencePolicy.CLOUD_ONLY) == ["gemini"]
    assert gw_both.get_provider_chain("fast_chat", policy=InferencePolicy.CLOUD_WITH_LOCAL_FALLBACK) == [
        "gemini",
        "ollama",
    ]
    local_model = gw_both.get_chat_model("ollama", policy=InferencePolicy.LOCAL_ONLY)
    assert local_model.model == "qwen2.5:7b"

    caps = {c.provider: c for c in gw_both.list_provider_capabilities(policy=InferencePolicy.LOCAL_ONLY)}
    assert caps["gemini"].status == "policy_excluded"
    assert caps["ollama"].status == "ready"
    assert normalize_lc_message_content([{"type": "text", "text": "Hello"}, {"type": "text", "text": " World"}]) == "Hello World"


@pytest.mark.parametrize("recover", [True, False])
def test_empty_chat_response_retries_once_with_safe_diagnostics(recover):
    from langchain_core.messages import AIMessage, HumanMessage
    calls = []
    class Model:
        def invoke(self, messages):
            calls.append(messages)
            if recover and len(calls) == 2:
                return AIMessage(content="Recovered")
            return AIMessage(content="", response_metadata={"finish_reason": "length", "private": "source-secret"},
                             usage_metadata={"input_tokens": 8, "output_tokens": 700, "total_tokens": 708})
    gateway = LLMGateway(settings=_settings(OPENROUTER_API_KEY="test-key"),
                         chat_model_factory=lambda *args: Model())
    if recover:
        result = gateway.invoke_messages([HumanMessage(content="private question")], provider_chain=["openrouter"])
        assert result.text == "Recovered"
    else:
        with pytest.raises(LLMGatewayError, match="after one retry"):
            gateway.invoke_messages([HumanMessage(content="private question")], provider_chain=["openrouter"])
    assert len(calls) == 2
    failed = [e for e in gateway.telemetry_history if (e.get("usage") or {}).get("empty_response")]
    assert len(failed) == (1 if recover else 2)
    assert failed[0]["usage"]["finish_reason"] == "length"
    assert failed[0]["usage"]["output_tokens"] == 700
    assert "source-secret" not in str(gateway.telemetry_history)
    assert "private question" not in str(gateway.telemetry_history)
    gateway.close()


def test_structured_repair_preserves_evidence_and_tool_arguments():
    from langchain_core.messages import AIMessage
    requests = []
    class Structured:
        def invoke(self, messages):
            return {"parsed": SampleConceptOutput(topic="Unsupported topic", difficulty=2),
                    "raw": AIMessage(content="", tool_calls=[{"name": "SampleConceptOutput", "id": "draft", "args": {"topic": "Unsupported topic", "difficulty": 2}}]),
                    "parsing_error": None}
    class Model:
        def with_structured_output(self, *args, **kwargs): return Structured()
        def invoke(self, messages):
            requests.append(messages)
            assert "Allowed source topic: Consensus" in messages[1].content
            assert "Unsupported topic" in messages[1].content
            assert "not a JSON schema" in messages[1].content
            return AIMessage(content='{"topic":"Consensus","difficulty":2}')
    def supported(value):
        if value.topic != "Consensus": raise ValueError("Topic is not supported by evidence")
        return value
    gateway = LLMGateway(settings=_settings(OPENROUTER_API_KEY="test-key"), chat_model_factory=lambda *args: Model())
    result = gateway.generate_structured("Use only supplied sources", "Allowed source topic: Consensus", SampleConceptOutput,
                                         validator=supported, max_repair_attempts=1, provider_chain=["openrouter"])
    assert result.topic == "Consensus" and len(requests) == 1
    gateway.close()
