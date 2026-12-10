import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway, LLMGatewayUnavailableError
from Backend.scripts.check_local_inference import inspect_runtime
from Backend.tests.test_agent_tools import tool_env
from Backend.services.tutor_graph import TutorGraph
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest


def settings(**kwargs):
    values = dict(_env_file=None, LLM_ENABLED=True, LLM_INFERENCE_POLICY="local_only",
                  OLLAMA_BASE_URL="http://127.0.0.1:11434", GEMINI_API_KEY="test-cloud-key")
    values.update(kwargs)
    return Settings(**values)


@pytest.mark.parametrize("url", ["https://ollama.com", "http://192.168.1.5:11434", "http://localhost.evil.invalid", "http://user:password@localhost"])
def test_local_policy_rejects_remote_endpoints_before_any_adapter(url):
    gateway = LLMGateway(settings=settings(OLLAMA_BASE_URL=url), chat_model_factory=lambda *args: pytest.fail("No adapter allowed"))
    try:
        with pytest.raises(LLMGatewayUnavailableError):
            gateway.generate_text("private", "private")
    finally:
        gateway.close()


def test_local_adapter_configuration_and_cloud_tags():
    gateway = LLMGateway(settings=settings(OLLAMA_MODEL="qwen2.5:7b", OLLAMA_NUM_CTX=8192))
    try:
        model = gateway.get_chat_model("ollama")
        assert model.num_ctx == 8192 and model.keep_alive == 0
        assert model.client_kwargs["trust_env"] is False
        assert model.client_kwargs["follow_redirects"] is False
        gateway.settings.OLLAMA_MODEL = "example:cloud"
        with pytest.raises(LLMGatewayUnavailableError):
            gateway.get_chat_model("ollama")
    finally:
        gateway.close()


@pytest.mark.parametrize("fail", [False, True])
def test_tutor_graph_local_policy_never_constructs_cloud_adapter(tool_env, fail):
    providers = []
    def factory(provider, model, temperature, max_tokens):
        providers.append(provider)
        assert provider == "ollama"
        if fail:
            raise RuntimeError("Local server unavailable")
        return FakeListChatModel(responses=["Raft uses randomized timeouts [Page 1]."])
    gateway = LLMGateway(settings=settings(), chat_model_factory=factory)
    try:
        result = TutorGraph(tool_env["session"], tool_env["course"].id, tool_env["owner"].id, TutorEngine(llm_gateway=gateway)).run(TutorQueryRequest(query="randomized timeouts"))
        assert not result.is_abstention and result.citations
        assert providers == ["ollama"]
        if fail:
            assert result.answer.startswith("Based on the course materials:")
    finally:
        gateway.close()


def test_inspection_never_pulls_models_and_rejects_remote_alias():
    paths = []
    def handler(request):
        paths.append(request.url.path)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b", "digest": "test", "size": 1}]})
        return httpx.Response(200, json={"remote_model": "remote-alias", "capabilities": ["completion", "tools"]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = inspect_runtime(settings(), client)
    assert result["status"] == "BLOCKED"
    assert paths == ["/api/tags", "/api/show"]
