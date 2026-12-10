import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway, LLMGatewayUnavailableError
from Backend.services.tutor_graph import TutorGraph
from Backend.tests.test_agent_tools import tool_env
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest
from sqlalchemy import select
from Database.models.all_models import AIRun


def test_provider_selection_restricts_every_profile_and_direct_adapter(tool_env):
    cfg = Settings(_env_file=None, LLM_ENABLED=True, LLM_PROVIDER="openrouter",
                   LLM_INFERENCE_POLICY="cloud_only", OPENROUTER_API_KEY="test",
                   GEMINI_API_KEY="test", GROQ_INFERENCE_TOKEN="test", OLLAMA_BASE_URL="http://localhost:11434")
    providers = []
    def factory(provider, model, temperature, max_tokens):
        providers.append(provider)
        return FakeListChatModel(responses=["Raft uses randomized timeouts [Page 1]."])
    gateway = LLMGateway(settings=cfg, chat_model_factory=factory)
    try:
        for profile in ("default", "fast_chat", "long_context", "structured_json", "assessment_gen", "rubric_eval"):
            assert gateway.get_provider_chain(profile) == ["openrouter"]
        assert gateway.get_provider_chain(provider_chain=("gemini", "ollama")) == []
        with pytest.raises(LLMGatewayUnavailableError):
            gateway.get_chat_model("gemini")
        result = TutorGraph(tool_env["session"], tool_env["course"].id, tool_env["owner"].id,
                            TutorEngine(llm_gateway=gateway)).run(TutorQueryRequest(query="randomized timeouts"))
        assert not result.is_abstention and result.citations
        assert providers == ["openrouter"]
        trace = tool_env["session"].scalar(select(AIRun).where(AIRun.agent_role == "TUTOR"))
        assert trace.provider == "openrouter"
        assert trace.model == cfg.OPENROUTER_MODEL
        assert trace.inference_policy == "cloud_only"
    finally:
        gateway.close()
