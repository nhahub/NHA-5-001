"""
Eduvance AI - Shared LangChain Multi-LLM Gateway & Failover Router
Update Plan Task P1.2 + AI System V2 Task T03

Single provider-policy source across the platform:
- Wraps official LangChain chat models (Google Gemini, Groq, OpenRouter/OpenAI,
  Mistral AI, and local Ollama) behind a unified BaseChatModel / prompt /
  structured-output / bind_tools contract.
- Enforces explicit InferencePolicy (`cloud_only`, `cloud_with_local_fallback`,
  `local_only`) where `local_only` fails closed without issuing cloud requests.
- Tracks per-provider capability & health records (including HTTP 402 billing
  blocks such as Mistral `billing_no_api_budget_configured`) without masking
  failover identity or telemetry.
- Preserves injected httpx.Client transport support for offline mock tests and
  bounded prompt+schema SHA-256 LRU caching.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
import re
import threading
from urllib.parse import urlsplit
from uuid import uuid4
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, TypeVar

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from Backend.core.config import Settings, settings as default_settings
from Backend.services.trace_safety import safe_diagnostic, configured_secrets

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
BILLING_STATUS_CODES = {402}
FAILOVER_STATUS_CODES = RETRYABLE_STATUS_CODES | BILLING_STATUS_CODES | {400, 401, 403, 404, 422}

DEFAULT_PROVIDER_CHAIN = ("gemini", "groq", "openrouter", "mistral", "ollama")

# Free-tier operational providers precede Mistral (which returns 402 without a paid budget).
PROFILE_PROVIDER_CHAINS: Dict[str, tuple[str, ...]] = {
    "long_context": ("gemini", "openrouter", "groq", "mistral", "ollama"),
    "structured_json": ("gemini", "openrouter", "groq", "mistral", "ollama"),
    "fast_chat": ("groq", "gemini", "openrouter", "mistral", "ollama"),
    "assessment_gen": ("gemini", "groq", "openrouter", "mistral", "ollama"),
    "rubric_eval": ("groq", "gemini", "openrouter", "mistral", "ollama"),
    "vision_ocr": ("gemini", "openrouter", "groq", "mistral", "ollama"),
}

EMBEDDING_PROVIDER_CHAIN: tuple[str, ...] = ("gemini", "openrouter", "mistral", "ollama")

DEFAULT_EMBEDDING_MODELS: Dict[str, str] = {
    "gemini": "gemini-embedding-001",
    "openrouter": "nvidia/nemotron-3.5-embed-1b:free",
    "mistral": "mistral-embed",
    "ollama": "nomic-embed-text",
}

DEFAULT_MODELS: Dict[str, Dict[str, str]] = {
    "gemini": {
        "long_context": "gemini-3.5-flash-lite",
        "structured_json": "gemini-3.5-flash-lite",
        "assessment_gen": "gemini-3.5-flash-lite",
        "fast_chat": "gemini-3.5-flash-lite",
        "rubric_eval": "gemini-3.5-flash-lite",
        "vision_ocr": "gemini-3.5-flash-lite",
        "default": "gemini-3.5-flash-lite",
    },
    "groq": {
        "long_context": "qwen/qwen3.8-27b",
        "structured_json": "qwen/qwen3.8-27b",
        "assessment_gen": "qwen/qwen3.8-27b",
        "fast_chat": "qwen/qwen3.8-27b",
        "rubric_eval": "qwen/qwen3.8-27b",
        "default": "qwen/qwen3.8-27b",
    },
    "mistral": {
        "default": "mistral-small-latest",
    },
    "openrouter": {
        "default": "nvidia/nemotron-3.5-super-vl:free",
    },
    "ollama": {
        "default": "qwen2.5:7b",
    },
}

PROVIDER_BASE_CAPABILITIES: Dict[str, Dict[str, bool]] = {
    "gemini": {"text": True, "structured_output": True, "tool_calling": True, "is_local": False},
    "groq": {"text": True, "structured_output": True, "tool_calling": True, "is_local": False},
    "openrouter": {"text": True, "structured_output": True, "tool_calling": True, "is_local": False},
    "mistral": {"text": True, "structured_output": True, "tool_calling": True, "is_local": False},
    "ollama": {"text": True, "structured_output": True, "tool_calling": True, "is_local": True},
}


class InferencePolicy(str, Enum):
    """Explicit routing isolation policy between cloud and local providers."""

    CLOUD_ONLY = "cloud_only"
    CLOUD_WITH_LOCAL_FALLBACK = "cloud_with_local_fallback"
    LOCAL_ONLY = "local_only"


class LLMGatewayError(Exception):
    """Base error raised by LLMGateway."""


class LLMGatewayUnavailableError(LLMGatewayError):
    """Raised when LLM mode is disabled or no policy-eligible providers are configured."""


class LLMProviderError(LLMGatewayError):
    """Raised when a single provider call fails."""

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: Optional[int] = None,
        retryable: bool = True,
        billing_blocked: bool = False,
    ) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.billing_blocked = billing_blocked


class LLMSchemaError(LLMGatewayError):
    """Raised when LLM output fails Pydantic validation even after repair."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized text response and unmasked routing telemetry from LLMGateway."""

    text: str
    provider: str
    model: str
    cached: bool = False
    fallback_used: bool = False
    attempted_providers: Tuple[str, ...] = ()
    fallback_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class LLMChatResult:
    """LangChain AIMessage execution result with tool-calls and routing telemetry."""

    message: AIMessage
    text: str
    tool_calls: List[Dict[str, Any]]
    provider: str
    model: str
    fallback_used: bool = False
    attempted_providers: Tuple[str, ...] = ()
    fallback_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    cached: bool = False


@dataclass(frozen=True)
class LLMEmbeddingResult:
    """Normalized dense embedding batch result with provider provenance."""

    vectors: List[List[float]]
    provider: str
    model: str
    dimensions: int
    fallback_used: bool = False
    attempted_providers: Tuple[str, ...] = ()
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class ProviderCapabilityRecord:
    """Recorded provider capability, policy availability, and health status."""

    provider: str
    model: str
    configured: bool
    is_local: bool
    status: str  # ready | billing_blocked | unavailable | unconfigured | policy_excluded
    supports_text: bool
    supports_structured_output: bool
    supports_tool_calling: bool
    billing_code: Optional[str] = None
    last_error: Optional[str] = None


def normalize_lc_message_content(content: Any) -> str:
    """
    Normalize LangChain message content cleanly across string and block-list payloads.

    For example, Gemini 3.5 Flash Lite returns `[{'type': 'text', 'text': '...', 'extras': ...}]`.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text") is not None:
                parts.append(str(item["text"]))
        return "".join(parts).strip()
    return str(content).strip()


def extract_json_payload(raw_text: str) -> str:
    """Extract JSON object or array text from markdown fences or surrounding prose."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if cleaned.startswith("{") or cleaned.startswith("["):
        candidate = cleaned
    else:
        obj_start = cleaned.find("{")
        arr_start = cleaned.find("[")
        starts = [idx for idx in (obj_start, arr_start) if idx != -1]
        if not starts:
            return cleaned
        start = min(starts)
        open_ch = cleaned[start]
        close_ch = "}" if open_ch == "{" else "]"
        end = cleaned.rfind(close_ch)
        candidate = cleaned[start : end + 1] if end > start else cleaned[start:]

    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    return candidate.strip()


def _resolve_ollama_endpoint(base_url: str) -> str:
    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped
    if stripped.endswith("/v1"):
        return f"{stripped}/chat/completions"
    return f"{stripped}/v1/chat/completions"


def _resolve_ollama_base_root(base_url: str) -> str:
    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/v1/chat/completions"):
        return stripped[: -len("/v1/chat/completions")]
    if stripped.endswith("/chat/completions"):
        return stripped[: -len("/chat/completions")]
    if stripped.endswith("/v1"):
        return stripped[: -len("/v1")]
    return stripped


def _extract_status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None and isinstance(getattr(resp, "status_code", None), int):
        return resp.status_code
    match = re.search(r"\b(400|401|402|403|404|408|422|429|500|502|503|504)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def _extract_usage_dict(message: Any) -> Optional[Dict[str, Any]]:
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        return dict(usage)
    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict) and token_usage:
            return dict(token_usage)
    return None


_BILLING_BLOCKED_LOCK = threading.Lock()
_BILLING_BLOCKED_KEYS: Dict[tuple[str, str], Dict[str, Any]] = {}


class LLMGateway:
    """
    Shared Multi-LLM gateway exposing LangChain chat models, ChatPromptTemplate
    message building, structured output parsing, tool binding, failover,
    InferencePolicy isolation, and provider capability telemetry.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        http_client: Optional[httpx.Client] = None,
        timeout_seconds: float = 25.0,
        max_cache_size: int = 256,
        chat_model_factory: Optional[
            Callable[[str, str, Optional[float], int], BaseChatModel]
        ] = None,
    ) -> None:
        self.settings = settings or default_settings
        self.timeout_seconds = timeout_seconds
        self.max_cache_size = max(1, max_cache_size)
        self._custom_http_client = http_client is not None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)
        self._local_client = http_client or httpx.Client(timeout=timeout_seconds, trust_env=False, follow_redirects=False)
        self._chat_model_factory = chat_model_factory
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()
        self._provider_runtime_state: Dict[str, Dict[str, Any]] = {}
        self._telemetry = ContextVar(f"llm_telemetry_{id(self)}", default=None)
        self._telemetry_history = ContextVar(f"llm_history_{id(self)}", default=())

    @property
    def last_telemetry(self):
        return deepcopy(self._telemetry.get())

    @last_telemetry.setter
    def last_telemetry(self, value):
        clean = safe_diagnostic(deepcopy(value), configured_secrets(self.settings))
        self._telemetry.set(clean)
        if clean:
            self._telemetry_history.set((*self._telemetry_history.get(), {**clean, "event_id": str(uuid4())})[-50:])

    @property
    def telemetry_history(self):
        return deepcopy(list(self._telemetry_history.get()))

    def close(self) -> None:
        """Close internally managed httpx.Client resources."""
        if not self._custom_http_client:
            self._client.close()
            self._local_client.close()

    def clear_cache(self) -> None:
        """Clear the in-memory prompt/schema response cache."""
        with self._lock:
            self._cache.clear()

    def resolve_policy(self, policy: Optional[InferencePolicy | str] = None) -> InferencePolicy:
        """Resolve effective InferencePolicy from override or settings."""
        if isinstance(policy, InferencePolicy):
            return policy
        raw = policy if policy is not None else getattr(self.settings, "LLM_INFERENCE_POLICY", "cloud_with_local_fallback")
        try:
            return InferencePolicy(str(raw).strip().lower())
        except ValueError as exc:
            raise LLMGatewayUnavailableError(f"Unsupported inference policy: {raw}") from exc

    @staticmethod
    def policy_allows_provider(provider: str, policy: InferencePolicy) -> bool:
        """Return True iff `provider` is permitted under `policy`."""
        is_local = provider == "ollama"
        if policy == InferencePolicy.LOCAL_ONLY:
            return is_local
        if policy == InferencePolicy.CLOUD_ONLY:
            return not is_local
        return True

    def is_provider_configured(self, provider: str) -> bool:
        """Check whether credentials or endpoint configuration exist for a provider."""
        if provider == "gemini":
            return bool(self.settings.GEMINI_API_KEY.strip())
        if provider == "groq":
            return bool(self.settings.GROQ_INFERENCE_TOKEN.strip())
        if provider == "mistral":
            return bool(self.settings.MISTRAL_API_KEY.strip())
        if provider == "openrouter":
            return bool(self.settings.OPENROUTER_API_KEY.strip())
        if provider == "ollama":
            return bool(self.settings.OLLAMA_BASE_URL.strip())
        return False

    def get_provider_chain(
        self,
        profile: str = "default",
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Return configured providers ordered for `profile` and filtered by `policy`."""
        eff_policy = self.resolve_policy(policy)
        self._validate_local_policy(eff_policy)
        explicit_override = provider_chain is not None
        base_chain = tuple(provider_chain) if provider_chain is not None else PROFILE_PROVIDER_CHAINS.get(profile, DEFAULT_PROVIDER_CHAIN)

        configured: List[str] = []
        for provider in base_chain:
            if (
                provider not in configured
                and self.is_provider_configured(provider)
                and self.policy_allows_provider(provider, eff_policy)
                and self.settings.LLM_PROVIDER in {"auto", provider}
            ):
                configured.append(provider)

        if not explicit_override:
            for provider in DEFAULT_PROVIDER_CHAIN:
                if (
                    provider not in configured
                    and self.is_provider_configured(provider)
                    and self.policy_allows_provider(provider, eff_policy)
                    and self.settings.LLM_PROVIDER in {"auto", provider}
                ):
                    configured.append(provider)

            # Move runtime billing-blocked providers (e.g., Mistral 402) out unless explicitly forced
            active = [
                p
                for p in configured
                if self._get_runtime_health(p).get("status") != "billing_blocked"
            ]
            if active:
                configured = active

        return configured

    def is_enabled(
        self,
        profile: str = "default",
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> bool:
        """Return True when LLM_ENABLED is active and >=1 policy-eligible provider is configured."""
        return bool(self.settings.LLM_ENABLED) and len(
            self.get_provider_chain(profile=profile, policy=policy, provider_chain=provider_chain)
        ) > 0

    def _model_for(self, provider: str, profile: str) -> str:
        if provider == "openrouter":
            return self.settings.OPENROUTER_MODEL
        if provider == "ollama":
            return self.settings.OLLAMA_MODEL
        models = DEFAULT_MODELS[provider]
        return models.get(profile, models["default"])

    def _validate_local_policy(self, policy: InferencePolicy) -> None:
        """Do not classify a remote Ollama endpoint/cloud tag as local inference."""
        if policy != InferencePolicy.LOCAL_ONLY or not self.settings.OLLAMA_BASE_URL.strip():
            return
        url = urlsplit(self.settings.OLLAMA_BASE_URL.strip())
        if (url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                or url.username or url.password or url.query or url.fragment):
            raise LLMGatewayUnavailableError("local_only requires a loopback Ollama URL without credentials, query or fragment")
        if "cloud" in self.settings.OLLAMA_MODEL.casefold():
            raise LLMGatewayUnavailableError("local_only forbids Ollama cloud model tags")

    def _provider_key_digest(self, provider: str) -> str:
        raw = {
            "gemini": self.settings.GEMINI_API_KEY,
            "groq": self.settings.GROQ_INFERENCE_TOKEN,
            "mistral": self.settings.MISTRAL_API_KEY,
            "openrouter": self.settings.OPENROUTER_API_KEY,
            "ollama": self.settings.OLLAMA_BASE_URL,
        }.get(provider, "")
        return hashlib.sha256(raw.strip().encode("utf-8")).hexdigest()[:16]

    def _get_runtime_health(self, provider: str) -> Dict[str, Any]:
        local = self._provider_runtime_state.get(provider)
        if local:
            return local
        if not self._custom_http_client and self._chat_model_factory is None:
            with _BILLING_BLOCKED_LOCK:
                cached = _BILLING_BLOCKED_KEYS.get((provider, self._provider_key_digest(provider)))
                if cached:
                    return cached
        return {}

    def _record_provider_health(
        self,
        provider: str,
        status: str,
        *,
        billing_code: Optional[str] = None,
        last_error: Optional[str] = None,
    ) -> None:
        entry = {
            "status": status,
            "billing_code": billing_code,
            "last_error": safe_diagnostic(last_error, configured_secrets(self.settings)),
        }
        with self._lock:
            self._provider_runtime_state[provider] = entry
        if not self._custom_http_client and self._chat_model_factory is None:
            key = (provider, self._provider_key_digest(provider))
            with _BILLING_BLOCKED_LOCK:
                if status == "billing_blocked":
                    _BILLING_BLOCKED_KEYS[key] = entry
                else:
                    _BILLING_BLOCKED_KEYS.pop(key, None)

    def list_provider_capabilities(
        self,
        profile: str = "default",
        policy: Optional[InferencePolicy | str] = None,
    ) -> List[ProviderCapabilityRecord]:
        """Return live-updated capability and policy status records across all providers."""
        eff_policy = self.resolve_policy(policy)
        records: List[ProviderCapabilityRecord] = []
        for provider in DEFAULT_PROVIDER_CHAIN:
            caps = PROVIDER_BASE_CAPABILITIES[provider]
            configured = self.is_provider_configured(provider)
            allowed = self.policy_allows_provider(provider, eff_policy) and self.settings.LLM_PROVIDER in {"auto", provider}
            runtime = self._get_runtime_health(provider)

            if not configured:
                status = "unconfigured"
            elif not allowed:
                status = "policy_excluded"
            else:
                status = runtime.get("status", "ready")

            records.append(
                ProviderCapabilityRecord(
                    provider=provider,
                    model=self._model_for(provider, profile),
                    configured=configured,
                    is_local=caps["is_local"],
                    status=status,
                    supports_text=caps["text"],
                    supports_structured_output=caps["structured_output"],
                    supports_tool_calling=caps["tool_calling"],
                    billing_code=runtime.get("billing_code"),
                    last_error=runtime.get("last_error"),
                )
            )
        return records

    @staticmethod
    def build_prompt_messages(system_prompt: str, user_prompt: str) -> List[BaseMessage]:
        """Compose chat messages via LangChain ChatPromptTemplate safely escaping user braces."""
        template = ChatPromptTemplate.from_messages(
            [
                ("system", "{system_prompt}"),
                ("human", "{user_prompt}"),
            ]
        )
        return template.format_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    def get_chat_model(
        self,
        provider: str,
        profile: str = "default",
        temperature: Optional[float] = 0.2,
        max_tokens: int = 2048,
        policy: Optional[InferencePolicy | str] = None,
    ) -> BaseChatModel:
        """
        Instantiate the configured LangChain BaseChatModel for `provider`, enforcing
        `InferencePolicy` so `local_only` never creates a cloud adapter.
        """
        eff_policy = self.resolve_policy(policy)
        if self.settings.LLM_PROVIDER not in {"auto", provider}:
            raise LLMGatewayUnavailableError("Provider excluded by configured LLM_PROVIDER")
        if not self.policy_allows_provider(provider, eff_policy):
            raise LLMGatewayUnavailableError(
                f"InferencePolicy '{eff_policy.value}' forbids provider '{provider}'."
            )
        self._validate_local_policy(eff_policy)
        if not self.is_provider_configured(provider):
            raise LLMGatewayUnavailableError(f"Provider '{provider}' is not configured.")

        model = self._model_for(provider, profile)
        if self._chat_model_factory is not None:
            return self._chat_model_factory(provider, model, temperature, max_tokens)

        if provider == "gemini":
            kwargs: Dict[str, Any] = {
                "model": model,
                "google_api_key": self.settings.GEMINI_API_KEY.strip(),
                "max_output_tokens": max_tokens,
                "timeout": self.timeout_seconds,
                "max_retries": 0,
            }
            # gemini-3.5-flash-lite ignores custom temperature and warns if provided
            if temperature is not None and "gemini-3.5-flash-lite" not in model:
                kwargs["temperature"] = temperature
            return ChatGoogleGenerativeAI(**kwargs)

        if provider == "groq":
            return ChatGroq(
                model_name=model,
                groq_api_key=self.settings.GROQ_INFERENCE_TOKEN.strip(),
                temperature=0.2 if temperature is None else temperature,
                max_tokens=max_tokens,
                request_timeout=self.timeout_seconds,
                max_retries=0,
            )

        if provider == "mistral":
            return ChatMistralAI(
                model=model,
                mistral_api_key=self.settings.MISTRAL_API_KEY.strip(),
                temperature=0.2 if temperature is None else temperature,
                max_tokens=max_tokens,
                timeout=int(max(1, round(self.timeout_seconds))),
                max_retries=0,
            )

        if provider == "openrouter":
            return ChatOpenAI(
                model=model,
                openai_api_key=self.settings.OPENROUTER_API_KEY.strip(),
                openai_api_base="https://openrouter.ai/api/v1",
                temperature=0.2 if temperature is None else temperature,
                max_tokens=max_tokens,
                request_timeout=self.timeout_seconds,
                max_retries=0,
                default_headers={
                    "HTTP-Referer": "https://eduvance.local",
                    "X-Title": "Eduvance AI",
                },
            )

        if provider == "ollama":
            return ChatOllama(
                model=model,
                base_url=_resolve_ollama_base_root(self.settings.OLLAMA_BASE_URL),
                temperature=0.2 if temperature is None else temperature,
                num_predict=max_tokens,
                num_ctx=self.settings.OLLAMA_NUM_CTX,
                keep_alive=self.settings.OLLAMA_KEEP_ALIVE,
                client_kwargs={"timeout": self.timeout_seconds, "trust_env": False, "follow_redirects": False},
            )

        raise LLMProviderError(provider, "Unsupported provider", retryable=False)

    def _classify_provider_exception(self, provider: str, exc: Exception) -> LLMProviderError:
        if isinstance(exc, LLMProviderError):
            return LLMProviderError(provider, safe_diagnostic(str(exc), configured_secrets(self.settings)),
                                    status_code=exc.status_code, retryable=exc.retryable, billing_blocked=exc.billing_blocked)
        status = _extract_status_code(exc)
        err_text = str(exc)
        is_billing_402 = status == 402 or "billing_no_api_budget_configured" in err_text or "2314" in err_text
        if is_billing_402:
            status = 402
            self._record_provider_health(
                provider,
                "billing_blocked",
                billing_code="billing_no_api_budget_configured (HTTP 402)",
                last_error="HTTP 402 billing/subscription required",
            )
            return LLMProviderError(
                provider,
                "HTTP 402 billing/subscription required (billing_no_api_budget_configured)",
                status_code=402,
                retryable=True,
                billing_blocked=True,
            )
        self._record_provider_health(provider, "unavailable", last_error=f"{type(exc).__name__}: {err_text[:180]}")
        retryable = status in FAILOVER_STATUS_CODES or status is None
        msg = f"HTTP {status}" if status is not None else type(exc).__name__
        return LLMProviderError(provider, msg, status_code=status, retryable=retryable)

    def _record_telemetry(
        self,
        *,
        provider: str,
        model: str,
        attempted_providers: Tuple[str, ...],
        fallback_reason: Optional[str],
        cached: bool,
        usage: Optional[Dict[str, Any]],
    ) -> None:
        self.last_telemetry = {
            "provider": provider,
            "model": model,
            "attempted_providers": list(attempted_providers),
            "fallback_used": len(attempted_providers) > 1,
            "fallback_reason": fallback_reason,
            "cached": cached,
            "usage": usage,
        }

    def _finalize_structured_success(
        self,
        *,
        provider: str,
        model_name: str,
        attempted: Sequence[str],
        errors: Sequence[str],
        use_cache: bool,
        cache_key: str,
        model_obj: T,
        usage: Optional[Dict[str, Any]] = None,
    ) -> T:
        self._record_provider_health(provider, "ready")
        self._record_telemetry(
            provider=provider,
            model=model_name,
            attempted_providers=tuple(attempted),
            fallback_reason="; ".join(errors) if errors else None,
            cached=False,
            usage=usage,
        )
        if use_cache:
            self._cache_set(cache_key, (model_obj.model_copy(deep=True), self.last_telemetry))
        return model_obj

    @staticmethod
    def _build_cache_key(
        profile: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        temperature: float,
        policy: InferencePolicy,
    ) -> str:
        digest = hashlib.sha256(
            json.dumps(
                {
                    "profile": profile,
                    "policy": policy.value,
                    "system": system_prompt,
                    "user": user_prompt,
                    "schema": schema_name,
                    "temperature": round(temperature, 3),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        return digest

    def _cache_get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._cache:
                return None
            self._cache.move_to_end(key)
            return self._cache[key]

    def _cache_set(self, key: str, value: Any) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)

    # ------------------------------------------------------------------
    # Legacy MockTransport HTTP path (retained for injected httpx.Client)
    # ------------------------------------------------------------------

    def _call_provider_http(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        try:
            if provider == "gemini":
                return self._call_gemini_http(
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
            return self._call_openai_compatible_http(
                provider=provider,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        except LLMProviderError as exc:
            if exc.billing_blocked or exc.status_code == 402:
                self._record_provider_health(
                    provider,
                    "billing_blocked",
                    billing_code="billing_no_api_budget_configured (HTTP 402)",
                    last_error=str(exc),
                )
            raise
        except httpx.TimeoutException as exc:
            raise LLMProviderError(provider, "Request timed out", retryable=True) from None
        except httpx.RequestError as exc:
            raise LLMProviderError(provider, "Transport error", retryable=True) from None

    def _call_gemini_http(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": self.settings.GEMINI_API_KEY.strip(),
            "Content-Type": "application/json",
        }
        gen_config: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        resp = self._client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise LLMProviderError(
                "gemini",
                f"HTTP {resp.status_code}",
                status_code=resp.status_code,
                retryable=resp.status_code in FAILOVER_STATUS_CODES,
                billing_blocked=resp.status_code == 402,
            )
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError("gemini", "Empty candidates list returned", retryable=True)
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts).strip()
        if not text:
            raise LLMProviderError("gemini", "Empty text response returned", retryable=True)
        return text

    def _call_openai_compatible_http(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.settings.GROQ_INFERENCE_TOKEN.strip()}"
        elif provider == "mistral":
            url = "https://api.mistral.ai/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.settings.MISTRAL_API_KEY.strip()}"
        elif provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.settings.OPENROUTER_API_KEY.strip()}"
            headers["HTTP-Referer"] = "https://eduvance.local"
            headers["X-Title"] = "Eduvance AI"
        elif provider == "ollama":
            url = _resolve_ollama_endpoint(self.settings.OLLAMA_BASE_URL)
        else:
            raise LLMProviderError(provider, "Unsupported provider", retryable=False)

        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        client = self._local_client if provider == "ollama" else self._client
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code == 400 and json_mode:
            payload.pop("response_format", None)
            resp = client.post(url, headers=headers, json=payload)

        if resp.status_code >= 400:
            raise LLMProviderError(
                provider,
                f"HTTP {resp.status_code}",
                status_code=resp.status_code,
                retryable=resp.status_code in FAILOVER_STATUS_CODES,
                billing_blocked=resp.status_code == 402,
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(provider, "Empty choices returned", retryable=True)
        content = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not content:
            raise LLMProviderError(provider, "Empty message content returned", retryable=True)
        return content

    # ------------------------------------------------------------------
    # Primary LangChain Invocation Paths
    # ------------------------------------------------------------------

    def invoke_messages(
        self,
        messages: Sequence[BaseMessage],
        *,
        profile: str = "fast_chat",
        temperature: Optional[float] = 0.2,
        max_tokens: int = 2048,
        tools: Optional[Sequence[Any]] = None,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> LLMChatResult:
        """
        Invoke the policy-filtered LangChain provider chain with BaseMessage inputs
        and optional registered LangChain `@tool` bindings.
        """
        eff_policy = self.resolve_policy(policy)
        chain = self.get_provider_chain(profile=profile, policy=eff_policy, provider_chain=provider_chain)
        if not self.settings.LLM_ENABLED or not chain:
            raise LLMGatewayUnavailableError(
                f"LLM mode is disabled or no providers match policy '{eff_policy.value}'."
            )

        attempted: List[str] = []
        errors: List[str] = []

        for provider in chain:
            attempted.append(provider)
            model_name = self._model_for(provider, profile)
            try:
                chat_model = self.get_chat_model(
                    provider=provider,
                    profile=profile,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    policy=eff_policy,
                )
                runnable: Any = chat_model.bind_tools(list(tools)) if tools else chat_model
                for empty_attempt in range(2):
                    raw_result = runnable.invoke(list(messages))
                    ai_msg = raw_result if isinstance(raw_result, AIMessage) else AIMessage(content=normalize_lc_message_content(raw_result))
                    text = normalize_lc_message_content(ai_msg.content)
                    tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])
                    if text or tool_calls:
                        break
                    metadata = ai_msg.response_metadata or {}
                    finish = metadata.get("finish_reason")
                    usage_raw = _extract_usage_dict(ai_msg) or {}
                    safe_usage = {k: v for k, v in usage_raw.items()
                                  if k in {"input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens"}
                                  and isinstance(v, (int, float)) and not isinstance(v, bool)}
                    self._record_telemetry(provider=provider, model=model_name,
                        attempted_providers=tuple(attempted), fallback_reason="Empty model response",
                        cached=False, usage={**safe_usage, "empty_response": True,
                            "attempt": empty_attempt + 1,
                            "finish_reason": finish if finish in {"stop", "length", "tool_calls", "content_filter"} else "unknown"})
                    if empty_attempt == 1:
                        raise LLMProviderError(provider, "Empty LangChain message returned after one retry", retryable=True)

                usage = _extract_usage_dict(ai_msg)
                self._record_provider_health(provider, "ready")
                fallback_reason = "; ".join(errors) if errors else None
                attempted_tuple = tuple(attempted)
                self._record_telemetry(
                    provider=provider,
                    model=model_name,
                    attempted_providers=attempted_tuple,
                    fallback_reason=fallback_reason,
                    cached=False,
                    usage=usage,
                )
                return LLMChatResult(
                    message=ai_msg,
                    text=text,
                    tool_calls=tool_calls,
                    provider=provider,
                    model=model_name,
                    fallback_used=len(attempted_tuple) > 1,
                    attempted_providers=attempted_tuple,
                    fallback_reason=fallback_reason,
                    usage=usage,
                    cached=False,
                )
            except Exception as exc:
                classified = self._classify_provider_exception(provider, exc)
                logger.warning("LangChain provider failover triggered: %s", classified)
                errors.append(str(classified))

        raise LLMGatewayError(f"All LLM providers failed for profile '{profile}': {'; '.join(errors)}")

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        profile: str = "fast_chat",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        use_cache: bool = True,
        json_mode: bool = False,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> LLMResponse:
        """
        Generate a text response using the ordered provider chain for `profile`.
        Uses LangChain ChatPromptTemplate + BaseChatModel unless a custom httpx.Client
        transport is injected for offline unit mocking.
        """
        eff_policy = self.resolve_policy(policy)
        if not self.is_enabled(profile=profile, policy=eff_policy, provider_chain=provider_chain):
            raise LLMGatewayUnavailableError(
                f"LLM mode is disabled or no providers match policy '{eff_policy.value}'."
            )

        cache_key = self._build_cache_key(profile, system_prompt, user_prompt, "text", temperature, eff_policy)
        cache_key += repr([(p, self._model_for(p, profile)) for p in self.get_provider_chain(profile, eff_policy, provider_chain)])
        if use_cache:
            cached_resp = self._cache_get(cache_key)
            if isinstance(cached_resp, LLMResponse):
                self._record_telemetry(
                    provider=cached_resp.provider,
                    model=cached_resp.model,
                    attempted_providers=cached_resp.attempted_providers,
                    fallback_reason=cached_resp.fallback_reason,
                    cached=True,
                    usage=cached_resp.usage,
                )
                return LLMResponse(
                    text=cached_resp.text,
                    provider=cached_resp.provider,
                    model=cached_resp.model,
                    cached=True,
                    fallback_used=cached_resp.fallback_used,
                    attempted_providers=cached_resp.attempted_providers,
                    fallback_reason=cached_resp.fallback_reason,
                    usage=cached_resp.usage,
                )

        if not self._custom_http_client and not json_mode:
            lc_messages = self.build_prompt_messages(system_prompt, user_prompt)
            lc_res = self.invoke_messages(
                lc_messages,
                profile=profile,
                temperature=temperature,
                max_tokens=max_tokens,
                policy=eff_policy,
                provider_chain=provider_chain,
            )
            response = LLMResponse(
                text=lc_res.text,
                provider=lc_res.provider,
                model=lc_res.model,
                cached=False,
                fallback_used=lc_res.fallback_used,
                attempted_providers=lc_res.attempted_providers,
                fallback_reason=lc_res.fallback_reason,
                usage=lc_res.usage,
            )
            if use_cache:
                self._cache_set(cache_key, response)
            return response

        errors: List[str] = []
        attempted: List[str] = []
        for provider in self.get_provider_chain(profile=profile, policy=eff_policy, provider_chain=provider_chain):
            attempted.append(provider)
            model = self._model_for(provider, profile)
            try:
                text = self._call_provider_http(
                    provider=provider,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                self._record_provider_health(provider, "ready")
                attempted_tuple = tuple(attempted)
                fallback_reason = "; ".join(errors) if errors else None
                response = LLMResponse(
                    text=text,
                    provider=provider,
                    model=model,
                    cached=False,
                    fallback_used=len(attempted_tuple) > 1,
                    attempted_providers=attempted_tuple,
                    fallback_reason=fallback_reason,
                )
                self._record_telemetry(
                    provider=provider,
                    model=model,
                    attempted_providers=attempted_tuple,
                    fallback_reason=fallback_reason,
                    cached=False,
                    usage=None,
                )
                if use_cache:
                    self._cache_set(cache_key, response)
                return response
            except LLMProviderError as exc:
                logger.warning("LLM provider failover triggered: %s", exc)
                errors.append(str(exc))

        raise LLMGatewayError(f"All LLM providers failed for profile '{profile}': {'; '.join(errors)}")

    def generate_vision_text(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        profile: str = "vision_ocr",
        temperature: float = 0.1,
        max_tokens: int = 3072,
        use_cache: bool = True,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> LLMResponse:
        """Analyze an image/PDF page render using multimodal LangChain providers with failover."""
        eff_policy = self.resolve_policy(policy)
        if not self.is_enabled(profile=profile, policy=eff_policy, provider_chain=provider_chain):
            raise LLMGatewayUnavailableError(
                f"LLM mode is disabled or no providers match policy '{eff_policy.value}'."
            )
        img_digest = hashlib.sha256(image_bytes).hexdigest()
        cache_key = self._build_cache_key(profile, system_prompt, f"{user_prompt}:{mime_type}:{img_digest}", "vision", temperature, eff_policy)
        cache_key += repr([(p, self._model_for(p, profile)) for p in self.get_provider_chain(profile, eff_policy, provider_chain)])
        if use_cache:
            cached_resp = self._cache_get(cache_key)
            if isinstance(cached_resp, LLMResponse):
                self._record_telemetry(
                    provider=cached_resp.provider, model=cached_resp.model,
                    attempted_providers=cached_resp.attempted_providers,
                    fallback_reason=cached_resp.fallback_reason, cached=True, usage=cached_resp.usage,
                )
                return LLMResponse(
                    text=cached_resp.text, provider=cached_resp.provider, model=cached_resp.model,
                    cached=True, fallback_used=cached_resp.fallback_used,
                    attempted_providers=cached_resp.attempted_providers,
                    fallback_reason=cached_resp.fallback_reason, usage=cached_resp.usage,
                )

        b64 = base64.b64encode(image_bytes).decode("ascii")
        if not self._custom_http_client:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=[
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ]),
            ]
            lc_res = self.invoke_messages(
                messages, profile=profile, temperature=temperature,
                max_tokens=max_tokens, policy=eff_policy, provider_chain=provider_chain,
            )
            response = LLMResponse(
                text=lc_res.text, provider=lc_res.provider, model=lc_res.model, cached=False,
                fallback_used=lc_res.fallback_used, attempted_providers=lc_res.attempted_providers,
                fallback_reason=lc_res.fallback_reason, usage=lc_res.usage,
            )
            if use_cache:
                self._cache_set(cache_key, response)
            return response

        errors: List[str] = []
        attempted: List[str] = []
        for provider in self.get_provider_chain(profile=profile, policy=eff_policy, provider_chain=provider_chain):
            attempted.append(provider)
            model = self._model_for(provider, profile)
            try:
                text = self._call_vision_http(
                    provider=provider, model=model, system_prompt=system_prompt,
                    user_prompt=user_prompt, b64_image=b64, mime_type=mime_type,
                    temperature=temperature, max_tokens=max_tokens,
                )
                self._record_provider_health(provider, "ready")
                attempted_tuple = tuple(attempted)
                fallback_reason = "; ".join(errors) if errors else None
                response = LLMResponse(
                    text=text, provider=provider, model=model, cached=False,
                    fallback_used=len(attempted_tuple) > 1,
                    attempted_providers=attempted_tuple, fallback_reason=fallback_reason,
                )
                self._record_telemetry(
                    provider=provider, model=model, attempted_providers=attempted_tuple,
                    fallback_reason=fallback_reason, cached=False, usage=None,
                )
                if use_cache:
                    self._cache_set(cache_key, response)
                return response
            except Exception as exc:
                classified = self._classify_provider_exception(provider, exc)
                errors.append(str(classified))
        raise LLMGatewayError(f"All vision providers failed for profile '{profile}': {'; '.join(errors)}")

    def _call_vision_http(
        self,
        *,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        b64_image: str,
        mime_type: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            headers = {"Content-Type": "application/json", "x-goog-api-key": self.settings.GEMINI_API_KEY.strip()}
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [
                    {"text": user_prompt},
                    {"inline_data": {"mime_type": mime_type, "data": b64_image}},
                ]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            }
            resp = self._client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise self._classify_http_status("gemini", resp.status_code)
            parts = ((resp.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            if not text:
                raise LLMProviderError("gemini", "Empty vision response", retryable=True)
            return text

        headers = {"Content-Type": "application/json"}
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.settings.GROQ_INFERENCE_TOKEN.strip()}"
        elif provider == "mistral":
            url = "https://api.mistral.ai/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.settings.MISTRAL_API_KEY.strip()}"
        elif provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers["Authorization"] = f"Bearer {self.settings.OPENROUTER_API_KEY.strip()}"
            headers["HTTP-Referer"] = "https://eduvance.local"
            headers["X-Title"] = "Eduvance AI"
        elif provider == "ollama":
            url = _resolve_ollama_endpoint(self.settings.OLLAMA_BASE_URL)
        else:
            raise LLMProviderError(provider, "Unsupported vision provider", retryable=False)

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}},
                ]},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        client = self._local_client if provider == "ollama" else self._client
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise self._classify_http_status(provider, resp.status_code)
        content = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if not content:
            raise LLMProviderError(provider, "Empty vision response", retryable=True)
        return content

    def get_embedding_provider_chain(
        self,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> List[str]:
        eff_policy = self.resolve_policy(policy)
        self._validate_local_policy(eff_policy)
        base = tuple(provider_chain) if provider_chain is not None else EMBEDDING_PROVIDER_CHAIN
        configured: List[str] = []
        for provider in base:
            if (
                provider in DEFAULT_EMBEDDING_MODELS
                and provider not in configured
                and self.is_provider_configured(provider)
                and self.policy_allows_provider(provider, eff_policy)
                and self.settings.LLM_PROVIDER in {"auto", provider}
            ):
                configured.append(provider)
        active = [p for p in configured if self._provider_runtime_state.get(p, {}).get("status") != "billing_blocked"]
        return active or configured

    def is_embeddings_enabled(
        self,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> bool:
        return bool(self.settings.LLM_ENABLED) and len(
            self.get_embedding_provider_chain(policy=policy, provider_chain=provider_chain)
        ) > 0

    def generate_embeddings(
        self,
        texts: Sequence[str],
        *,
        dimensions: int = 768,
        task_type: str = "RETRIEVAL_DOCUMENT",
        model_override: Optional[Dict[str, str]] = None,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> LLMEmbeddingResult:
        """Generate normalized dense float vectors using free embedding APIs with failover."""
        eff_policy = self.resolve_policy(policy)
        chain = self.get_embedding_provider_chain(policy=eff_policy, provider_chain=provider_chain)
        if not self.settings.LLM_ENABLED or not chain:
            raise LLMGatewayUnavailableError("No embedding providers available under current settings/policy.")
        cleaned = [str(t or "").strip() or " " for t in texts]
        if not cleaned:
            provider = chain[0]
            return LLMEmbeddingResult(vectors=[], provider=provider, model=DEFAULT_EMBEDDING_MODELS[provider], dimensions=dimensions)

        attempted: List[str] = []
        errors: List[str] = []
        for provider in chain:
            attempted.append(provider)
            model = (model_override or {}).get(provider) or DEFAULT_EMBEDDING_MODELS[provider]
            try:
                vectors = self._call_embedding_http(
                    provider=provider, model=model, texts=cleaned,
                    dimensions=dimensions, task_type=task_type,
                )
                self._record_provider_health(provider, "ready")
                return LLMEmbeddingResult(
                    vectors=vectors, provider=provider, model=model, dimensions=dimensions,
                    fallback_used=len(attempted) > 1, attempted_providers=tuple(attempted),
                    fallback_reason="; ".join(errors) if errors else None,
                )
            except Exception as exc:
                classified = self._classify_provider_exception(provider, exc)
                logger.warning("Embedding provider failover triggered: %s", classified)
                errors.append(str(classified))
        raise LLMGatewayError(f"All embedding providers failed: {'; '.join(errors)}")

    def _classify_http_status(self, provider: str, status_code: int) -> LLMProviderError:
        if status_code == 402:
            self._record_provider_health(provider, "billing_blocked", billing_code="HTTP 402")
            return LLMProviderError(provider, "HTTP 402 billing required", status_code=402, retryable=True, billing_blocked=True)
        return LLMProviderError(provider, f"HTTP {status_code}", status_code=status_code, retryable=status_code in FAILOVER_STATUS_CODES)

    def _call_embedding_http(
        self,
        *,
        provider: str,
        model: str,
        texts: Sequence[str],
        dimensions: int,
        task_type: str,
    ) -> List[List[float]]:
        import math

        def _normalize(vec: Sequence[float]) -> List[float]:
            sliced = [float(x) for x in vec[:dimensions]]
            if len(sliced) < dimensions:
                sliced.extend([0.0] * (dimensions - len(sliced)))
            norm = math.sqrt(sum(v * v for v in sliced))
            return [v / norm for v in sliced] if norm > 1e-12 else sliced

        vectors: List[List[float]] = []
        batch_size = 16
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            if provider == "gemini":
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
                headers = {"Content-Type": "application/json", "x-goog-api-key": self.settings.GEMINI_API_KEY.strip()}
                requests_payload = [
                    {
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": text[:6000]}]},
                        "taskType": task_type,
                        "outputDimensionality": dimensions,
                    }
                    for text in batch
                ]
                resp = self._client.post(url, headers=headers, json={"requests": requests_payload})
                if resp.status_code >= 400:
                    raise self._classify_http_status("gemini", resp.status_code)
                items = resp.json().get("embeddings") or []
                if len(items) != len(batch):
                    raise LLMProviderError("gemini", "Mismatched batch embedding count", retryable=True)
                for item in items:
                    vals = item.get("values") or []
                    if not vals:
                        raise LLMProviderError("gemini", "Empty embedding vector", retryable=True)
                    vectors.append(_normalize(vals))
            else:
                headers = {"Content-Type": "application/json"}
                if provider == "openrouter":
                    url = "https://openrouter.ai/api/v1/embeddings"
                    headers["Authorization"] = f"Bearer {self.settings.OPENROUTER_API_KEY.strip()}"
                    headers["HTTP-Referer"] = "https://eduvance.local"
                    headers["X-Title"] = "Eduvance AI"
                elif provider == "mistral":
                    url = "https://api.mistral.ai/v1/embeddings"
                    headers["Authorization"] = f"Bearer {self.settings.MISTRAL_API_KEY.strip()}"
                elif provider == "ollama":
                    root = _resolve_ollama_endpoint(self.settings.OLLAMA_BASE_URL)
                    url = root.rsplit("/chat/completions", 1)[0] + "/embeddings"
                else:
                    raise LLMProviderError(provider, "Unsupported embedding provider", retryable=False)

                payload: Dict[str, Any] = {"model": model, "input": [t[:6000] for t in batch]}
                if provider == "openrouter":
                    payload["dimensions"] = dimensions
                client = self._local_client if provider == "ollama" else self._client
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 400 and "dimensions" in payload:
                    payload.pop("dimensions", None)
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise self._classify_http_status(provider, resp.status_code)
                data = sorted(resp.json().get("data") or [], key=lambda d: int(d.get("index", 0)))
                if len(data) != len(batch):
                    raise LLMProviderError(provider, "Mismatched embedding output count", retryable=True)
                for item in data:
                    vals = item.get("embedding") or []
                    if not vals:
                        raise LLMProviderError(provider, "Empty embedding vector", retryable=True)
                    vectors.append(_normalize(vals))
        return vectors

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
        profile: str = "structured_json",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        use_cache: bool = True,
        max_repair_attempts: int = 1,
        validator: Optional[Callable[[T], T]] = None,
        policy: Optional[InferencePolicy | str] = None,
        provider_chain: Optional[Sequence[str]] = None,
    ) -> T:
        """
        Generate and validate a strict Pydantic v2 output model `schema`.
        Uses LangChain `with_structured_output(schema, include_raw=True)` with JSON-repair
        and cross-provider failover when using BaseChatModel adapters.
        """
        eff_policy = self.resolve_policy(policy)
        chain = self.get_provider_chain(profile=profile, policy=eff_policy, provider_chain=provider_chain)
        if not self.settings.LLM_ENABLED or not chain:
            raise LLMGatewayUnavailableError(
                f"LLM mode is disabled or no providers match policy '{eff_policy.value}'."
            )

        cache_key = self._build_cache_key(profile, system_prompt, user_prompt, schema.__name__, temperature, eff_policy)
        cache_key += repr([(p, self._model_for(p, profile)) for p in chain])
        if use_cache:
            cached_obj = self._cache_get(cache_key)
            if isinstance(cached_obj, tuple) and isinstance(cached_obj[0], schema):
                self.last_telemetry = {**cached_obj[1], "cached": True, "usage": {}}
                return cached_obj[0].model_copy(deep=True)

        if not self._custom_http_client:
            return self._generate_structured_langchain(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema=schema,
                profile=profile,
                temperature=temperature,
                max_tokens=max_tokens,
                use_cache=use_cache,
                cache_key=cache_key,
                max_repair_attempts=max_repair_attempts,
                validator=validator,
                policy=eff_policy,
                chain=chain,
            )

        schema_instruction = (
            f"{system_prompt}\n\n"
            f"Return ONLY valid JSON matching schema '{schema.__name__}':\n"
            f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
        )

        errors: List[str] = []
        attempted: List[str] = []
        for provider in chain:
            attempted.append(provider)
            model = self._model_for(provider, profile)
            try:
                raw_output = self._call_provider_http(
                    provider=provider,
                    model=model,
                    system_prompt=schema_instruction,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=True,
                )
            except LLMProviderError as exc:
                logger.warning("LLM provider failover on structured request: %s", exc)
                errors.append(str(exc))
                continue

            parsed_model, validation_err = self._try_validate(raw_output, schema, validator)
            if parsed_model is not None:
                return self._finalize_structured_success(
                    provider=provider,
                    model_name=model,
                    attempted=attempted,
                    errors=errors,
                    use_cache=use_cache,
                    cache_key=cache_key,
                    model_obj=parsed_model,
                )

            current_raw = raw_output
            current_err = validation_err
            for _ in range(max_repair_attempts):
                repair_prompt = (
                    f"Original task and source evidence:\n{user_prompt}\n\n"
                    "Your previous JSON output failed validation.\n"
                    f"Validation error: {current_err}\n"
                    f"Original output:\n{current_raw[:3000]}\n\n"
                    "Return ONLY a corrected, strictly valid JSON object matching the schema."
                )
                try:
                    current_raw = self._call_provider_http(
                        provider=provider,
                        model=model,
                        system_prompt=schema_instruction,
                        user_prompt=repair_prompt,
                        temperature=0.0,
                        max_tokens=max_tokens,
                        json_mode=True,
                    )
                except LLMProviderError as exc:
                    current_err = str(exc)
                    break

                parsed_model, current_err = self._try_validate(current_raw, schema, validator)
                if parsed_model is not None:
                    return self._finalize_structured_success(
                        provider=provider,
                        model_name=model,
                        attempted=attempted,
                        errors=errors,
                        use_cache=use_cache,
                        cache_key=cache_key,
                        model_obj=parsed_model,
                    )

            errors.append(f"[{provider}] Schema validation failed: {current_err}")

        raise LLMSchemaError(
            f"Failed to obtain valid '{schema.__name__}' JSON from all providers: {'; '.join(errors)}"
        )

    def _generate_structured_langchain(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
        profile: str,
        temperature: float,
        max_tokens: int,
        use_cache: bool,
        cache_key: str,
        max_repair_attempts: int,
        validator: Optional[Callable[[T], T]],
        policy: InferencePolicy,
        chain: Sequence[str],
    ) -> T:
        errors: List[str] = []
        attempted: List[str] = []
        messages = self.build_prompt_messages(system_prompt, user_prompt)
        schema_instruction = (
            f"{system_prompt}\n\n"
            f"Return ONLY valid JSON matching schema '{schema.__name__}':\n"
            f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
        )

        for provider in chain:
            attempted.append(provider)
            model_name = self._model_for(provider, profile)
            try:
                chat_model = self.get_chat_model(
                    provider=provider,
                    profile=profile,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    policy=policy,
                )
            except Exception as exc:
                classified = self._classify_provider_exception(provider, exc)
                errors.append(str(classified))
                continue

            # 1. Try native LangChain .with_structured_output(schema, include_raw=True)
            current_raw = ""
            current_err = ""
            try:
                # OpenRouter's selected free model supports tools, not response_format.
                structured_options = {"method": "function_calling"} if provider == "openrouter" else {}
                structured_runnable = chat_model.with_structured_output(schema, include_raw=True, **structured_options)
                out = structured_runnable.invoke(messages)
                parsed_obj = out.get("parsed") if isinstance(out, dict) else out
                raw_msg = out.get("raw") if isinstance(out, dict) else None
                parsing_err = out.get("parsing_error") if isinstance(out, dict) else None

                # Structured tool outputs usually have empty message content. Preserve
                # their arguments before custom validation can reject the draft.
                current_raw = normalize_lc_message_content(getattr(raw_msg, "content", raw_msg))
                calls = getattr(raw_msg, "tool_calls", None) or []
                matching = [c for c in calls if c.get("name") == schema.__name__]
                if len(matching) == 1:
                    current_raw = json.dumps(matching[0].get("args", {}), ensure_ascii=False)
                elif isinstance(parsed_obj, schema):
                    current_raw = parsed_obj.model_dump_json()

                if isinstance(parsed_obj, schema) and parsing_err is None:
                    validated = validator(parsed_obj) if validator is not None else parsed_obj
                    return self._finalize_structured_success(
                        provider=provider,
                        model_name=model_name,
                        attempted=attempted,
                        errors=errors,
                        use_cache=use_cache,
                        cache_key=cache_key,
                        model_obj=validated,
                        usage=_extract_usage_dict(raw_msg),
                    )

                current_err = "Structured output validation failed" if parsing_err else "Structured output returned empty model"
            except NotImplementedError:
                current_err = "with_structured_output not implemented"
            except Exception as exc:
                classified = self._classify_provider_exception(provider, exc)
                if classified.billing_blocked or (classified.status_code is not None and classified.status_code != 400):
                    logger.warning("LangChain structured provider failover: %s", classified)
                    errors.append(str(classified))
                    continue
                current_err = str(exc)

            # 2. Try raw JSON parse / bounded repair through the same LangChain BaseChatModel
            if current_raw:
                parsed_model, current_err = self._try_validate(current_raw, schema, validator)
                if parsed_model is not None:
                    return self._finalize_structured_success(
                        provider=provider,
                        model_name=model_name,
                        attempted=attempted,
                        errors=errors,
                        use_cache=use_cache,
                        cache_key=cache_key,
                        model_obj=parsed_model,
                    )

            repair_failed_transport = False
            for _ in range(max_repair_attempts):
                repair_prompt = (
                    f"Original task and source evidence:\n{user_prompt}\n\n"
                    "Repair the output for the original task using only the supplied evidence. "
                    "Return a JSON instance, not a JSON schema; do not include schema definitions such as $defs.\n"
                    f"Prior error: {current_err}\n"
                    f"Original output:\n{current_raw[:3000]}"
                )
                try:
                    repair_msg = chat_model.invoke(
                        self.build_prompt_messages(schema_instruction, repair_prompt)
                    )
                    current_raw = normalize_lc_message_content(getattr(repair_msg, "content", repair_msg))
                except Exception as exc:
                    classified = self._classify_provider_exception(provider, exc)
                    current_err = str(classified)
                    repair_failed_transport = True
                    break

                parsed_model, current_err = self._try_validate(current_raw, schema, validator)
                if parsed_model is not None:
                    return self._finalize_structured_success(
                        provider=provider,
                        model_name=model_name,
                        attempted=attempted,
                        errors=errors,
                        use_cache=use_cache,
                        cache_key=cache_key,
                        model_obj=parsed_model,
                        usage=_extract_usage_dict(repair_msg),
                    )

            prefix = f"[{provider}]" if repair_failed_transport else f"[{provider}] Schema validation failed:"
            errors.append(f"{prefix} {current_err}")

        raise LLMSchemaError(
            f"Failed to obtain valid '{schema.__name__}' JSON from all providers: {'; '.join(errors)}"
        )

    @staticmethod
    def _try_validate(
        raw_text: str,
        schema: Type[T],
        validator: Optional[Callable[[T], T]] = None,
    ) -> tuple[Optional[T], str]:
        json_candidate = extract_json_payload(raw_text)
        try:
            data = json.loads(json_candidate)
            model_obj = schema.model_validate(data)
            if validator is not None:
                model_obj = validator(model_obj)
            return model_obj, ""
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            if isinstance(exc, ValidationError):
                return None, "; ".join(f"{err['loc']}: {err['type']}" for err in exc.errors(include_input=False))
            return None, type(exc).__name__
