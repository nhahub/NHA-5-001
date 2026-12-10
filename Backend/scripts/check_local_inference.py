"""Inspect installed Ollama models; optional local-only capability probes. Never pulls weights."""
import argparse
import json
import time

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel

from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway, InferencePolicy, _resolve_ollama_base_root


class ProbeOutput(BaseModel):
    answer: str


def inspect_runtime(settings, client):
    gateway = LLMGateway(settings=settings)
    try:
        gateway.get_provider_chain(policy=InferencePolicy.LOCAL_ONLY)
    finally:
        gateway.close()
    root = _resolve_ollama_base_root(settings.OLLAMA_BASE_URL)
    report = {"status": "BLOCKED", "model": settings.OLLAMA_MODEL, "endpoint": root}
    try:
        response = client.get(root + "/api/tags")
        response.raise_for_status()
        entry = next((m for m in response.json().get("models", []) if m.get("name") == settings.OLLAMA_MODEL), None)
        if entry is None:
            return {**report, "reason": "Requested model is not installed; no download attempted"}
        response = client.post(root + "/api/show", json={"model": settings.OLLAMA_MODEL})
        response.raise_for_status()
        details = response.json()
        if details.get("remote_model") or details.get("remote_host"):
            return {**report, "reason": "Remote/cloud model is not eligible for local execution"}
        capabilities = details.get("capabilities", [])
        report.update(digest=entry.get("digest"), size_bytes=entry.get("size"), capabilities=capabilities)
        if not {"completion", "tools"}.issubset(capabilities):
            return {**report, "reason": "Model must advertise completion and tool capabilities"}
        return {**report, "status": "INSTALLED_UNTESTED", "reason": "Use --probe after starting Ollama with cloud features disabled"}
    except (httpx.HTTPError, ValueError) as exc:
        return {**report, "reason": f"Local runtime inspection failed: {type(exc).__name__}"}


def probe(settings):
    @tool
    def local_probe(value: str) -> str:
        """Echo the supplied value for a local capability check."""
        return value

    gateway = LLMGateway(settings=settings, timeout_seconds=180)
    started = time.perf_counter()
    try:
        text = gateway.generate_text("Reply exactly LOCAL_OK.", "Run the check.", max_tokens=32, use_cache=False)
        structured = gateway.generate_structured("Return answer LOCAL_OK.", "Run the check.", ProbeOutput, max_tokens=80, use_cache=False)
        result = gateway.invoke_messages(
            gateway.build_prompt_messages("Call local_probe with value LOCAL_OK. Do not answer directly.", "Run the tool check."),
            tools=[local_probe], max_tokens=128,
        )
        checks = {
            "text": text.provider == "ollama" and text.text.strip() == "LOCAL_OK",
            "structured": structured.answer == "LOCAL_OK",
            "tools": result.provider == "ollama" and any(c["name"] == "local_probe" and c["args"].get("value") == "LOCAL_OK" for c in result.tool_calls),
        }
        return {"status": "PASSED" if all(checks.values()) else "FAILED", "checks": checks,
                "duration_seconds": round(time.perf_counter() - started, 2)}
    finally:
        gateway.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    settings = Settings(_env_file=None, LLM_ENABLED=True, LLM_INFERENCE_POLICY="local_only",
                        OLLAMA_BASE_URL=args.url, OLLAMA_MODEL=args.model)
    with httpx.Client(timeout=5, trust_env=False, follow_redirects=False) as client:
        report = inspect_runtime(settings, client)
    if args.probe and report["status"] == "INSTALLED_UNTESTED":
        try:
            report["probe"] = probe(settings)
        except Exception as exc:
            report["probe"] = {"status": "FAILED", "reason": type(exc).__name__}
    print(json.dumps(report, indent=2))
    return 0 if report.get("probe", {}).get("status") == "PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
