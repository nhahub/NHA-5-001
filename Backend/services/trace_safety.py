"""Bounded redaction for diagnostic fields; never serialize raw provider payloads."""
import re


def safe_diagnostic(value, secrets=(), depth=0):
    if depth > 8:
        return "[omitted]"
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = (value.replace(secret, "[redacted]") if len(secret) >= 8 else
                         re.sub(r"(?<!\w)" + re.escape(secret) + r"(?!\w)", "[redacted]", value))
        value = re.sub(r"(?i)(bearer\s+)[^\s\"',;]+", r"\1[redacted]", value)
        value = re.sub(r"\b(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{20,})", "[redacted]", value)
        value = re.sub(r"(?i)((?:api[_-]?key|token|password|secret)\s*[=:]\s*)[^\s,;&]+", r"\1[redacted]", value)
        return value[:4000]
    if isinstance(value, dict):
        return {str(k): "[redacted]" if re.search(r"(?i)api.?key|authorization|password|secret|access.?token", str(k))
                else safe_diagnostic(v, secrets, depth + 1) for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple)):
        return [safe_diagnostic(v, secrets, depth + 1) for v in value[:100]]
    return value


def configured_secrets(settings):
    return [getattr(settings, name, "") for name in
            ("GEMINI_API_KEY", "GROQ_INFERENCE_TOKEN", "MISTRAL_API_KEY", "OPENROUTER_API_KEY", "SECRET_KEY")]
