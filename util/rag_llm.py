import os
from typing import Any
from urllib.parse import urlparse

try:
    from openai import OpenAI
except ModuleNotFoundError:
    OpenAI = None


def _is_openai_base_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    return parsed.scheme.lower() == "https" and parsed.hostname == "api.openai.com"


def build_llm_client() -> Any:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if not base_url:
        raise RuntimeError("LLM_BASE_URL이 설정되어 있지 않습니다.")
    if OpenAI is None:
        raise RuntimeError("openai 패키지가 설치되어 있지 않습니다.")

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if _is_openai_base_url(base_url):
        api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OpenAI LLM을 사용하려면 LLM_API_KEY 또는 OPENAI_API_KEY가 설정되어 있어야 합니다.")
    else:
        api_key = api_key or "vllm"

    return OpenAI(api_key=api_key, base_url=base_url)


def resolve_reasoning_effort(model_name: str, configured: str | None = None) -> str | None:
    raw = os.getenv("LLM_REASONING_EFFORT", "") if configured is None else configured
    effort = raw.strip().lower()
    if effort:
        return effort
    normalized_model = model_name.strip().lower()
    if normalized_model.startswith("gpt-6"):
        return "medium"
    if normalized_model.startswith("gpt-5.4"):
        return "none"
    return None


def temperature_is_applied(reasoning_effort: str | None) -> bool:
    return reasoning_effort in (None, "none")


def create_chat_completion(
    messages: list[dict[str, object]],
    client: Any | None = None,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model_name = (model_name or os.getenv("LLM_MODEL_NAME", "")).strip()
    if not base_url:
        raise RuntimeError("LLM_BASE_URL이 설정되어 있지 않습니다.")
    if not model_name:
        raise RuntimeError("LLM_MODEL_NAME이 설정되어 있지 않습니다.")

    llm_client = client or build_llm_client()
    effective_reasoning_effort = resolve_reasoning_effort(model_name, reasoning_effort)
    completion_kwargs = {"model": model_name, "messages": messages}
    if effective_reasoning_effort is not None:
        completion_kwargs["reasoning_effort"] = effective_reasoning_effort
    if temperature_is_applied(effective_reasoning_effort):
        completion_kwargs["temperature"] = float(os.getenv("LLM_TEMPERATURE", "0.2")) if temperature is None else float(temperature)
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "768")) if max_tokens is None else int(max_tokens)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if _is_openai_base_url(base_url):
        completion_kwargs["max_completion_tokens"] = max_tokens
    else:
        completion_kwargs["max_tokens"] = max_tokens

    try:
        response = llm_client.chat.completions.create(**completion_kwargs)
    except Exception:
        raise RuntimeError("LLM chat completion failed.") from None
    return (response.choices[0].message.content or "").strip()
