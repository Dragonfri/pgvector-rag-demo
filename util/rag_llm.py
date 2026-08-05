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


def create_chat_completion(messages: list[dict[str, object]], client: Any | None = None) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model_name = os.getenv("LLM_MODEL_NAME", "").strip()
    if not base_url:
        raise RuntimeError("LLM_BASE_URL이 설정되어 있지 않습니다.")
    if not model_name:
        raise RuntimeError("LLM_MODEL_NAME이 설정되어 있지 않습니다.")

    llm_client = client or build_llm_client()
    completion_kwargs = {
        "model": model_name,
        "messages": messages,
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
    }
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "768"))
    if _is_openai_base_url(base_url):
        completion_kwargs["max_completion_tokens"] = max_tokens
    else:
        completion_kwargs["max_tokens"] = max_tokens

    try:
        response = llm_client.chat.completions.create(**completion_kwargs)
    except Exception:
        raise RuntimeError("LLM chat completion failed.") from None
    return (response.choices[0].message.content or "").strip()
