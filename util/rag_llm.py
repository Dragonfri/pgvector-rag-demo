import os
from typing import Any


def create_chat_completion(messages: list[dict[str, str]], client: Any | None = None) -> str:
    base_url = os.getenv("CHAT_BASE_URL", "").strip()
    model_name = os.getenv("CHAT_MODEL_NAME", "").strip()
    if not base_url:
        raise RuntimeError("CHAT_BASE_URL이 설정되어 있지 않습니다.")
    if not model_name:
        raise RuntimeError("CHAT_MODEL_NAME이 설정되어 있지 않습니다.")

    llm_client = client
    if llm_client is None:
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("openai 패키지가 설치되어 있지 않습니다.") from exc
        llm_client = OpenAI(api_key="vllm", base_url=base_url)

    response = llm_client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=int(os.getenv("CHAT_MAX_TOKENS", "2048")),
        temperature=float(os.getenv("CHAT_TEMPERATURE", "0.2")),
    )
    return (response.choices[0].message.content or "").strip()
