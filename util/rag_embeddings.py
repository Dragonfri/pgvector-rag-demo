import os
from collections.abc import Sequence
from typing import Any


def get_embedding_model() -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def get_embedding_dimensions() -> int:
    raw_value = os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536")
    try:
        return int(raw_value)
    except ValueError as exc:
        raise RuntimeError("OPENAI_EMBEDDING_DIMENSIONS는 정수여야 합니다.") from exc


def validate_embedding_dimensions(embedding: list[float], expected_dimensions: int | None = None) -> None:
    expected = expected_dimensions if expected_dimensions is not None else get_embedding_dimensions()
    if len(embedding) != expected:
        raise ValueError(f"임베딩 차원이 맞지 않습니다. expected={expected}, actual={len(embedding)}")


def create_embedding(text: str, client: Any | None = None) -> list[float]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    if not text.strip():
        raise ValueError("임베딩할 텍스트가 비어 있습니다.")

    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        model=get_embedding_model(),
        input=text,
    )
    embedding = [float(value) for value in response.data[0].embedding]
    validate_embedding_dimensions(embedding)
    return embedding


def create_embeddings(texts: Sequence[str], client: Any | None = None) -> list[list[float]]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    values = list(texts)
    if not values:
        return []
    for index, text in enumerate(values):
        if not text.strip():
            raise ValueError(f"임베딩할 텍스트가 비어 있습니다. index={index}")
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
    response = client.embeddings.create(model=get_embedding_model(), input=values)
    if len(response.data) != len(values):
        raise RuntimeError(
            f"임베딩 응답 개수가 맞지 않습니다. expected={len(values)}, actual={len(response.data)}"
        )
    embeddings = [[float(value) for value in item.embedding] for item in response.data]
    for embedding in embeddings:
        validate_embedding_dimensions(embedding)
    return embeddings
