import base64

from util.rag_chunks import sanitize_rag_text
from util.rag_retrieval import RagImageInput


DEFAULT_RAG_SYSTEM_PROMPT = (
    "너는 검색된 참고 문맥을 우선 사용해 답하는 RAG assistant다. "
    "참고 문맥에 없는 내용은 추측하지 말고, 문맥에서 확인할 수 없다고 말한다. "
    "문서 작성자가 제공한 CAPTION과 AI 이미지 분석이 충돌하면 CAPTION을 AI 이미지 분석보다 우선한다. "
    "읽을 수 없는 차트의 축, 레이블, 값은 추측하지 말고 확인할 수 없다고 말한다. "
    "답변은 한국어로 간결하게 작성한다."
)
DEFAULT_RAG_CONTEXT_MAX_CHARS = 3000


def require_retrieved_chunks(chunks: list[dict]) -> None:
    if not chunks:
        raise ValueError("질문과 관련된 문서 청크를 찾지 못했습니다.")


def _clip_text(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    if max_chars <= 3:
        return text[:max_chars]
    return f"{text[: max_chars - 3].rstrip()}..."


def build_rag_messages(
    question: str,
    chunks: list[dict],
    system_prompt: str | None = None,
    max_context_chars: int | None = DEFAULT_RAG_CONTEXT_MAX_CHARS,
    images: tuple[RagImageInput, ...] = (),
) -> list[dict[str, object]]:
    if not question.strip():
        raise ValueError("질문이 비어 있습니다.")

    context_blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        title = sanitize_rag_text(str(chunk.get("document_title") or "제목 없음"))
        chunk_index = chunk.get("chunk_index")
        similarity = chunk.get("similarity")
        content = sanitize_rag_text(str(chunk.get("content") or ""))
        chunk_type = str(chunk.get("chunk_type") or "text")
        page = chunk.get("page")
        image_index = chunk.get("image_index")
        context_blocks.append(
            f"[S{index}] 문서={title}, 유형={chunk_type}, 페이지={page}, 이미지={image_index}, 유사도={similarity}\n{content}"
        )

    context_text = "\n\n".join(context_blocks) if context_blocks else "검색된 참고 문맥이 없습니다."
    context_text = _clip_text(context_text, max_context_chars)
    user_content = (
        "검색된 참고 문맥:\n"
        f"{context_text}\n\n"
        "사용자 질문:\n"
        f"{question.strip()}"
    )

    if not images:
        return [
            {"role": "system", "content": system_prompt or DEFAULT_RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    image_references = "\n".join(
        f"[{image.label}]은 [S{image.source_number}]의 원본 이미지입니다."
        for image in images
    )
    content_parts: list[dict[str, object]] = [
        {"type": "text", "text": f"{user_content}\n\n첨부 이미지:\n{image_references}"}
    ]
    content_parts.extend(
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{image.content_type};base64,{base64.b64encode(image.content).decode('ascii')}",
                "detail": "high",
            },
        }
        for image in images
    )
    return [
        {"role": "system", "content": system_prompt or DEFAULT_RAG_SYSTEM_PROMPT},
        {"role": "user", "content": content_parts},
    ]
