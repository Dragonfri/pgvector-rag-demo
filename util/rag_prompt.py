DEFAULT_RAG_SYSTEM_PROMPT = (
    "너는 검색된 참고 문맥을 우선 사용해 답하는 RAG assistant다. "
    "참고 문맥에 없는 내용은 추측하지 말고, 문맥에서 확인할 수 없다고 말한다. "
    "답변은 한국어로 간결하게 작성한다."
)


def require_retrieved_chunks(chunks: list[dict]) -> None:
    if not chunks:
        raise ValueError("질문과 관련된 문서 청크를 찾지 못했습니다.")


def build_rag_messages(question: str, chunks: list[dict], system_prompt: str | None = None) -> list[dict[str, str]]:
    if not question.strip():
        raise ValueError("질문이 비어 있습니다.")

    context_blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        title = str(chunk.get("document_title") or "제목 없음")
        chunk_index = chunk.get("chunk_index")
        similarity = chunk.get("similarity")
        content = str(chunk.get("content") or "").strip()
        context_blocks.append(
            f"[{index}] title={title}, chunk_index={chunk_index}, similarity={similarity}\n{content}"
        )

    context_text = "\n\n".join(context_blocks) if context_blocks else "검색된 참고 문맥이 없습니다."
    user_content = (
        "검색된 참고 문맥:\n"
        f"{context_text}\n\n"
        "사용자 질문:\n"
        f"{question.strip()}"
    )

    return [
        {"role": "system", "content": system_prompt or DEFAULT_RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
