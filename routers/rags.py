import os
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

import db.rag as rag_db
from entity.rag import RagChatRequest, RagSearchRequest
from util.rag_embeddings import create_embedding
from util.rag_llm import create_chat_completion
from util.rag_prompt import build_rag_messages, require_retrieved_chunks
from util.rag_text import extract_text, split_text


router = APIRouter(
    prefix="/rags",
    tags=["rags"],
    responses={404: {"description": "Not found"}},
)


def _get_int_env(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=f"{name}는 정수여야 합니다.") from exc


def _is_psycopg_error(exc: Exception) -> bool:
    module_name = exc.__class__.__module__
    return module_name == "psycopg2" or module_name.startswith("psycopg2.")


def _http_error_from_exception(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=500, detail=str(exc))
    if _is_psycopg_error(exc):
        return HTTPException(status_code=500, detail=f"RAG DB 오류: {str(exc).strip()}")
    return HTTPException(status_code=500, detail=str(exc))


@router.get("/documents")
async def documents(user_uuid: str | None = None):
    try:
        return {"documents": rag_db.list_documents(user_uuid)}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/documents")
async def create_document(
    user_uuid: Annotated[str, Form(min_length=1)],
    title: Annotated[str, Form(min_length=1)],
    file: Annotated[UploadFile, File()],
):
    try:
        raw_bytes = await file.read()
        text = extract_text(file.filename or "", file.content_type, raw_bytes)
        chunks = split_text(
            text,
            chunk_size=_get_int_env("RAG_CHUNK_SIZE", 1000),
            overlap=_get_int_env("RAG_CHUNK_OVERLAP", 200),
        )
        if not chunks:
            raise ValueError("저장할 청크가 없습니다.")

        chunk_rows = [{"content": chunk, "embedding": create_embedding(chunk)} for chunk in chunks]
        document = rag_db.insert_document(
            user_uuid=user_uuid,
            title=title,
            filename=file.filename,
            content_type=file.content_type,
            chunks=chunk_rows,
        )
        return {"document": document}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/search")
async def search(request: RagSearchRequest):
    try:
        top_k = request.top_k or _get_int_env("RAG_TOP_K", 5)
        query_embedding = create_embedding(request.query)
        chunks = rag_db.search_chunks(request.user_uuid, query_embedding, top_k)
        return {"chunks": chunks}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/chat")
async def rag_chat(request: RagChatRequest):
    try:
        top_k = request.top_k or _get_int_env("RAG_TOP_K", 5)
        query_embedding = create_embedding(request.question)
        chunks = rag_db.search_chunks(request.user_uuid, query_embedding, top_k)
        require_retrieved_chunks(chunks)
        messages = build_rag_messages(request.question, chunks)
        answer = create_chat_completion(messages)
        return {"chat": answer, "sources": chunks}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc
