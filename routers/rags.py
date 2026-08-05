import os
from typing import Annotated
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

import db.rag as rag_db
from entity.rag import RagChatRequest, RagSearchRequest
from util.rag_assets import (
    delete_document_assets,
    get_document_asset_path,
    save_document_assets,
)
from util.rag_chunks import build_chunk_drafts, sanitize_rag_text
from util.rag_embeddings import create_embedding
from util.rag_ingestion import extract_and_enrich_document
from util.rag_llm import _is_openai_base_url, create_chat_completion
from util.rag_prompt import build_rag_messages, require_retrieved_chunks
from util.rag_retrieval import deduplicate_chunks, load_retrieved_images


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


def _get_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name, "true" if default else "false")
    if value == "true":
        return True
    if value == "false":
        return False
    raise HTTPException(status_code=500, detail=f"{name}는 true 또는 false여야 합니다.")


def _get_positive_int_env(name: str, default: int) -> int:
    value = _get_int_env(name, default)
    if value <= 0:
        raise HTTPException(status_code=500, detail=f"{name}는 양수여야 합니다.")
    return value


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


def _list_documents(user_uuid: str | None) -> list[dict]:
    return rag_db.list_documents(user_uuid)


def _get_document_preview(user_uuid: str, document_id: str) -> dict | None:
    return rag_db.get_document_preview(user_uuid, document_id)


def _get_document_asset_path(document_id: str, filename: str):
    return get_document_asset_path(document_id, filename)


def _create_document(
    user_uuid: str,
    title: str,
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    document_id: str,
    chunk_size: int,
    sentence_overlap: int,
) -> tuple[dict, dict[str, object]]:
    enriched = extract_and_enrich_document(
        filename or "",
        content_type,
        raw_bytes,
        asset_url_prefix=f"/rags/documents/{document_id}/assets",
    )
    drafts = build_chunk_drafts(
        enriched,
        chunk_size=chunk_size,
        sentence_overlap=sentence_overlap,
    )
    if not drafts:
        raise ValueError("저장할 청크가 없습니다.")

    chunk_rows = [
        {
            "content": draft.content,
            "embedding_text": draft.embedding_text,
            "chunk_type": draft.chunk_type,
            "page": draft.page,
            "image_index": draft.image_index,
            "asset_filename": draft.asset_filename,
            "embedding": create_embedding(draft.embedding_text),
        }
        for draft in drafts
    ]
    save_document_assets(document_id, enriched.assets)
    try:
        document = rag_db.insert_document(
            user_uuid=user_uuid,
            title=title,
            filename=filename,
            content_type=content_type,
            converted_markdown=enriched.text,
            chunks=chunk_rows,
            document_id=document_id,
        )
    except Exception:
        delete_document_assets(document_id)
        raise
    return document, enriched.processing.to_dict()


def _search(user_uuid: str, query: str, top_k: int) -> list[dict]:
    query_embedding = create_embedding(query)
    candidates = rag_db.search_chunks(user_uuid, query_embedding, _candidate_limit(top_k))
    return deduplicate_chunks(_sanitize_retrieved_chunks(candidates), top_k)


def _chat(
    user_uuid: str,
    question: str,
    top_k: int,
    max_context_chars: int,
    attach_images: bool,
    max_images: int,
    max_image_side: int,
) -> tuple[str, list[dict]]:
    query_embedding = create_embedding(question)
    candidates = rag_db.search_chunks(user_uuid, query_embedding, _candidate_limit(top_k))
    chunks = deduplicate_chunks(_sanitize_retrieved_chunks(candidates), top_k)
    require_retrieved_chunks(chunks)
    images = ()
    if attach_images:
        images = load_retrieved_images(chunks, max_images=max_images, max_side=max_image_side)
    messages = build_rag_messages(
        question,
        chunks,
        max_context_chars=max_context_chars,
        images=images,
    )
    return create_chat_completion(messages), chunks


def _sanitize_retrieved_chunks(chunks: list[dict]) -> list[dict]:
    sanitized_chunks: list[dict] = []
    for chunk in chunks:
        sanitized = dict(chunk)
        for field_name in ("content", "embedding_text"):
            value = sanitized.get(field_name)
            if isinstance(value, str):
                sanitized[field_name] = sanitize_rag_text(value)
        sanitized_chunks.append(sanitized)
    return sanitized_chunks


def _candidate_limit(top_k: int) -> int:
    return max(15, min(50, top_k * 3))


@router.get("/documents")
async def documents(user_uuid: str | None = None):
    try:
        return {"documents": await run_in_threadpool(_list_documents, user_uuid)}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.get("/documents/{document_id}/preview")
async def document_preview(document_id: str, user_uuid: str):
    try:
        document = await run_in_threadpool(_get_document_preview, user_uuid, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
        return {"document": document}
    except HTTPException:
        raise
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.get("/documents/{document_id}/assets/{filename}")
async def document_asset(document_id: str, filename: str):
    try:
        asset_path = await run_in_threadpool(_get_document_asset_path, document_id, filename)
        if asset_path is None:
            raise HTTPException(status_code=404, detail="이미지를 찾을 수 없습니다.")
        return FileResponse(asset_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/documents")
async def create_document(
    user_uuid: Annotated[str, Form(min_length=1)],
    title: Annotated[str, Form(min_length=1)],
    file: Annotated[UploadFile, File()],
):
    try:
        document_id = str(uuid.uuid4())
        raw_bytes = await file.read()
        document, processing = await run_in_threadpool(
            _create_document,
            user_uuid,
            title,
            file.filename,
            file.content_type,
            raw_bytes,
            document_id,
            _get_int_env("RAG_CHUNK_SIZE", 1000),
            _get_int_env("RAG_CHUNK_OVERLAP_SENTENCES", 1),
        )
        return {"document": document, "processing": processing}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/search")
async def search(request: RagSearchRequest):
    try:
        top_k = request.top_k or _get_int_env("RAG_TOP_K", 5)
        chunks = await run_in_threadpool(_search, request.user_uuid, request.query, top_k)
        return {"chunks": chunks}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/chat")
async def rag_chat(request: RagChatRequest):
    try:
        top_k = request.top_k or _get_int_env("RAG_TOP_K", 5)
        attach_images = _get_bool_env("RAG_CHAT_ATTACH_IMAGES", True)
        allow_custom_vision = _get_bool_env("RAG_CHAT_ALLOW_CUSTOM_VISION", False)
        attach_images = attach_images and (
            _is_openai_base_url(os.getenv("LLM_BASE_URL", "").strip())
            or allow_custom_vision
        )
        answer, chunks = await run_in_threadpool(
            _chat,
            request.user_uuid,
            request.question,
            top_k,
            _get_int_env("RAG_CONTEXT_MAX_CHARS", 3000),
            attach_images,
            _get_positive_int_env("RAG_CHAT_MAX_IMAGES", 3),
            _get_positive_int_env("RAG_CHAT_MAX_IMAGE_SIDE", 2048),
        )
        return {"chat": answer, "sources": chunks}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc
