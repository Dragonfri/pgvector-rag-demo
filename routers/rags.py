import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

import db.rag as rag_db
from db.jobs import JobStore
from rag_pipeline.jobs import JobFiles
from entity.rag import RagChatRequest, RagSearchRequest
from rag_pipeline.adapters.faq import FaqColumnMapping, FaqConfigurationError, parse_faq_csv
from rag_pipeline.adapters.opensearch import SearchUnavailable
from rag_pipeline.adapters.kordoc import (
    KordocDocumentError,
    KordocProcessError,
    validate_document_source,
)
from rag_pipeline.adapters.retrieval import (
    build_existing_answer_pipeline,
    build_existing_search_pipeline,
)
from rag_pipeline.core.models import (
    AnswerOptions,
    AnswerRequest,
    ChunkingOptions,
    IngestionRequest,
    SearchRequest,
    SourceDocument,
)
from rag_pipeline.importers.faq_csv import FaqCsvImporter
from util.rag_assets import get_document_asset_path
from util.rag_llm import _is_openai_base_url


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
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, SearchUnavailable):
        return HTTPException(status_code=503, detail="검색 서비스에 연결할 수 없습니다.")
    if isinstance(exc, FaqConfigurationError):
        return HTTPException(status_code=500, detail=str(exc))
    if isinstance(exc, KordocDocumentError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, KordocProcessError):
        return HTTPException(status_code=503, detail=str(exc))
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


def _source_type(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix.removeprefix(".") or "document"


def _is_faq_csv(filename: str | None) -> bool:
    return Path(filename or "").suffix.lower() == ".csv"


def _create_document(
    pipeline,
    user_uuid: str,
    title: str,
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    document_id: str,
    chunk_size: int,
    sentence_overlap: int,
) -> tuple[dict, dict[str, object]]:
    source_id = filename or document_id
    request = IngestionRequest(
        document_id=document_id,
        scope_id=user_uuid,
        source=SourceDocument(
            source_type=_source_type(filename),
            source_id=source_id,
            title=title,
            filename=filename,
            content_type=content_type,
            content=raw_bytes,
        ),
        chunking=ChunkingOptions(chunk_size, sentence_overlap),
    )
    result = pipeline.ingest(request)
    return dict(result.document), result.processing.to_dict()


def _import_faq_csv(
    user_uuid: str,
    title: str,
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    chunk_size: int,
    sentence_overlap: int,
) -> dict[str, object]:
    mapping = FaqColumnMapping.from_environment()
    result = FaqCsvImporter().import_csv(
        scope_id=user_uuid,
        upload_title=title,
        filename=filename or "uploaded.csv",
        content_type=content_type,
        raw_bytes=raw_bytes,
        mapping=mapping,
        chunking=ChunkingOptions(chunk_size, sentence_overlap),
    )
    return result.to_dict()


def _search(user_uuid: str, query: str, top_k: int) -> list[dict]:
    result = build_existing_search_pipeline().search(
        SearchRequest(user_uuid, query, top_k)
    )
    return result.to_list()


def _chat(
    user_uuid: str,
    question: str,
    top_k: int,
    max_context_chars: int,
    attach_images: bool,
    max_images: int,
    max_image_side: int,
) -> tuple[str, list[dict]]:
    result = build_existing_answer_pipeline().answer(
        AnswerRequest(
            SearchRequest(user_uuid, question, top_k),
            AnswerOptions(
                max_context_chars,
                attach_images,
                max_images,
                max_image_side,
            ),
        )
    )
    return result.answer, result.to_sources()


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


def _enqueue_document(user_uuid, title, filename, content_type, raw_bytes, chunk_size, sentence_overlap):
    ChunkingOptions(chunk_size, sentence_overlap)
    filename = filename or 'uploaded-document'
    payload = dict(title=title, filename=filename, content_type=content_type,
                   source_type=_source_type(filename), chunk_size=chunk_size,
                   sentence_overlap=sentence_overlap, kind='document')
    if _is_faq_csv(filename):
        mapping = FaqColumnMapping.from_environment()
        parsed = parse_faq_csv(raw_bytes, filename, title, mapping)
        if not parsed.rows:
            raise ValueError('등록할 FAQ 행이 없습니다.')
        payload.update(kind='csv', faq_mapping=asdict(mapping))
    else:
        validate_document_source(SourceDocument(_source_type(filename), filename, title,
                                               filename, content_type, raw_bytes))
    job_id, document_id = str(uuid.uuid4()), str(uuid.uuid4())
    files = JobFiles()
    files.save(job_id, raw_bytes)
    try:
        JobStore().create(job_id, document_id, user_uuid, payload)
    except Exception:
        files.delete(job_id)
        raise
    return {'job_id': job_id, 'document_id': document_id, 'status': 'waiting'}


@router.get('/jobs')
async def jobs(user_uuid: str):
    try:
        return {'jobs': await run_in_threadpool(JobStore().list, user_uuid)}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.get('/jobs/{job_id}')
async def job_status(job_id: str, user_uuid: str):
    try:
        uuid.UUID(job_id)
        job = await run_in_threadpool(JobStore().get, job_id, user_uuid)
        if job is None:
            raise HTTPException(status_code=404, detail='작업을 찾을 수 없습니다.')
        return {'job': job}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/documents", status_code=202)
async def create_document(
    request: Request,
    user_uuid: Annotated[str, Form(min_length=1)],
    title: Annotated[str, Form(min_length=1)],
    file: Annotated[UploadFile, File()],
):
    try:
        max_bytes = _get_positive_int_env('RAG_MAX_FILE_MIB', 20) * 1024 * 1024
        raw_bytes = await file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail='업로드 파일 크기 한도를 초과했습니다.')
        chunk_size = _get_int_env("RAG_CHUNK_SIZE", 1000)
        sentence_overlap = _get_int_env("RAG_CHUNK_OVERLAP_SENTENCES", 1)
        job = await run_in_threadpool(_enqueue_document, user_uuid, title, file.filename,
                                     file.content_type, raw_bytes, chunk_size, sentence_overlap)
        return JSONResponse(status_code=202, content={'job': job})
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
