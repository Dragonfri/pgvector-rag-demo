import asyncio
from io import BytesIO
import os
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from rag_pipeline.adapters.faq import FaqConfigurationError, FaqCsvFormatError
from rag_pipeline.adapters.kordoc.errors import KordocDocumentError, KordocProcessError
from rag_pipeline.core.models import (
    AnswerOptions,
    AnswerRequest,
    AnswerResult,
    ChunkingOptions,
    IngestionResult,
    ProcessingReport,
    SearchRequest,
    SearchResult,
)
from rag_pipeline.importers.faq_csv import FaqCsvNoSuccessfulRowsError
from routers import rags


def _run_blocking_call_inline(function, *args, **kwargs):
    return function(*args, **kwargs)


def _request_with_pipeline(pipeline):
    request = MagicMock()
    request.app.state.ingestion_pipeline = pipeline
    return request


class RagRouterTest(unittest.TestCase):
    def test_import_faq_csv_uses_environment_mapping_and_importer(self):
        mapping = MagicMock()
        result = MagicMock()
        result.to_dict.return_value = {"filename": "faq.csv", "succeeded": 1}
        importer = MagicMock()
        importer.import_csv.return_value = result

        with (
            patch(
                "routers.rags.FaqColumnMapping.from_environment",
                return_value=mapping,
            ),
            patch("routers.rags.FaqCsvImporter", return_value=importer),
        ):
            payload = rags._import_faq_csv(
                "user-1",
                "FAQ",
                "faq.csv",
                "text/csv",
                b"question,answer",
                1000,
                1,
            )

        importer.import_csv.assert_called_once_with(
            scope_id="user-1",
            upload_title="FAQ",
            filename="faq.csv",
            content_type="text/csv",
            raw_bytes=b"question,answer",
            mapping=mapping,
            chunking=ChunkingOptions(1000, 1),
        )
        self.assertEqual(payload, {"filename": "faq.csv", "succeeded": 1})

    def test_create_document_dispatches_csv_case_insensitively(self):
        import_summary = {
            "filename": "faq.csv",
            "total_rows": 2,
            "succeeded": 1,
            "failed": 1,
            "documents": [
                {"document_id": "doc-1", "source_id": "f-1", "row_number": 2}
            ],
            "failures": [{"row_number": 3, "reason": "question is empty"}],
        }

        for filename in ("faq.csv", "FAQ.CSV"):
            with self.subTest(filename=filename):
                upload = UploadFile(
                    file=BytesIO(b"question,answer"),
                    filename=filename,
                    headers=Headers({"content-type": "text/csv"}),
                )
                with patch(
                    "routers.rags.run_in_threadpool",
                    new_callable=AsyncMock,
                    return_value=import_summary,
                ) as threadpool:
                    response = asyncio.run(
                        rags.create_document(
                            _request_with_pipeline(MagicMock()),
                            "user-1",
                            "FAQ",
                            upload,
                        )
                    )

                self.assertEqual(
                    threadpool.await_args.args,
                    (
                        rags._import_faq_csv,
                        "user-1",
                        "FAQ",
                        filename,
                        "text/csv",
                        b"question,answer",
                        1000,
                        1,
                    ),
                )
                self.assertEqual(response, {"import": import_summary})

    def test_faq_errors_map_to_configuration_or_input_status(self):
        cases = (
            (FaqConfigurationError("bad mapping"), 500),
            (FaqCsvFormatError("bad csv"), 400),
            (FaqCsvNoSuccessfulRowsError("no valid rows"), 400),
        )

        for error, expected_status in cases:
            with self.subTest(error=error):
                response = rags._http_error_from_exception(error)
                self.assertEqual(response.status_code, expected_status)
                self.assertEqual(response.detail, str(error))

    def test_create_document_builds_pipeline_request_and_returns_existing_shape(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        pipeline = MagicMock()
        pipeline.ingest.return_value = IngestionResult(
            {"document_id": document_id, "chunk_count": 2},
            ProcessingReport(
                {
                    "ocr_candidates": 0,
                    "ocr_succeeded": 0,
                    "vision_candidates": 0,
                    "vision_succeeded": 0,
                    "skipped_small_images": 0,
                    "skipped_duplicate_images": 0,
                    "skipped_by_limit": 0,
                }
            ),
        )

        document, processing = rags._create_document(
            pipeline,
            "user-1",
            "Paper",
            "paper.pdf",
            "application/pdf",
            b"%PDF-1.7",
            document_id,
            1000,
            1,
        )

        request = pipeline.ingest.call_args.args[0]
        self.assertEqual(request.scope_id, "user-1")
        self.assertEqual(request.source.source_type, "pdf")
        self.assertEqual(request.source.source_id, "paper.pdf")
        self.assertEqual(request.source.content, b"%PDF-1.7")
        self.assertEqual(request.chunking, ChunkingOptions(1000, 1))
        self.assertEqual(document["document_id"], document_id)
        self.assertEqual(processing["warning_count"], 0)

    def test_create_document_maps_supported_extension_to_source_type(self):
        pipeline = MagicMock()
        pipeline.ingest.return_value = IngestionResult({}, ProcessingReport())

        rags._create_document(
            pipeline,
            "user-1",
            "Manual",
            "manual.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            b"PK\x03\x04",
            "12345678-1234-5678-1234-567812345678",
            1000,
            1,
        )

        request = pipeline.ingest.call_args.args[0]
        self.assertEqual(request.source.source_type, "docx")
        self.assertEqual(request.source.source_id, "manual.docx")

    def test_documents_dispatches_database_listing_to_threadpool(self):
        expected_documents = [{"document_id": "document-1", "title": "Paper"}]

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.rag_db.list_documents", return_value=expected_documents),
        ):
            response = asyncio.run(rags.documents("user-1"))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_list_documents")
        self.assertEqual(threadpool.await_args.args[1:], ("user-1",))
        self.assertEqual(response, {"documents": expected_documents})

    def test_document_preview_keeps_not_found_mapping_after_threadpool_dispatch(self):
        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.rag_db.get_document_preview", return_value=None),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(rags.document_preview("document-1", "user-1"))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_get_document_preview")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_document_asset_returns_stored_file(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        asset_path = Path("data/rag-assets") / document_id / "page-0001-image-001.png"

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.get_document_asset_path", return_value=asset_path) as get_path,
        ):
            response = asyncio.run(
                rags.document_asset(document_id, "page-0001-image-001.png")
            )

        get_path.assert_called_once_with(document_id, "page-0001-image-001.png")
        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_get_document_asset_path")
        self.assertEqual(Path(response.path), asset_path)

    def test_create_document_saves_pdf_assets_with_database_document_id(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        upload = UploadFile(
            file=BytesIO(b"%PDF-1.7"),
            filename="paper.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        )
        db_result = {
            "document_id": document_id,
            "user_uuid": "user-1",
            "title": "Paper",
            "filename": "paper.pdf",
            "content_type": "application/pdf",
            "chunk_count": 1,
        }
        pipeline = MagicMock()
        pipeline.ingest.return_value = IngestionResult(
            db_result,
            ProcessingReport(
                {
                    "ocr_candidates": 1,
                    "ocr_succeeded": 1,
                    "vision_candidates": 0,
                    "vision_succeeded": 0,
                    "skipped_small_images": 0,
                    "skipped_duplicate_images": 0,
                    "skipped_by_limit": 0,
                }
            ),
        )

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.uuid.uuid4", return_value=uuid.UUID(document_id)),
        ):
            response = asyncio.run(
                rags.create_document(
                    _request_with_pipeline(pipeline),
                    "user-1",
                    "Paper",
                    upload,
                )
            )

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_create_document")
        request = pipeline.ingest.call_args.args[0]
        self.assertEqual(request.document_id, document_id)
        self.assertEqual(request.source.content, b"%PDF-1.7")
        self.assertEqual(response["document"], db_result)
        self.assertEqual(
            response["processing"],
            {
                "ocr_candidates": 1,
                "ocr_succeeded": 1,
                "vision_candidates": 0,
                "vision_succeeded": 0,
                "skipped_small_images": 0,
                "skipped_duplicate_images": 0,
                "skipped_by_limit": 0,
                "warning_count": 0,
                "warnings": [],
            },
        )

    def test_create_document_maps_pipeline_failure_to_http_error(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        upload = UploadFile(
            file=BytesIO(b"%PDF-1.7"),
            filename="paper.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        )
        pipeline = MagicMock()
        pipeline.ingest.side_effect = RuntimeError("db failed")

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.uuid.uuid4", return_value=uuid.UUID(document_id)),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(
                    rags.create_document(
                        _request_with_pipeline(pipeline),
                        "user-1",
                        "Paper",
                        upload,
                    )
                )

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_create_document")
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "db failed")

    def test_upload_rejects_unsupported_or_spoofed_documents_before_ingestion(self):
        cases = (
            ("notes.txt", "text/plain", b"notes"),
            ("paper.pdf", "application/pdf", b"not-pdf"),
            ("paper.pdf", "image/png", b"%PDF-1.7"),
        )
        for filename, content_type, content in cases:
            with self.subTest(filename=filename, content_type=content_type):
                pipeline = MagicMock()
                upload = UploadFile(
                    file=BytesIO(content),
                    filename=filename,
                    headers=Headers({"content-type": content_type}),
                )
                with self.assertRaises(HTTPException) as caught:
                    asyncio.run(
                        rags.create_document(
                            _request_with_pipeline(pipeline),
                            "user-1",
                            "Invalid",
                            upload,
                        )
                    )
                self.assertEqual(caught.exception.status_code, 400)
                pipeline.ingest.assert_not_called()

    def test_kordoc_errors_map_to_stable_http_statuses(self):
        cases = (
            (KordocDocumentError("잘못된 문서", code="BAD_DOCUMENT"), 400),
            (KordocProcessError("변환기 응답 실패"), 503),
        )
        for error, status in cases:
            with self.subTest(error=error):
                response = rags._http_error_from_exception(error)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.detail, str(error))

    def test_search_dispatches_pipeline_worker_to_threadpool(self):
        chunks = [{"chunk_id": "chunk-1", "content": "matching evidence"}]
        request = rags.RagSearchRequest(user_uuid="user-1", query="question", top_k=1)
        pipeline = MagicMock()
        pipeline.search.return_value = SearchResult(tuple(chunks))

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch(
                "routers.rags.build_existing_search_pipeline",
                return_value=pipeline,
            ),
        ):
            response = asyncio.run(rags.search(request))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_search")
        self.assertEqual(threadpool.await_args.args[1:], ("user-1", "question", 1))
        self.assertEqual(response, {"chunks": chunks})

    def test_search_worker_builds_pipeline_request_and_returns_existing_shape(self):
        pipeline = MagicMock()
        pipeline.search.return_value = SearchResult(({"chunk_id": "c-1"},))

        with patch(
            "routers.rags.build_existing_search_pipeline",
            return_value=pipeline,
        ):
            result = rags._search("user-1", "question", 2)

        self.assertEqual(result, [{"chunk_id": "c-1"}])
        self.assertEqual(
            pipeline.search.call_args.args,
            (SearchRequest("user-1", "question", 2),),
        )

    def test_chat_dispatches_pipeline_worker_to_threadpool(self):
        chunks = [{"chunk_id": "chunk-1", "content": "matching evidence"}]
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=1)
        pipeline = MagicMock()
        pipeline.answer.return_value = AnswerResult("answer", tuple(chunks))

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch(
                "routers.rags.build_existing_answer_pipeline",
                return_value=pipeline,
            ),
        ):
            response = asyncio.run(rags.rag_chat(request))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_chat")
        self.assertEqual(response, {"chat": "answer", "sources": chunks})


    def test_chat_worker_builds_pipeline_request_and_returns_existing_shape(self):
        pipeline = MagicMock()
        pipeline.answer.return_value = AnswerResult(
            "answer",
            ({"chunk_id": "c-1"},),
        )

        with patch(
            "routers.rags.build_existing_answer_pipeline",
            return_value=pipeline,
        ):
            result = rags._chat(
                "user-1",
                "question",
                2,
                3000,
                attach_images=True,
                max_images=3,
                max_image_side=2048,
            )

        self.assertEqual(result, ("answer", [{"chunk_id": "c-1"}]))
        self.assertEqual(
            pipeline.answer.call_args.args,
            (
                AnswerRequest(
                    SearchRequest("user-1", "question", 2),
                    AnswerOptions(3000, True, 3, 2048),
                ),
            ),
        )

    def test_rag_chat_maps_answer_pipeline_failure_to_http_500(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=1)
        pipeline = MagicMock()
        pipeline.answer.side_effect = RuntimeError("LLM chat completion failed.")

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_BASE_URL": "https://api.openai.com/v1",
                    "LLM_MODEL_NAME": "gpt-5.4-mini",
                },
                clear=True,
            ),
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ),
            patch(
                "routers.rags.build_existing_answer_pipeline",
                return_value=pipeline,
            ),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(rags.rag_chat(request))

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "LLM chat completion failed.")

    def test_rag_chat_passes_image_configuration_to_chat_worker(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=2)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_BASE_URL": "https://api.openai.com/v1",
                    "RAG_CHAT_ATTACH_IMAGES": "true",
                    "RAG_CHAT_MAX_IMAGES": "2",
                    "RAG_CHAT_MAX_IMAGE_SIDE": "1024",
                },
                clear=True,
            ),
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                return_value=("answer", []),
            ) as threadpool,
        ):
            response = asyncio.run(rags.rag_chat(request))

        self.assertEqual(
            threadpool.await_args.args,
            (rags._chat, "user-1", "question", 2, 3000, True, 2, 1024),
        )
        self.assertEqual(response, {"chat": "answer", "sources": []})

    def test_rag_chat_disables_images_for_custom_llm_without_vision_opt_in(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=2)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_BASE_URL": "http://llm.local/v1",
                    "RAG_CHAT_ATTACH_IMAGES": "true",
                },
                clear=True,
            ),
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                return_value=("answer", []),
            ) as threadpool,
        ):
            asyncio.run(rags.rag_chat(request))

        self.assertFalse(threadpool.await_args.args[5])

    def test_rag_chat_allows_images_for_custom_llm_with_vision_opt_in(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=2)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_BASE_URL": "http://llm.local/v1",
                    "RAG_CHAT_ATTACH_IMAGES": "true",
                    "RAG_CHAT_ALLOW_CUSTOM_VISION": "true",
                },
                clear=True,
            ),
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                return_value=("answer", []),
            ) as threadpool,
        ):
            asyncio.run(rags.rag_chat(request))

        self.assertTrue(threadpool.await_args.args[5])

    def test_rag_chat_rejects_noncanonical_custom_vision_boolean(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question")

        with (
            patch.dict(
                os.environ,
                {"RAG_CHAT_ALLOW_CUSTOM_VISION": "True"},
                clear=True,
            ),
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                return_value=("answer", []),
            ),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(rags.rag_chat(request))

        self.assertEqual(ctx.exception.status_code, 500)

    def test_rag_chat_rejects_noncanonical_image_attachment_boolean(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question")

        with (
            patch.dict(os.environ, {"RAG_CHAT_ATTACH_IMAGES": "True"}, clear=True),
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                return_value=("answer", []),
            ),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(rags.rag_chat(request))

        self.assertEqual(ctx.exception.status_code, 500)

    def test_rag_chat_rejects_nonpositive_image_limits(self):
        request = rags.RagChatRequest(user_uuid="user-1", question="question")

        for setting in ("RAG_CHAT_MAX_IMAGES", "RAG_CHAT_MAX_IMAGE_SIDE"):
            with self.subTest(setting=setting):
                with (
                    patch.dict(
                        os.environ,
                        {"RAG_CHAT_ATTACH_IMAGES": "true", setting: "0"},
                        clear=True,
                    ),
                    patch(
                        "routers.rags.run_in_threadpool",
                        new_callable=AsyncMock,
                        return_value=("answer", []),
                    ),
                ):
                    with self.assertRaises(HTTPException) as ctx:
                        asyncio.run(rags.rag_chat(request))

                self.assertEqual(ctx.exception.status_code, 500)

if __name__ == "__main__":
    unittest.main()
