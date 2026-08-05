import asyncio
from io import BytesIO
import os
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch
import uuid

from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from routers import rags
from util import rag_llm
from util.rag_chunks import RagChunkDraft
from util.rag_ingestion import EnrichedDocument, ProcessingSummary
from util.rag_pdf import PdfAsset
from util.rag_retrieval import RagImageInput


def _run_blocking_call_inline(function, *args, **kwargs):
    return function(*args, **kwargs)


class RagRouterTest(unittest.TestCase):
    def test_create_document_embeds_embedding_text_and_passes_structured_chunk_fields(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        enriched = EnrichedDocument(
            text="# paper.pdf\n\nclean body",
            assets=(),
            processing=ProcessingSummary(),
        )
        drafts = (
            RagChunkDraft("clean body", "clean body", "text"),
            RagChunkDraft(
                "![chart](/assets/chart.png)",
                "chart accuracy latency",
                "figure",
                page=2,
                image_index=1,
                asset_filename="page-0002-image-001.png",
            ),
        )

        with (
            patch("routers.rags.extract_and_enrich_document", return_value=enriched),
            patch("routers.rags.build_chunk_drafts", return_value=drafts) as build_chunks,
            patch("routers.rags.create_embedding", side_effect=[[0.0] * 1536, [1.0] * 1536]) as embedding,
            patch("routers.rags.save_document_assets"),
            patch("routers.rags.rag_db.insert_document", return_value={"document_id": document_id}) as insert_document,
        ):
            rags._create_document(
                "user-1",
                "Paper",
                "paper.pdf",
                "application/pdf",
                b"pdf",
                document_id,
                1000,
                1,
            )

        build_chunks.assert_called_once_with(enriched, chunk_size=1000, sentence_overlap=1)
        self.assertEqual(
            [call.args[0] for call in embedding.call_args_list],
            ["clean body", "chart accuracy latency"],
        )
        self.assertEqual(insert_document.call_args.kwargs["chunks"][1]["chunk_type"], "figure")
        self.assertEqual(
            insert_document.call_args.kwargs["chunks"][1]["asset_filename"],
            "page-0002-image-001.png",
        )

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
        asset = PdfAsset(
            filename="page-0001-image-001.png",
            content_type="image/png",
            content=b"png-content",
            page=1,
            image_index=1,
            width=32,
            height=24,
        )
        processing = ProcessingSummary(ocr_candidates=1, ocr_succeeded=1)
        enriched = EnrichedDocument(
            text="# paper.pdf\n\nOCR 본문",
            assets=(asset,),
            processing=processing,
        )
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

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.uuid.uuid4", return_value=uuid.UUID(document_id)),
            patch(
                "routers.rags.extract_and_enrich_document",
                return_value=enriched,
                create=True,
            ) as extractor,
            patch(
                "routers.rags.build_chunk_drafts",
                return_value=(RagChunkDraft("chunk", "chunk", "text"),),
            ),
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.save_document_assets") as save_assets,
            patch("routers.rags.rag_db.insert_document", return_value=db_result) as insert_document,
        ):
            response = asyncio.run(rags.create_document("user-1", "Paper", upload))

        extractor.assert_called_once_with(
            "paper.pdf",
            "application/pdf",
            b"%PDF-1.7",
            asset_url_prefix=f"/rags/documents/{document_id}/assets",
        )
        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_create_document")
        save_assets.assert_called_once_with(document_id, enriched.assets)
        self.assertEqual(insert_document.call_args.kwargs["document_id"], document_id)
        self.assertEqual(insert_document.call_args.kwargs["converted_markdown"], enriched.text)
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

    def test_create_document_deletes_assets_when_database_insert_fails(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        enriched = EnrichedDocument(
            text="# paper.pdf\n\nPDF 본문",
            assets=(),
            processing=ProcessingSummary(),
        )
        upload = UploadFile(
            file=BytesIO(b"%PDF-1.7"),
            filename="paper.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        )

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.uuid.uuid4", return_value=uuid.UUID(document_id)),
            patch(
                "routers.rags.extract_and_enrich_document",
                return_value=enriched,
                create=True,
            ),
            patch(
                "routers.rags.build_chunk_drafts",
                return_value=(RagChunkDraft("chunk", "chunk", "text"),),
            ),
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.save_document_assets"),
            patch("routers.rags.delete_document_assets") as delete_assets,
            patch("routers.rags.rag_db.insert_document", side_effect=RuntimeError("db failed")),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(rags.create_document("user-1", "Paper", upload))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_create_document")
        self.assertEqual(ctx.exception.status_code, 500)
        delete_assets.assert_called_once_with(document_id)

    def test_search_dispatches_embedding_and_vector_search_to_threadpool(self):
        chunks = [{"chunk_id": "chunk-1", "content": "matching evidence"}]
        request = rags.RagSearchRequest(user_uuid="user-1", query="question", top_k=1)

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks),
        ):
            response = asyncio.run(rags.search(request))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_search")
        self.assertEqual(response, {"chunks": chunks})

    def test_search_sanitizes_legacy_image_destination_before_api_response(self):
        leaked_chunks = [
            {
                "chunk_id": "chunk-1",
                "content": "![Chart](https://assets.example/chart.png?token=SECRET_TOKEN)",
                "embedding_text": "![Chart](https://assets.example/chart.png?token=SECRET_TOKEN)",
                "similarity": 0.91,
            }
        ]
        request = rags.RagSearchRequest(user_uuid="user-1", query="question", top_k=1)

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ),
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=leaked_chunks),
        ):
            response = asyncio.run(rags.search(request))

        source = response["chunks"][0]
        self.assertEqual(source["content"], "Chart")
        self.assertEqual(source["embedding_text"], "Chart")
        self.assertNotIn("assets.example", repr(response))
        self.assertNotIn("SECRET_TOKEN", repr(response))

    def test_search_uses_bounded_candidate_pool_before_deduplicating(self):
        chunks = [
            {
                "document_id": "doc-1",
                "page": 2,
                "image_index": 1,
                "content": "same figure",
                "similarity": 0.91,
            },
            {
                "document_id": "doc-1",
                "page": 2,
                "image_index": 1,
                "content": "same figure with another result",
                "similarity": 0.83,
            },
            {"content": "other evidence", "similarity": 0.8},
        ]

        with (
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks) as search_chunks,
        ):
            result = rags._search("user-1", "question", 2)

        search_chunks.assert_called_once_with("user-1", [0.0] * 1536, 15)
        self.assertEqual(result, [chunks[0], chunks[2]])

    def test_search_candidate_pool_is_capped_at_fifty(self):
        with (
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=[]) as search_chunks,
        ):
            rags._search("user-1", "question", 20)

        search_chunks.assert_called_once_with("user-1", [0.0] * 1536, 50)

    def test_chat_dispatches_embedding_search_and_llm_to_threadpool(self):
        chunks = [
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "page": 2,
                "image_index": 1,
                "content": "matching evidence",
            },
            {
                "chunk_id": "chunk-2",
                "document_id": "doc-1",
                "page": 2,
                "image_index": 1,
                "content": "duplicate matching evidence",
            },
        ]
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=1)

        with (
            patch(
                "routers.rags.run_in_threadpool",
                new_callable=AsyncMock,
                create=True,
                side_effect=_run_blocking_call_inline,
            ) as threadpool,
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks) as search_chunks,
            patch("routers.rags.build_rag_messages", return_value=[{"role": "user", "content": "question"}]),
            patch("routers.rags.create_chat_completion", return_value="answer") as chat_completion,
        ):
            response = asyncio.run(rags.rag_chat(request))

        threadpool.assert_awaited_once()
        self.assertEqual(threadpool.await_args.args[0].__name__, "_chat")
        search_chunks.assert_called_once_with("user-1", [0.0] * 1536, 15)
        chat_completion.assert_called_once()
        self.assertEqual(response, {"chat": "answer", "sources": chunks[:1]})


    def test_chat_loads_images_from_deduplicated_chunks_when_enabled(self):
        chunks = [
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "page": 2,
                "image_index": 1,
                "content": "first figure",
                "similarity": 0.91,
            },
            {
                "chunk_id": "chunk-2",
                "document_id": "doc-1",
                "page": 2,
                "image_index": 1,
                "content": "duplicate figure",
                "similarity": 0.83,
            },
            {
                "chunk_id": "chunk-3",
                "content": "supporting text",
                "similarity": 0.8,
            },
        ]
        selected_chunks = [chunks[0], chunks[2]]
        images = (
            RagImageInput(
                label="IMG1",
                source_number=1,
                content=b"png",
                content_type="image/png",
            ),
        )

        with (
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks),
            patch("routers.rags.load_retrieved_images", return_value=images) as load_images,
            patch("routers.rags.build_rag_messages", return_value=[{"role": "user", "content": "question"}]) as build_messages,
            patch("routers.rags.create_chat_completion", return_value="answer"),
        ):
            answer, sources = rags._chat(
                "user-1",
                "question",
                2,
                3000,
                attach_images=True,
                max_images=3,
                max_image_side=2048,
            )

        load_images.assert_called_once_with(selected_chunks, max_images=3, max_side=2048)
        build_messages.assert_called_once_with(
            "question",
            selected_chunks,
            max_context_chars=3000,
            images=images,
        )
        self.assertEqual(answer, "answer")
        self.assertEqual(sources, selected_chunks)
        self.assertNotIn("cG5n", repr(sources))

    def test_chat_skips_image_loader_when_attachment_is_disabled(self):
        chunks = [{"chunk_id": "chunk-1", "content": "matching evidence"}]

        with (
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks),
            patch("routers.rags.load_retrieved_images") as load_images,
            patch("routers.rags.build_rag_messages", return_value=[{"role": "user", "content": "question"}]) as build_messages,
            patch("routers.rags.create_chat_completion", return_value="answer"),
        ):
            rags._chat(
                "user-1",
                "question",
                1,
                3000,
                attach_images=False,
                max_images=3,
                max_image_side=2048,
            )

        load_images.assert_not_called()
        build_messages.assert_called_once_with(
            "question",
            chunks,
            max_context_chars=3000,
            images=(),
        )

    def test_chat_keeps_text_message_when_image_loader_returns_no_images(self):
        chunks = [{"chunk_id": "chunk-1", "content": "matching evidence"}]

        with (
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks),
            patch("routers.rags.load_retrieved_images", return_value=()) as load_images,
            patch("routers.rags.create_chat_completion", return_value="answer") as completion,
        ):
            rags._chat(
                "user-1",
                "question",
                1,
                3000,
                attach_images=True,
                max_images=3,
                max_image_side=2048,
            )

        load_images.assert_called_once_with(chunks, max_images=3, max_side=2048)
        self.assertIsInstance(completion.call_args.args[0][1]["content"], str)

    def test_rag_chat_hides_reflected_image_data_when_llm_request_fails(self):
        chunks = [{"chunk_id": "chunk-1", "content": "matching evidence"}]
        image = RagImageInput(
            label="IMG1",
            source_number=1,
            content=b"private image bytes",
            content_type="image/png",
        )
        request = rags.RagChatRequest(user_uuid="user-1", question="question", top_k=1)

        def call_llm(messages):
            return rag_llm.create_chat_completion(
                messages,
                client=_PayloadReflectingClient(),
            )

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
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.rag_db.search_chunks", return_value=chunks),
            patch("routers.rags.load_retrieved_images", return_value=(image,)),
            patch("routers.rags.create_chat_completion", side_effect=call_llm),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(rags.rag_chat(request))

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "LLM chat completion failed.")
        self.assertNotIn("data:image", ctx.exception.detail)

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

class _PayloadReflectingCompletions:
    def create(self, **kwargs):
        raise RuntimeError(repr(kwargs["messages"]))


class _PayloadReflectingClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": _PayloadReflectingCompletions()})()


if __name__ == "__main__":
    unittest.main()
