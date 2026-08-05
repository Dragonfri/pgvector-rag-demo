import base64
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import uuid
from unittest.mock import MagicMock, call, patch

import db.rag as rag_db
from server import app
from util.rag_assets import delete_document_assets
from util.rag_vision import VisionResult


def _integration_embedding(_: str) -> list[float]:
    return [1.0] + [0.0] * 1535


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (1, 1), color=color).save(image_buffer, format="PNG")
    return image_buffer.getvalue()


def _pdf_with_embedded_images() -> bytes:
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Integration evidence for pgvector retrieval.")
    page.insert_image(
        fitz.Rect(72, 100, 92, 120),
        stream=_png_bytes((20, 120, 220)),
    )
    page.insert_image(
        fitz.Rect(100, 100, 120, 120),
        stream=_png_bytes((220, 80, 20)),
    )
    raw_bytes = document.tobytes()
    document.close()
    return raw_bytes


def _cleanup_test_user_documents(user_uuid: str, asset_root: Path) -> list[str]:
    connection = None
    cursor = None
    document_ids: list[str] = []
    cleanup_error: BaseException | None = None
    try:
        connection = rag_db.get_rag_db_connection()
        cursor = connection.cursor()
        cursor.execute(
            "DELETE FROM rag_documents WHERE user_uuid = %s RETURNING id",
            (user_uuid,),
        )
        document_ids = [str(row[0]) for row in cursor.fetchall()]
        connection.commit()
        cursor.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM rag_documents WHERE user_uuid = %s),
                (
                    SELECT COUNT(*)
                    FROM rag_chunks
                    WHERE document_id = ANY(%s::uuid[])
                )
            """,
            (user_uuid, document_ids),
        )
        remaining_documents, remaining_chunks = cursor.fetchone()
        if remaining_documents or remaining_chunks:
            raise AssertionError(
                f"Cleanup left {remaining_documents} documents and {remaining_chunks} chunks for {user_uuid}."
            )
    except BaseException as exc:
        cleanup_error = exc
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        if connection is not None:
            try:
                connection.close()
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc

    try:
        for document_id in document_ids:
            delete_document_assets(document_id, root=asset_root)
            if (asset_root / document_id).exists():
                raise AssertionError(f"Cleanup assets remain for {document_id}.")
    except BaseException as exc:
        if cleanup_error is None:
            cleanup_error = exc

    if cleanup_error is not None:
        raise cleanup_error
    return document_ids


class _FakeVisionAnalyzer:
    def __init__(self):
        self.figure_payloads: dict[tuple[int, int], bytes] = {}

    def analyze_figure(
        self,
        image_bytes: bytes,
        content_type: str,
        page: int,
        image_index: int,
    ) -> VisionResult:
        if not image_bytes:
            raise AssertionError("Fake Vision must receive the extracted image bytes.")
        if not content_type.startswith("image/"):
            raise AssertionError("Fake Vision must receive an image content type.")
        position = (page, image_index)
        if position in self.figure_payloads:
            raise AssertionError("Fake Vision must receive each figure exactly once.")
        self.figure_payloads[position] = image_bytes
        return VisionResult(
            kind="chart",
            description=f"Controlled visual evidence on page {page}, image {image_index}.",
        )


class _FakeChatCompletion:
    def __init__(self):
        self.image_payloads: list[bytes] = []

    def create(self, messages: list[dict[str, object]]) -> str:
        content = messages[1]["content"]
        if not isinstance(content, list):
            raise AssertionError("Retrieved figure input must use multimodal message content.")

        image_parts = [part for part in content if part.get("type") == "image_url"]
        if len(image_parts) != 1:
            raise AssertionError("Only the selected retrieved figure must be attached.")

        image_url = image_parts[0]["image_url"]
        if not isinstance(image_url, dict):
            raise AssertionError("Retrieved figure must use an image URL payload.")
        data_url = image_url.get("url")
        if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
            raise AssertionError("Retrieved figure must be encoded as an image data URL.")
        self.image_payloads.append(base64.b64decode(data_url.split(",", 1)[1]))
        return "controlled integration answer"


class RagIntegrationCleanupTest(unittest.TestCase):
    def test_cleanup_verifies_returned_document_ids_without_joining_deleted_documents(self):
        asset_root = Path("test-assets")
        connection = MagicMock()
        cursor = connection.cursor.return_value
        cursor.fetchall.return_value = [("document-one",), ("document-two",)]
        cursor.fetchone.return_value = (0, 0)

        with (
            patch.object(rag_db, "get_rag_db_connection", return_value=connection),
            patch.object(sys.modules[__name__], "delete_document_assets") as delete_assets,
        ):
            _cleanup_test_user_documents("integration-user", asset_root)

        self.assertIn("DELETE FROM rag_documents", cursor.execute.call_args_list[0].args[0])
        self.assertIn("RETURNING id", cursor.execute.call_args_list[0].args[0])
        self.assertEqual(cursor.execute.call_args_list[0].args[1], ("integration-user",))
        self.assertEqual(
            delete_assets.call_args_list,
            [
                call("document-one", root=asset_root),
                call("document-two", root=asset_root),
            ],
        )
        chunk_verification_query = cursor.execute.call_args_list[1].args[0]
        self.assertIn("rag_chunks", chunk_verification_query)
        self.assertNotIn("JOIN rag_documents", chunk_verification_query)
        self.assertIn("ANY(%s::uuid[])", chunk_verification_query)
        self.assertEqual(
            cursor.execute.call_args_list[1].args[1],
            ("integration-user", ["document-one", "document-two"]),
        )
        connection.commit.assert_called_once()
        cursor.close.assert_called_once()
        connection.close.assert_called_once()

    def test_cleanup_removes_returned_assets_when_database_cleanup_raises(self):
        asset_root = Path("test-assets")
        connection = MagicMock()
        cursor = connection.cursor.return_value
        cursor.fetchall.return_value = [("document-one",)]
        connection.commit.side_effect = RuntimeError("database cleanup failed")

        with (
            patch.object(rag_db, "get_rag_db_connection", return_value=connection),
            patch.object(sys.modules[__name__], "delete_document_assets") as delete_assets,
        ):
            with self.assertRaisesRegex(RuntimeError, "database cleanup failed"):
                _cleanup_test_user_documents("integration-user", asset_root)

        delete_assets.assert_called_once_with("document-one", root=asset_root)

    def test_cleanup_raises_asset_verification_failure_without_masking_test_body_failure(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value
        cursor.fetchall.return_value = [("document-one",)]
        cursor.fetchone.return_value = (0, 0)

        with TemporaryDirectory() as temporary_directory:
            asset_root = Path(temporary_directory)
            (asset_root / "document-one").mkdir()

            with (
                patch.object(rag_db, "get_rag_db_connection", return_value=connection),
                patch.object(sys.modules[__name__], "delete_document_assets"),
            ):
                with self.assertRaisesRegex(AssertionError, "Cleanup assets remain"):
                    _cleanup_test_user_documents("integration-user", asset_root)

                test_error: BaseException | None = None
                with self.assertRaisesRegex(AssertionError, "test body failed"):
                    try:
                        raise AssertionError("test body failed")
                    except BaseException as exc:
                        test_error = exc
                        raise
                    finally:
                        try:
                            _cleanup_test_user_documents("integration-user", asset_root)
                        except Exception:
                            if test_error is None:
                                raise


@unittest.skipUnless(
    os.getenv("RAG_RUN_INTEGRATION") == "1",
    "set RAG_RUN_INTEGRATION=1 to run PostgreSQL integration tests",
)
class RagPostgresqlIntegrationTest(unittest.TestCase):
    def test_upload_search_preview_and_chat_keep_structured_figure_metadata_and_attach_it(self):
        from starlette.testclient import TestClient

        user_uuid = f"integration-{uuid.uuid4()}"
        title = "Integration PDF"
        test_error: BaseException | None = None
        fake_vision = _FakeVisionAnalyzer()
        fake_chat = _FakeChatCompletion()

        with TemporaryDirectory() as temporary_directory:
            asset_root = Path(temporary_directory) / "assets"
            with (
                patch.dict(
                    os.environ,
                    {
                        "RAG_ASSET_DIR": str(asset_root),
                        "RAG_OCR_ENABLED": "false",
                        "RAG_VISION_ENABLED": "true",
                        "RAG_VISION_MIN_IMAGE_SIDE": "1",
                        "RAG_VISION_MIN_IMAGE_AREA": "1",
                        "RAG_CHAT_ATTACH_IMAGES": "true",
                        "RAG_CHAT_MAX_IMAGES": "1",
                        "RAG_CHAT_MAX_IMAGE_SIDE": "2048",
                        "LLM_BASE_URL": "https://api.openai.com/v1",
                    },
                    clear=False,
                ),
                patch("server.load_dotenv"),
                patch("util.rag_ingestion.OpenAIVisionAnalyzer", return_value=fake_vision),
                patch("routers.rags.create_embedding", side_effect=_integration_embedding),
                patch("routers.rags.create_chat_completion", side_effect=fake_chat.create),
            ):
                try:
                    with TestClient(app) as client:
                        upload_response = client.post(
                            "/rags/documents",
                            data={"user_uuid": user_uuid, "title": title},
                            files={
                                "file": (
                                    "integration.pdf",
                                    _pdf_with_embedded_images(),
                                    "application/pdf",
                                )
                            },
                        )
                        self.assertEqual(upload_response.status_code, 200, upload_response.text)
                        document_id = upload_response.json()["document"]["document_id"]
                        self.assertTrue((asset_root / document_id).is_dir())
                        self.assertTrue(any((asset_root / document_id).iterdir()))
                        self.assertEqual(len(fake_vision.figure_payloads), 2)

                        documents_response = client.get(
                            "/rags/documents",
                            params={"user_uuid": user_uuid},
                        )
                        self.assertEqual(documents_response.status_code, 200, documents_response.text)
                        self.assertEqual(documents_response.json()["documents"][0]["document_id"], document_id)

                        preview_response = client.get(
                            f"/rags/documents/{document_id}/preview",
                            params={"user_uuid": user_uuid},
                        )
                        self.assertEqual(preview_response.status_code, 200, preview_response.text)
                        self.assertIn(
                            "Integration evidence",
                            preview_response.json()["document"]["converted_markdown"],
                        )

                        search_response = client.post(
                            "/rags/search",
                            json={"user_uuid": user_uuid, "query": "integration evidence", "top_k": 5},
                        )
                        self.assertEqual(search_response.status_code, 200, search_response.text)
                        sources = search_response.json()["chunks"]
                        figure_sources = [
                            source for source in sources if source["chunk_type"] == "figure"
                        ]
                        self.assertEqual(len(figure_sources), 2)
                        self.assertEqual(
                            {
                                (source["page"], source["image_index"])
                                for source in figure_sources
                            },
                            set(fake_vision.figure_payloads),
                        )
                        for figure_source in figure_sources:
                            with self.subTest(figure_source=figure_source["chunk_id"]):
                                self.assertEqual(figure_source["document_id"], document_id)
                                self.assertIsNotNone(figure_source["page"])
                                self.assertIsNotNone(figure_source["image_index"])
                                self.assertIsNotNone(figure_source["asset_filename"])

                        connection = rag_db.get_rag_db_connection()
                        cursor = connection.cursor()
                        try:
                            cursor.execute(
                                """
                                SELECT chunk_type, asset_filename, embedding_text, page, image_index
                                FROM rag_chunks
                                WHERE document_id = %s::uuid
                                  AND chunk_type = 'figure'
                                """,
                                (document_id,),
                            )
                            figure_rows = cursor.fetchall()
                        finally:
                            cursor.close()
                            connection.close()

                        self.assertEqual(len(figure_rows), 2)
                        asset_filenames = set()
                        for chunk_type, asset_filename, embedding_text, page, image_index in figure_rows:
                            with self.subTest(asset_filename=asset_filename):
                                self.assertEqual(chunk_type, "figure")
                                self.assertIsNotNone(asset_filename)
                                self.assertIn("Controlled visual evidence", embedding_text)
                                self.assertNotIn("<!--", embedding_text)
                                self.assertNotIn("![", embedding_text)
                                self.assertIn((page, image_index), fake_vision.figure_payloads)
                                asset_filenames.add(asset_filename)

                        chat_response = client.post(
                            "/rags/chat",
                            json={"user_uuid": user_uuid, "question": "What is the evidence?", "top_k": 5},
                        )
                        self.assertEqual(chat_response.status_code, 200, chat_response.text)
                        self.assertEqual(chat_response.json()["chat"], "controlled integration answer")
                        chat_figure_sources = [
                            source
                            for source in chat_response.json()["sources"]
                            if source["chunk_type"] == "figure"
                        ]
                        self.assertEqual(len(chat_figure_sources), 2)
                        self.assertEqual(
                            {source["asset_filename"] for source in chat_figure_sources},
                            asset_filenames,
                        )
                        selected_source = chat_figure_sources[0]
                        selected_position = (
                            selected_source["page"],
                            selected_source["image_index"],
                        )
                        expected_payload = fake_vision.figure_payloads[selected_position]
                        excluded_payloads = [
                            payload
                            for position, payload in fake_vision.figure_payloads.items()
                            if position != selected_position
                        ]
                        self.assertEqual(fake_chat.image_payloads, [expected_payload])
                        for payload in excluded_payloads:
                            self.assertNotIn(payload, fake_chat.image_payloads)
                except BaseException as exc:
                    test_error = exc
                    raise
                finally:
                    try:
                        deleted_document_ids = _cleanup_test_user_documents(user_uuid, asset_root)
                    except Exception as cleanup_error:
                        if test_error is None:
                            raise
                        print(
                            f"Integration cleanup failed without masking the test failure: {cleanup_error!r}",
                            file=sys.stderr,
                        )


if __name__ == "__main__":
    unittest.main()
