from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import uuid
from unittest.mock import patch

import db.rag as rag_db
from server import app
from util.rag_assets import delete_document_assets


def _integration_embedding(_: str) -> list[float]:
    return [1.0] + [0.0] * 1535


def _pdf_with_embedded_image() -> bytes:
    import fitz
    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (1, 1), color=(20, 120, 220)).save(image_buffer, format="PNG")
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Integration evidence for pgvector retrieval.")
    page.insert_image(fitz.Rect(72, 100, 92, 120), stream=image_buffer.getvalue())
    raw_bytes = document.tobytes()
    document.close()
    return raw_bytes


@unittest.skipUnless(
    os.getenv("RAG_RUN_INTEGRATION") == "1",
    "set RAG_RUN_INTEGRATION=1 to run PostgreSQL integration tests",
)
class RagPostgresqlIntegrationTest(unittest.TestCase):
    def _delete_document(self, document_id: str) -> None:
        connection = rag_db.get_rag_db_connection()
        cursor = connection.cursor()
        try:
            cursor.execute("DELETE FROM rag_documents WHERE id = %s", (document_id,))
            connection.commit()
        finally:
            cursor.close()
            connection.close()

    def test_upload_search_preview_and_chat_use_real_postgresql_and_cleanup_assets(self):
        from starlette.testclient import TestClient

        user_uuid = f"integration-{uuid.uuid4()}"
        title = "Integration PDF"
        document_id = None

        with TemporaryDirectory() as temporary_directory:
            asset_root = Path(temporary_directory) / "assets"
            with (
                patch.dict(os.environ, {"RAG_ASSET_DIR": str(asset_root)}, clear=False),
                patch("routers.rags.create_embedding", side_effect=_integration_embedding),
                patch("routers.rags.create_chat_completion", return_value="controlled integration answer"),
            ):
                try:
                    with TestClient(app) as client:
                        upload_response = client.post(
                            "/rags/documents",
                            data={"user_uuid": user_uuid, "title": title},
                            files={
                                "file": (
                                    "integration.pdf",
                                    _pdf_with_embedded_image(),
                                    "application/pdf",
                                )
                            },
                        )
                        self.assertEqual(upload_response.status_code, 200, upload_response.text)
                        document_id = upload_response.json()["document"]["document_id"]
                        self.assertTrue((asset_root / document_id).is_dir())
                        self.assertTrue(any((asset_root / document_id).iterdir()))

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
                            json={"user_uuid": user_uuid, "query": "integration evidence", "top_k": 1},
                        )
                        self.assertEqual(search_response.status_code, 200, search_response.text)
                        self.assertEqual(search_response.json()["chunks"][0]["document_id"], document_id)

                        chat_response = client.post(
                            "/rags/chat",
                            json={"user_uuid": user_uuid, "question": "What is the evidence?", "top_k": 1},
                        )
                        self.assertEqual(chat_response.status_code, 200, chat_response.text)
                        self.assertEqual(chat_response.json()["chat"], "controlled integration answer")
                        self.assertEqual(chat_response.json()["sources"][0]["document_id"], document_id)
                finally:
                    if document_id is not None:
                        self._delete_document(document_id)
                        delete_document_assets(document_id, root=asset_root)
                        self.assertFalse((asset_root / document_id).exists())


if __name__ == "__main__":
    unittest.main()
