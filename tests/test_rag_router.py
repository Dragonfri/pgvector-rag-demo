import asyncio
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

from fastapi import UploadFile
from starlette.datastructures import Headers

from routers import rags
from util.rag_pdf import PdfAsset
from util.rag_text import ExtractedDocument


class RagRouterTest(unittest.TestCase):
    def test_document_asset_returns_stored_file(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        asset_path = Path("data/rag-assets") / document_id / "page-0001-image-001.png"

        with patch("routers.rags.get_document_asset_path", return_value=asset_path) as get_path:
            response = asyncio.run(
                rags.document_asset(document_id, "page-0001-image-001.png")
            )

        get_path.assert_called_once_with(document_id, "page-0001-image-001.png")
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
        extracted = ExtractedDocument(text="# paper.pdf\n\nPDF 본문", assets=(asset,))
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
            patch("routers.rags.uuid.uuid4", return_value=uuid.UUID(document_id)),
            patch("routers.rags.extract_document", return_value=extracted) as extractor,
            patch("routers.rags.split_text", return_value=["chunk"]),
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
        save_assets.assert_called_once_with(document_id, extracted.assets)
        self.assertEqual(insert_document.call_args.kwargs["document_id"], document_id)
        self.assertEqual(insert_document.call_args.kwargs["converted_markdown"], extracted.text)
        self.assertEqual(response, {"document": db_result})

    def test_create_document_deletes_assets_when_database_insert_fails(self):
        document_id = "12345678-1234-5678-1234-567812345678"
        extracted = ExtractedDocument(text="# paper.pdf\n\nPDF 본문", assets=())
        upload = UploadFile(
            file=BytesIO(b"%PDF-1.7"),
            filename="paper.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        )

        with (
            patch("routers.rags.uuid.uuid4", return_value=uuid.UUID(document_id)),
            patch("routers.rags.extract_document", return_value=extracted),
            patch("routers.rags.split_text", return_value=["chunk"]),
            patch("routers.rags.create_embedding", return_value=[0.0] * 1536),
            patch("routers.rags.save_document_assets"),
            patch("routers.rags.delete_document_assets") as delete_assets,
            patch("routers.rags.rag_db.insert_document", side_effect=RuntimeError("db failed")),
        ):
            with self.assertRaises(Exception):
                asyncio.run(rags.create_document("user-1", "Paper", upload))

        delete_assets.assert_called_once_with(document_id)


if __name__ == "__main__":
    unittest.main()
