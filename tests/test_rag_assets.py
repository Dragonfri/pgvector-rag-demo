from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from util.rag_assets import (
    delete_document_assets,
    get_document_asset_path,
    save_document_assets,
)
from util.rag_pdf import PdfAsset


class RagAssetsTest(unittest.TestCase):
    def test_save_and_get_document_asset(self):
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

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            saved_paths = save_document_assets(document_id, [asset], root=root)

            expected_path = root / document_id / asset.filename
            self.assertEqual(saved_paths, [expected_path])
            self.assertEqual(expected_path.read_bytes(), b"png-content")
            self.assertEqual(
                get_document_asset_path(document_id, asset.filename, root=root),
                expected_path,
            )

    def test_asset_paths_reject_path_traversal(self):
        document_id = "12345678-1234-5678-1234-567812345678"

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            with self.assertRaises(ValueError):
                get_document_asset_path(document_id, "../secret.png", root=root)

    def test_delete_document_assets_removes_only_document_directory(self):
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

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            keep_file = root / "keep.txt"
            keep_file.write_text("keep", encoding="utf-8")
            save_document_assets(document_id, [asset], root=root)

            delete_document_assets(document_id, root=root)

            self.assertFalse((root / document_id).exists())
            self.assertEqual(keep_file.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
