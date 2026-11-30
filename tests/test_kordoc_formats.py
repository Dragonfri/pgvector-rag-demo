import unittest

from rag_pipeline.adapters.kordoc.errors import KordocDocumentError
from rag_pipeline.adapters.kordoc.formats import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    validate_document_source,
)
from rag_pipeline.core.models import SourceDocument


def source(filename: str, content_type: str, content: bytes) -> SourceDocument:
    return SourceDocument(
        "document",
        filename,
        filename,
        filename,
        content_type,
        content,
    )


class KordocFormatsTest(unittest.TestCase):
    def test_all_kordoc_formats_are_registered(self):
        self.assertEqual(
            SUPPORTED_DOCUMENT_EXTENSIONS,
            frozenset(
                {
                    ".pdf", ".hwp", ".hwpx", ".hml", ".hwpml",
                    ".xls", ".xlsx", ".docx", ".pptx",
                    ".png", ".jpg", ".jpeg", ".webp",
                }
            ),
        )

    def test_accepts_matching_mime_and_magic_families(self):
        cases = (
            ("a.pdf", "application/pdf", b" \n%PDF-1.7"),
            ("a.hwp", "application/x-hwp", bytes.fromhex("D0CF11E0A1B11AE1")),
            ("a.xls", "application/vnd.ms-excel", bytes.fromhex("D0CF11E0A1B11AE1")),
            ("a.hwpx", "application/zip", b"PK\x03\x04"),
            ("a.xlsx", "application/zip", b"PK\x05\x06"),
            ("a.docx", "application/zip", b"PK\x07\x08"),
            ("a.pptx", "application/zip", b"PK\x03\x04"),
            ("a.hwpml", "text/xml; charset=utf-8", b"\xef\xbb\xbf <?xml"),
            ("a.png", "image/png", b"\x89PNG\r\n\x1a\n"),
            ("a.jpg", "image/jpeg", b"\xff\xd8\xff"),
            ("a.webp", "image/webp", b"RIFF\x04\x00\x00\x00WEBP"),
        )
        for filename, content_type, content in cases:
            with self.subTest(filename=filename):
                self.assertEqual(
                    validate_document_source(source(filename, content_type, content)).extension,
                    "." + filename.rsplit(".", 1)[1],
                )

    def test_rejects_missing_filename_extension_mime_and_magic(self):
        cases = (
            SourceDocument("document", "x", "x", None, "application/pdf", b"%PDF-1.7"),
            source("a.txt", "text/plain", b"hello"),
            source("a.pdf", "image/png", b"%PDF-1.7"),
            source("a.pdf", "application/pdf", b"not a pdf"),
        )
        for value in cases:
            with self.subTest(filename=value.filename):
                with self.assertRaises(KordocDocumentError):
                    validate_document_source(value)

    def test_octet_stream_is_allowed_only_when_magic_matches(self):
        result = validate_document_source(
            source("a.hwpx", "application/octet-stream", b"PK\x03\x04")
        )
        self.assertEqual(result.kordoc_types, frozenset({"hwpx"}))


if __name__ == "__main__":
    unittest.main()
