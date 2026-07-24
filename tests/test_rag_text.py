import unittest
from unittest.mock import patch

from util.rag_pdf import PdfAsset, PdfConversion
from util.rag_text import extract_document, extract_text, split_text


class RagTextTest(unittest.TestCase):
    def test_extract_text_accepts_txt(self):
        text = extract_text("sample.txt", "text/plain", "hello rag".encode("utf-8"))
        self.assertEqual(text, "hello rag")

    def test_extract_text_rejects_csv_even_when_content_type_is_text_plain(self):
        with self.assertRaises(ValueError) as ctx:
            extract_text("sample.csv", "text/plain", b"a,b")
        self.assertIn("지원하지 않는 파일 형식", str(ctx.exception))

    def test_extract_text_accepts_pdf_via_markdown_converter(self):
        conversion = PdfConversion(markdown="# sample.pdf\n\nPDF 본문", assets=())
        with patch("util.rag_text.extract_pdf", return_value=conversion) as converter:
            text = extract_text("sample.pdf", "application/pdf", b"%PDF-1.7")

        converter.assert_called_once_with(
            "sample.pdf",
            b"%PDF-1.7",
            asset_url_prefix="rag-assets",
            collect_ocr_candidates=True,
            ocr_min_text_chars=80,
            ocr_render_dpi=150,
        )
        self.assertEqual(text, "# sample.pdf\n\nPDF 본문")

    def test_extract_document_returns_pdf_assets(self):
        asset = PdfAsset(
            filename="page-0001-image-001.png",
            content_type="image/png",
            content=b"png-content",
            page=1,
            image_index=1,
            width=32,
            height=24,
        )
        conversion = PdfConversion(markdown="# sample.pdf\n\nPDF 본문", assets=(asset,))

        with patch("util.rag_text.extract_pdf", return_value=conversion) as converter:
            extracted = extract_document(
                "sample.pdf",
                "application/pdf",
                b"%PDF-1.7",
                asset_url_prefix="/rags/documents/document-1/assets",
            )

        converter.assert_called_once_with(
            "sample.pdf",
            b"%PDF-1.7",
            asset_url_prefix="/rags/documents/document-1/assets",
            collect_ocr_candidates=True,
            ocr_min_text_chars=80,
            ocr_render_dpi=150,
        )
        self.assertEqual(extracted.text, "# sample.pdf\n\nPDF 본문")
        self.assertEqual(extracted.assets, (asset,))
        self.assertIs(extracted.pdf_conversion, conversion)

    def test_extract_document_for_pdf_preserves_conversion_markdown(self):
        conversion = PdfConversion(markdown="# sample.pdf\n\nPDF content", assets=())

        with patch("util.rag_text.extract_pdf", return_value=conversion):
            extracted = extract_document("sample.pdf", "application/pdf", b"%PDF-1.7")

        self.assertIs(extracted.pdf_conversion, conversion)
        self.assertEqual(extracted.text, conversion.markdown)

    def test_extract_document_passes_pdf_ocr_configuration_to_converter(self):
        conversion = PdfConversion(markdown="# sample.pdf\n\nPDF content", assets=())

        with patch("util.rag_text.extract_pdf", return_value=conversion) as converter:
            extract_document(
                "sample.pdf",
                "application/pdf",
                b"%PDF-1.7",
                pdf_collect_ocr_candidates=False,
                pdf_ocr_min_text_chars=120,
                pdf_ocr_render_dpi=200,
            )

        converter.assert_called_once_with(
            "sample.pdf",
            b"%PDF-1.7",
            asset_url_prefix="rag-assets",
            collect_ocr_candidates=False,
            ocr_min_text_chars=120,
            ocr_render_dpi=200,
        )

    def test_extract_document_returns_no_assets_for_text(self):
        extracted = extract_document("sample.txt", "text/plain", b"hello rag")

        self.assertEqual(extracted.text, "hello rag")
        self.assertEqual(extracted.assets, ())
        self.assertIsNone(extracted.pdf_conversion)

    def test_split_text_uses_overlap(self):
        chunks = split_text("abcdefghij", chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["abcd", "defg", "ghij"])

    def test_split_text_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_text("abc", chunk_size=3, overlap=3)


if __name__ == "__main__":
    unittest.main()
