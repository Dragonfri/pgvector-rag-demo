from io import BytesIO
import unittest

from util.rag_pdf import (
    PdfElement,
    extract_pdf,
    extract_pdf_as_markdown,
    normalize_pdf_text,
    render_pdf_markdown,
)


def _pdf_with_scanned_and_text_pages() -> bytes:
    import fitz
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (900, 300), color="white")
    ImageDraw.Draw(image).text((24, 120), "Scanned page text", fill="black")
    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")

    document = fitz.open()
    scanned_page = document.new_page()
    scanned_page.insert_image(fitz.Rect(72, 72, 522, 222), stream=image_buffer.getvalue())
    text_page = document.new_page()
    text_page.insert_text(
        (72, 72),
        "This PDF text layer contains enough characters to avoid OCR rendering. " * 2,
    )
    raw_bytes = document.tobytes()
    document.close()
    return raw_bytes


def _pdf_with_image_and_table(*, include_captions: bool) -> bytes:
    import fitz
    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (178, 100), color=(40, 90, 180)).save(image_buffer, format="PNG")

    document = fitz.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(72, 72, 250, 172), stream=image_buffer.getvalue())
    if include_captions:
        page.insert_text((72, 188), "Measured accuracy across test conditions")

    for x in (72, 180, 300):
        page.draw_line((x, 300), (x, 360), color=(0, 0, 0), width=1)
    for y in (300, 330, 360):
        page.draw_line((72, y), (300, y), color=(0, 0, 0), width=1)
    page.insert_text((80, 320), "Model")
    page.insert_text((188, 320), "Latency")
    page.insert_text((80, 350), "Base")
    page.insert_text((188, 350), "42 ms")
    if include_captions:
        page.insert_text((72, 378), "Processing time by model")

    raw_bytes = document.tobytes()
    document.close()
    return raw_bytes


def _pdf_with_consecutive_composite_figures() -> bytes:
    import fitz
    from PIL import Image

    lower_image = BytesIO()
    upper_image = BytesIO()
    Image.new("RGB", (1000, 400), color=(40, 90, 180)).save(lower_image, format="PNG")
    Image.new("RGB", (1000, 400), color=(180, 60, 40)).save(upper_image, format="PNG")

    figure_11 = "Figure 11. " + (
        "Photoelectron transit time distributions from the whole photocathode. " * 3
    )
    figure_12 = "Figure 12. " + ("Incident photoelectron distribution on the MCP input face. " * 5)

    document = fitz.open()
    page = document.new_page(width=595, height=782)
    page.insert_image(fitz.Rect(72, 313, 554, 509), stream=lower_image.getvalue())
    page.insert_image(fitz.Rect(72, 50, 554, 250), stream=upper_image.getvalue())
    page.insert_textbox(fitz.Rect(156, 259, 554, 292), figure_11, fontsize=8)
    page.insert_textbox(fitz.Rect(156, 518, 554, 566), figure_12, fontsize=8)
    raw_bytes = document.tobytes()
    document.close()
    return raw_bytes


class RagPdfTest(unittest.TestCase):
    def test_extract_pdf_matches_consecutive_labeled_figures_by_vertical_order(self):
        conversion = extract_pdf(
            "paper.pdf",
            _pdf_with_consecutive_composite_figures(),
        )

        figures = {
            element.image_index: element
            for element in conversion.elements
            if element.source_type == "figure"
        }
        self.assertTrue(figures[1].caption.startswith("Figure 12."))
        self.assertTrue(figures[2].caption.startswith("Figure 11."))

    def test_extract_pdf_matches_unlabeled_image_and_table_captions(self):
        conversion = extract_pdf(
            "paper.pdf",
            _pdf_with_image_and_table(include_captions=True),
        )

        figure = next(element for element in conversion.elements if element.source_type == "figure")
        table = next(element for element in conversion.elements if element.source_type == "table")
        self.assertEqual(figure.caption, "Measured accuracy across test conditions")
        self.assertEqual(table.caption, "Processing time by model")
        self.assertIn("Caption: Measured accuracy across test conditions", conversion.markdown)
        self.assertIn("Caption: Processing time by model", conversion.markdown)

    def test_extract_pdf_keeps_generated_caption_fallbacks(self):
        conversion = extract_pdf(
            "paper.pdf",
            _pdf_with_image_and_table(include_captions=False),
        )

        figure = next(element for element in conversion.elements if element.source_type == "figure")
        table = next(element for element in conversion.elements if element.source_type == "table")
        self.assertEqual(figure.caption, "Figure 1 on page 1")
        self.assertEqual(table.caption, "Table 1 on page 1")

    def test_extract_pdf_renders_only_low_text_pages_as_ocr_candidates(self):
        raw_bytes = _pdf_with_scanned_and_text_pages()

        conversion = extract_pdf(
            "paper.pdf",
            raw_bytes,
            collect_ocr_candidates=True,
            ocr_min_text_chars=80,
            ocr_render_dpi=150,
        )

        self.assertEqual([candidate.page for candidate in conversion.ocr_candidates], [1])
        self.assertTrue(conversion.ocr_candidates[0].image_png.startswith(b"\x89PNG"))
        self.assertEqual(conversion.ocr_candidates[0].text_char_count, 0)
        self.assertTrue(
            any(element.page == 2 and element.source_type == "text" for element in conversion.elements)
        )

    def test_extract_pdf_skips_ocr_rendering_when_candidate_collection_is_disabled(self):
        conversion = extract_pdf(
            "paper.pdf",
            _pdf_with_scanned_and_text_pages(),
            collect_ocr_candidates=False,
        )

        self.assertEqual(conversion.ocr_candidates, ())

    def test_extract_pdf_rejects_nonpositive_ocr_configuration(self):
        raw_bytes = _pdf_with_scanned_and_text_pages()

        with self.assertRaises(ValueError):
            extract_pdf("paper.pdf", raw_bytes, ocr_min_text_chars=0)
        with self.assertRaises(ValueError):
            extract_pdf("paper.pdf", raw_bytes, ocr_render_dpi=0)

    def test_extract_pdf_returns_embedded_image_asset_and_markdown_reference(self):
        import fitz
        from PIL import Image

        image_buffer = BytesIO()
        Image.new("RGB", (32, 24), color=(220, 30, 30)).save(image_buffer, format="PNG")

        document = fitz.open()
        page = document.new_page()
        page.insert_text((72, 72), "Figure test")
        page.insert_image(fitz.Rect(72, 100, 200, 196), stream=image_buffer.getvalue())
        raw_bytes = document.tobytes()
        document.close()

        conversion = extract_pdf(
            "paper.pdf",
            raw_bytes,
            asset_url_prefix="/rags/documents/document-1/assets",
        )

        self.assertEqual(len(conversion.assets), 1)
        asset = conversion.assets[0]
        self.assertEqual(asset.filename, "page-0001-image-001.png")
        self.assertEqual(asset.content_type, "image/png")
        self.assertEqual(asset.page, 1)
        self.assertEqual(asset.image_index, 1)
        self.assertEqual((asset.width, asset.height), (32, 24))
        self.assertTrue(asset.content.startswith(b"\x89PNG"))
        self.assertIn(
            "<!-- source_type=figure; page=1; section=unknown; image_index=1 -->",
            conversion.markdown,
        )
        self.assertIn(
            "![Figure 1 on page 1](/rags/documents/document-1/assets/page-0001-image-001.png)",
            conversion.markdown,
        )
        self.assertNotIn("OCR 및 Vision 설명은 아직 생성되지 않았습니다.", conversion.markdown)

    def test_normalize_pdf_text_merges_wrapped_body_lines(self):
        text = (
            "This paper proposes a lightweight and\n"
            "interpretable edge intelligence framework\n"
            "for medical IoT environments."
        )

        self.assertEqual(
            normalize_pdf_text(text),
            (
                "This paper proposes a lightweight and interpretable edge "
                "intelligence framework for medical IoT environments."
            ),
        )

    def test_normalize_pdf_text_preserves_paragraph_and_section_boundaries(self):
        text = (
            "Abstract\n"
            "This paper proposes a lightweight framework.\n"
            "The framework runs at the edge.\n\n"
            "1. Introduction\n"
            "This section explains the background.\n\n"
            "1.1 Motivation\n"
            "This section explains the motivation."
        )

        self.assertEqual(
            normalize_pdf_text(text),
            (
                "Abstract\n"
                "This paper proposes a lightweight framework.\n"
                "The framework runs at the edge.\n\n"
                "1. Introduction\n"
                "This section explains the background.\n\n"
                "1.1 Motivation\n"
                "This section explains the motivation."
            ),
        )

    def test_normalize_pdf_text_preserves_markdown_structures(self):
        text = (
            "Key points:\n"
            "- lightweight model\n"
            "- interpretable output\n\n"
            "| Model | Accuracy |\n"
            "| --- | --- |\n"
            "| Base | 91.0 |\n\n"
            "$$\n"
            "E = mc^2\n"
            "$$"
        )

        self.assertEqual(normalize_pdf_text(text), text)

    def test_normalize_pdf_text_joins_hyphenated_word(self):
        self.assertEqual(
            normalize_pdf_text("The model is inter-\npretable and lightweight."),
            "The model is interpretable and lightweight.",
        )

    def test_render_pdf_markdown_keeps_source_metadata_and_tables(self):
        markdown = render_pdf_markdown(
            "paper.pdf",
            [
                PdfElement(page=1, source_type="text", content="Abstract\nThis paper proposes RAG."),
                PdfElement(
                    page=2,
                    source_type="table",
                    content="| Model | Accuracy |\n| --- | --- |\n| Base | 91.0 |",
                    caption="Table 1 on page 2",
                ),
                PdfElement(
                    page=3,
                    source_type="figure",
                    content="이미지 1개가 감지되었습니다. OCR 또는 Vision 기반 이미지 설명은 후속 확장 단계에서 처리합니다.",
                ),
            ],
        )

        self.assertIn("# paper.pdf", markdown)
        self.assertIn("<!-- source_type=text; page=1; section=unknown -->", markdown)
        self.assertIn("## Page 2 - table", markdown)
        self.assertIn("Caption: Table 1 on page 2", markdown)
        self.assertIn("| Model | Accuracy |", markdown)
        self.assertIn("Vision 기반 이미지 설명은 후속 확장 단계", markdown)

    def test_extract_pdf_as_markdown_rejects_non_pdf_bytes(self):
        with self.assertRaises(ValueError) as ctx:
            extract_pdf_as_markdown("sample.pdf", b"not a pdf")

        self.assertIn("PDF 파일 형식", str(ctx.exception))

    def test_extract_pdf_as_markdown_extracts_simple_pdf_text(self):
        import fitz

        document = fitz.open()
        page = document.new_page()
        page.insert_text((72, 72), "RAG paper abstract")
        raw_bytes = document.tobytes()
        document.close()

        markdown = extract_pdf_as_markdown("paper.pdf", raw_bytes)

        self.assertIn("# paper.pdf", markdown)
        self.assertIn("## Page 1 - text", markdown)
        self.assertIn("RAG paper abstract", markdown)


if __name__ == "__main__":
    unittest.main()
