import unittest

from util.rag_chunks import build_chunk_drafts, sanitize_rag_text
from util.rag_ingestion import EnrichedDocument, ProcessingSummary
from util.rag_pdf import PdfAsset, PdfElement


class RagChunksTest(unittest.TestCase):
    def test_text_chunks_end_at_sentence_boundaries_with_overlap(self):
        drafts = build_chunk_drafts(
            EnrichedDocument(
                text="First sentence. Second sentence is longer. Third sentence.",
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=38,
            sentence_overlap=1,
        )

        self.assertTrue(all(draft.chunk_type == "text" for draft in drafts))
        self.assertTrue(drafts[0].content.endswith("."))
        self.assertIn("Second sentence is longer.", drafts[0].content)
        self.assertTrue(drafts[1].content.startswith("Second sentence is longer."))
        self.assertTrue(all(len(draft.content) <= (2 * 38) + 1 for draft in drafts))

    def test_text_chunks_do_not_emit_overlap_without_a_following_sentence(self):
        drafts = build_chunk_drafts(
            EnrichedDocument(
                text="One. Two.",
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=8,
        )

        self.assertEqual([draft.content for draft in drafts], ["One. Two."])

    def test_text_chunks_reject_sentence_overlap_above_one(self):
        document = EnrichedDocument(
            text="One. Two.",
            assets=(),
            processing=ProcessingSummary(),
        )

        with self.assertRaisesRegex(ValueError, "sentence_overlap"):
            build_chunk_drafts(document, chunk_size=8, sentence_overlap=2)

    def test_text_chunks_split_after_closing_quotes(self):
        drafts = build_chunk_drafts(
            EnrichedDocument(
                text='"Done." Next.',
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=7,
            sentence_overlap=0,
        )

        self.assertEqual(
            [draft.content for draft in drafts],
            ['"Done."', "Next."],
        )

    def test_text_chunks_split_at_korean_chinese_and_japanese_endings(self):
        drafts = build_chunk_drafts(
            EnrichedDocument(
                text="한글。中文！日本。次文！",
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=3,
            sentence_overlap=0,
        )

        self.assertEqual(
            [draft.content for draft in drafts],
            ["한글。", "中文！", "日本。", "次文！"],
        )

    def test_text_chunks_preserve_nonwhitespace_text_across_line_breaks(self):
        text = "Opening line without a terminator\nHe said \"Done.\"\n다음 문장입니다。끝입니다！"
        drafts = build_chunk_drafts(
            EnrichedDocument(
                text=text,
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=1,
            sentence_overlap=0,
        )

        self.assertEqual(
            "".join(character for draft in drafts for character in draft.content if not character.isspace()),
            "".join(character for character in text if not character.isspace()),
        )

    def test_sanitizer_removes_structural_markdown_image_destinations(self):
        fixtures = (
            (
                "balanced parentheses",
                "Before ![Latency chart](https://assets.example/chart_(final).png?token=SECRET_TOKEN) after.",
                "Latency chart",
            ),
            (
                "escaped syntax",
                r"Before \![Escaped \[chart\]](https://assets.example/chart\(final\).png?token=SECRET_TOKEN) after.",
                "Escaped [chart]",
            ),
            (
                "angle bracket destination",
                "Before ![Angle chart](<https://assets.example/chart (final).png?token=SECRET_TOKEN>) after.",
                "Angle chart",
            ),
            (
                "full reference image",
                "Before ![Reference chart][chart-ref] after.\n\n"
                "[chart-ref]: https://assets.example/chart.png?token=SECRET_TOKEN",
                "Reference chart",
            ),
            (
                "collapsed reference image",
                "Before ![Collapsed chart][] after.\n\n"
                "[Collapsed chart]: <https://assets.example/chart.png?token=SECRET_TOKEN>",
                "Collapsed chart",
            ),
            (
                "shortcut reference image",
                "Before ![Shortcut chart] after.\n\n"
                "[Shortcut chart]: https://assets.example/chart.png?token=SECRET_TOKEN",
                "Shortcut chart",
            ),
        )

        for name, source, alt_text in fixtures:
            with self.subTest(name=name):
                sanitized = sanitize_rag_text(source)
                self.assertIn(alt_text, sanitized)
                self.assertNotIn("assets.example", sanitized)
                self.assertNotIn("SECRET_TOKEN", sanitized)
                self.assertNotIn("![", sanitized)

    def test_sanitizer_removes_real_html_source_comment_fixture(self):
        source = (
            "Caption: latency comparison.\n"
            "<!-- source_type=vision; page=3; image_index=2; kind=chart -->\n"
            "OCR: 42 ms"
        )

        sanitized = sanitize_rag_text(source)

        self.assertEqual(sanitized, "Caption: latency comparison.\n\nOCR: 42 ms")
        self.assertNotIn("source_type", sanitized)

    def test_sanitizer_preserves_malformed_markup_and_following_evidence(self):
        fixtures = (
            "Before <!-- unterminated comment\nEvidence remains.",
            "Before ![Chart](https://assets.example/unclosed\nEvidence remains.",
            "Before ![Chart](https://assets.example/unclosed\nEvidence remains.)",
            "Before ![Chart][unclosed-reference\nEvidence remains.",
            "Before ![Chart][unclosed-reference\nEvidence remains.]",
        )

        for source in fixtures:
            with self.subTest(source=source):
                sanitized = sanitize_rag_text(source)
                self.assertEqual(sanitized, source)
                self.assertIn("Evidence remains.", sanitized)

    def test_chunk_builder_sanitizes_display_and_embedding_text(self):
        document = EnrichedDocument(
            text=(
                "Chart: ![Latency](https://assets.example/chart.png?token=SECRET_TOKEN).\n"
                "<!-- source_type=figure; page=1; image_index=1 -->"
            ),
            assets=(),
            processing=ProcessingSummary(),
        )

        draft = build_chunk_drafts(document, chunk_size=200)[0]

        for value in (draft.content, draft.embedding_text):
            self.assertIn("Latency", value)
            self.assertNotIn("assets.example", value)
            self.assertNotIn("SECRET_TOKEN", value)
            self.assertNotIn("source_type", value)

    def test_long_unpunctuated_text_is_split_at_whitespace_with_bounded_chunks(self):
        text = " ".join(f"word{index}" for index in range(30))

        drafts = build_chunk_drafts(
            EnrichedDocument(text=text, assets=(), processing=ProcessingSummary()),
            chunk_size=32,
        )

        self.assertGreater(len(drafts), 1)
        self.assertTrue(all(len(draft.content) <= 32 for draft in drafts))
        self.assertEqual(" ".join(draft.content for draft in drafts), text)

    def test_single_overlong_token_uses_bounded_fallback(self):
        text = "x" * 73

        drafts = build_chunk_drafts(
            EnrichedDocument(text=text, assets=(), processing=ProcessingSummary()),
            chunk_size=16,
        )

        self.assertTrue(all(len(draft.content) <= 16 for draft in drafts))
        self.assertEqual("".join(draft.content for draft in drafts), text)

    def test_overlong_sentence_does_not_emit_an_overlap_only_duplicate(self):
        text = "First sentence. " + " ".join(f"word{index}" for index in range(20))

        drafts = build_chunk_drafts(
            EnrichedDocument(text=text, assets=(), processing=ProcessingSummary()),
            chunk_size=15,
            sentence_overlap=1,
        )

        self.assertEqual(
            sum(draft.content.count("First sentence.") for draft in drafts),
            1,
        )

    def test_figure_without_vision_or_page_text_uses_searchable_fallback(self):
        asset = PdfAsset(
            filename="page-0004-image-001.png",
            content_type="image/png",
            content=b"image",
            page=4,
            image_index=1,
            width=200,
            height=200,
        )
        document = EnrichedDocument(
            text="# paper.pdf",
            assets=(asset,),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=4,
                    source_type="figure",
                    content="![Figure 1 on page 4](/rags/documents/page-0004-image-001.png)",
                    caption="Figure 1 on page 4",
                    image_index=1,
                ),
                PdfElement(
                    page=4,
                    source_type="vision",
                    content="",
                    image_index=1,
                ),
            ),
        )

        figure = build_chunk_drafts(document, chunk_size=80)[0]

        self.assertEqual(figure.content, "Figure 1 on page 4")
        self.assertEqual(figure.embedding_text, "Figure 1 on page 4")
        self.assertEqual(figure.asset_filename, asset.filename)

    def test_figure_caption_precedes_vision_and_page_context(self):
        asset = PdfAsset(
            filename="page-0004-image-001.png",
            content_type="image/png",
            content=b"image",
            page=4,
            image_index=1,
            width=200,
            height=200,
        )
        document = EnrichedDocument(
            text="# paper.pdf",
            assets=(asset,),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=4,
                    source_type="text",
                    content="주변 본문은 실험 조건을 설명합니다.",
                ),
                PdfElement(
                    page=4,
                    source_type="figure",
                    content="![Figure 1 on page 4](/rags/documents/page-0004-image-001.png)",
                    caption="문서 작성자의 성능 비교",
                    image_index=1,
                ),
                PdfElement(
                    page=4,
                    source_type="vision",
                    content="AI 분석: 막대의 높이를 비교합니다.",
                    image_index=1,
                ),
            ),
        )

        figure = next(
            draft
            for draft in build_chunk_drafts(document, chunk_size=300)
            if draft.chunk_type == "figure"
        )

        self.assertTrue(figure.content.startswith("Caption: 문서 작성자의 성능 비교"))
        self.assertTrue(figure.embedding_text.startswith("Caption: 문서 작성자의 성능 비교"))
        self.assertLess(
            figure.embedding_text.index("문서 작성자의 성능 비교"),
            figure.embedding_text.index("AI 분석"),
        )

    def test_split_table_chunks_repeat_caption_first_and_remain_bounded(self):
        table_header = "| Model | Latency |\n| --- | --- |"
        table_rows = (
            "| Alpha | 10 milliseconds |",
            "| Beta | 20 milliseconds |",
            "| Gamma | 30 milliseconds |",
            "| Delta | 40 milliseconds |",
        )
        document = EnrichedDocument(
            text="# paper.pdf",
            assets=(),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=2,
                    source_type="table",
                    content="\n".join((table_header, *table_rows)),
                    caption="모델별 처리 시간",
                ),
            ),
        )
        chunk_size = 100

        table_drafts = [
            draft
            for draft in build_chunk_drafts(document, chunk_size=chunk_size)
            if draft.chunk_type == "table"
        ]

        self.assertGreater(len(table_drafts), 1)
        self.assertTrue(
            all(draft.content.startswith("Caption: 모델별 처리 시간") for draft in table_drafts)
        )
        self.assertTrue(
            all(
                draft.embedding_text.startswith("Caption: 모델별 처리 시간")
                for draft in table_drafts
            )
        )
        self.assertTrue(all(len(draft.content) <= chunk_size for draft in table_drafts))
        self.assertTrue(
            all(len(draft.embedding_text) <= chunk_size for draft in table_drafts)
        )

    def test_table_with_empty_data_row_uses_headers_for_embedding_text(self):
        document = EnrichedDocument(
            text="",
            assets=(),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=1,
                    source_type="table",
                    content="| Name | Value |\n| --- | --- |\n|  |  |",
                ),
            ),
        )
        drafts = build_chunk_drafts(document, chunk_size=800)
        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].embedding_text, "Name; Value")

    def test_empty_figure_alt_still_emits_asset_chunk(self):
        asset = PdfAsset(
            filename="page-0002-image-001.png",
            content_type="image/png",
            content=b"image",
            page=2,
            image_index=1,
            width=200,
            height=200,
        )
        document = EnrichedDocument(
            text="# paper.pdf",
            assets=(asset,),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=2,
                    source_type="figure",
                    content="![](/rags/documents/page-0002-image-001.png)",
                    image_index=1,
                ),
            ),
        )

        drafts = build_chunk_drafts(document, chunk_size=80)

        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].chunk_type, "figure")
        self.assertEqual(drafts[0].asset_filename, asset.filename)
        self.assertIn("Figure asset on page 2, image 1.", drafts[0].content)

    def test_figure_and_oversized_table_rows_remain_bounded(self):
        asset = PdfAsset(
            filename="page-0003-image-001.png",
            content_type="image/png",
            content=b"image",
            page=3,
            image_index=1,
            width=200,
            height=200,
        )
        header = "| Name | Description |\n| --- | --- |"
        document = EnrichedDocument(
            text="# paper.pdf",
            assets=(asset,),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=2,
                    source_type="table",
                    content=header + "\n| sample | " + ("long value " * 30) + "|",
                ),
                PdfElement(
                    page=3,
                    source_type="figure",
                    content="![Chart](/rags/documents/page-0003-image-001.png)",
                    image_index=1,
                ),
                PdfElement(
                    page=3,
                    source_type="vision",
                    content="visual evidence " * 30,
                    image_index=1,
                ),
            ),
        )

        drafts = build_chunk_drafts(document, chunk_size=96)
        table_drafts = [draft for draft in drafts if draft.chunk_type == "table"]
        figure_drafts = [draft for draft in drafts if draft.chunk_type == "figure"]

        self.assertGreater(len(table_drafts), 1)
        self.assertTrue(all(draft.content.startswith(header) for draft in table_drafts))
        self.assertTrue(all(len(draft.content) <= 96 for draft in table_drafts))
        self.assertTrue(all(len(draft.embedding_text) <= 96 for draft in table_drafts))
        self.assertEqual(len(figure_drafts), 1)
        self.assertLessEqual(len(figure_drafts[0].content), 96)
        self.assertLessEqual(len(figure_drafts[0].embedding_text), 96)
        self.assertEqual(figure_drafts[0].asset_filename, asset.filename)

    def test_pdf_chunks_keep_table_rows_and_join_figure_with_vision(self):
        table_header = "| System | Result |\n| --- | --- |"
        table_rows = (
            "| System A | Reliable result |",
            "| System B | Repeatable result |",
            "| System C | Detailed result |",
            "| System D | Comparable result |",
        )
        figure_asset = PdfAsset(
            filename="page-0006-image-002.png",
            content_type="image/png",
            content=b"image",
            page=6,
            image_index=2,
            width=200,
            height=200,
        )
        document = EnrichedDocument(
            text="# paper.pdf",
            assets=(figure_asset,),
            processing=ProcessingSummary(),
            elements=(
                PdfElement(
                    page=6,
                    source_type="text",
                    content="The nearby discussion compares CE versus TTS outcomes.",
                ),
                PdfElement(
                    page=5,
                    source_type="table",
                    content="\n".join((table_header, *table_rows)),
                    caption="Table 1 on page 5",
                ),
                PdfElement(
                    page=6,
                    source_type="figure",
                    content=(
                        "![Figure 2 on page 6]"
                        "(/rags/documents/page-0006-image-002.png)"
                    ),
                    caption="Figure 2 on page 6",
                    image_index=2,
                ),
                PdfElement(
                    page=6,
                    source_type="vision",
                    content="CE versus TTS is shown in the comparison chart.",
                    image_index=2,
                ),
            ),
        )

        drafts = build_chunk_drafts(document, chunk_size=105)

        figure = next(draft for draft in drafts if draft.chunk_type == "figure")
        self.assertEqual(figure.page, 6)
        self.assertEqual(figure.image_index, 2)
        self.assertEqual(figure.asset_filename, "page-0006-image-002.png")
        self.assertIn("CE versus TTS", figure.embedding_text)
        self.assertNotIn("<!-- source_type", figure.embedding_text)
        self.assertNotIn("/rags/documents/", figure.embedding_text)
        self.assertEqual(len([draft for draft in drafts if draft.chunk_type == "figure"]), 1)

        table_drafts = [draft for draft in drafts if draft.chunk_type == "table"]
        self.assertGreaterEqual(len(table_drafts), 2)
        table_prefix = f"Table 1 on page 5\n{table_header}"
        self.assertTrue(all(draft.content.startswith(table_prefix) for draft in table_drafts))
        self.assertEqual(
            [line for draft in table_drafts for line in draft.content.splitlines()[3:]],
            list(table_rows),
        )
        embedding_rows = [
            line
            for draft in table_drafts
            for line in draft.embedding_text.splitlines()[1:]
        ]
        self.assertTrue(
            all(draft.embedding_text.startswith("Table 1 on page 5") for draft in table_drafts)
        )
        self.assertEqual(
            embedding_rows,
            [
                "System: System A; Result: Reliable result",
                "System: System B; Result: Repeatable result",
                "System: System C; Result: Detailed result",
                "System: System D; Result: Comparable result",
            ],
        )
        self.assertTrue(all("|" not in draft.embedding_text for draft in table_drafts))
        self.assertTrue(all("---" not in draft.embedding_text for draft in table_drafts))


if __name__ == "__main__":
    unittest.main()
