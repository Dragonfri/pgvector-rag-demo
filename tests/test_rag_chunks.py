import unittest

from util.rag_chunks import build_chunk_drafts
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
                text='He said "Done." Next.',
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=1,
            sentence_overlap=0,
        )

        self.assertEqual(
            [draft.content for draft in drafts],
            ['He said "Done."', "Next."],
        )

    def test_text_chunks_split_at_korean_chinese_and_japanese_endings(self):
        drafts = build_chunk_drafts(
            EnrichedDocument(
                text="한국어 문장입니다. 다음입니다。中文结束！下一句？日本語です。次です！",
                assets=(),
                processing=ProcessingSummary(),
            ),
            chunk_size=1,
            sentence_overlap=0,
        )

        self.assertEqual(
            [draft.content for draft in drafts],
            ["한국어 문장입니다.", "다음입니다。", "中文结束！", "下一句？", "日本語です。", "次です！"],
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

        self.assertEqual(figure.content, "![Figure 1 on page 4](/rags/documents/page-0004-image-001.png)\n\nFigure asset on page 4, image 1.")
        self.assertEqual(figure.embedding_text, "Figure asset on page 4, image 1.")
        self.assertEqual(figure.asset_filename, asset.filename)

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

        drafts = build_chunk_drafts(document, chunk_size=70)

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
        self.assertTrue(all(draft.content.startswith(table_header) for draft in table_drafts))
        self.assertEqual(
            [line for draft in table_drafts for line in draft.content.splitlines()[2:]],
            list(table_rows),
        )


if __name__ == "__main__":
    unittest.main()
