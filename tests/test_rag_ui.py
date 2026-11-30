from pathlib import Path
import unittest


HTML_PATH = Path(__file__).resolve().parents[1] / "static" / "rag-demo.html"


class RagUiTest(unittest.TestCase):
    def test_upload_accepts_kordoc_formats_and_faq_csv(self):
        html = HTML_PATH.read_text(encoding="utf-8")

        for extension in (
            ".pdf", ".hwp", ".hwpx", ".hml", ".hwpml", ".xls",
            ".xlsx", ".docx", ".pptx", ".png", ".jpg", ".jpeg",
            ".webp", ".csv",
        ):
            self.assertIn(extension, html)
        self.assertNotIn(".txt,.md", html)

    def test_upload_ui_accepts_csv_and_formats_row_results_as_text(self):
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertIn(".csv", html)
        self.assertIn("text/csv", html)
        self.assertIn("function formatImportSummary(importResult)", html)
        self.assertIn("body.import", html)
        self.assertIn("총 ${importResult.total_rows}건", html)
        self.assertIn("성공 ${importResult.succeeded}건", html)
        self.assertIn("실패 ${importResult.failed}건", html)
        self.assertIn("${failure.row_number}행: ${failure.reason}", html)
        self.assertIn(
            "processingSummaryEl.textContent = formatImportSummary(body.import);",
            html,
        )
        self.assertNotIn("innerHTML", html)

    def test_upload_ui_formats_processing_summary_without_rendering_warning_details(self):
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertIn(
            '<p id="processingSummary" class="muted" aria-live="polite"></p>',
            html,
        )
        self.assertIn("function formatProcessingSummary(processing)", html)
        self.assertIn("body.processing", html)
        self.assertIn(
            "OCR 처리 ${processing.ocr_succeeded}/${processing.ocr_candidates}페이지",
            html,
        )
        self.assertIn(
            "추출 이미지 ${processing.assets_extracted}개",
            html,
        )
        self.assertIn("경고 ${processing.warning_count}개", html)
        self.assertIn('processingSummaryEl.textContent = "";', html)
        self.assertIn(
            "processingSummaryEl.textContent = "
            "formatProcessingSummary(body.processing);",
            html,
        )
        self.assertNotIn("processingSummaryEl.innerHTML", html)
        self.assertNotIn("processing.warnings", html)


if __name__ == "__main__":
    unittest.main()
