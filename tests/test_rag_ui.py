from pathlib import Path
import unittest


HTML_PATH = Path(__file__).resolve().parents[1] / "static" / "rag-demo.html"


class RagUiTest(unittest.TestCase):
    def test_upload_ui_formats_processing_summary_without_rendering_warning_details(self):
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertIn(
            '<p id="processingSummary" class="muted" aria-live="polite"></p>',
            html,
        )
        self.assertIn("function formatProcessingSummary(processing)", html)
        self.assertIn("body.processing", html)
        self.assertIn(
            "OCR ${processing.ocr_succeeded}/${processing.ocr_candidates}페이지",
            html,
        )
        self.assertIn(
            "이미지 분석 ${processing.vision_succeeded}/${processing.vision_candidates}개",
            html,
        )
        self.assertIn(
            "작은 이미지 제외 ${processing.skipped_small_images}개",
            html,
        )
        self.assertIn(
            "중복 이미지 제외 ${processing.skipped_duplicate_images}개",
            html,
        )
        self.assertIn("한도 제외 ${processing.skipped_by_limit}개", html)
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
