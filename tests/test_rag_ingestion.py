from io import BytesIO
import os
import unittest
from unittest.mock import patch

from PIL import Image

from util.rag_ingestion import (
    EnrichedDocument,
    IngestionConfig,
    ProcessingSummary,
    extract_and_enrich_document,
)
from util.rag_images import PreparedImage
from util.rag_pdf import PdfAsset, PdfConversion, PdfElement, PdfOcrCandidate
from util.rag_text import ExtractedDocument
from util.rag_vision import VisionError, VisionResult


def _image_bytes(
    color: object,
    *,
    size: tuple[int, int] = (200, 200),
    mode: str = "RGB",
    image_format: str = "PNG",
) -> bytes:
    buffer = BytesIO()
    Image.new(mode, size, color=color).save(buffer, format=image_format)
    return buffer.getvalue()


def _asset(
    filename: str,
    content: bytes,
    *,
    page: int,
    image_index: int,
    width: int = 200,
    height: int = 200,
    content_type: str = "image/png",
) -> PdfAsset:
    return PdfAsset(
        filename=filename,
        content_type=content_type,
        content=content,
        page=page,
        image_index=image_index,
        width=width,
        height=height,
    )


def _figure(asset: PdfAsset) -> PdfElement:
    return PdfElement(
        page=asset.page,
        source_type="figure",
        content=f"![Figure {asset.image_index}](/assets/{asset.filename})",
        image_index=asset.image_index,
    )


def _extracted_pdf(
    *,
    assets: tuple[PdfAsset, ...] = (),
    ocr_candidates: tuple[PdfOcrCandidate, ...] = (),
    elements: tuple[PdfElement, ...] = (),
) -> ExtractedDocument:
    conversion = PdfConversion(
        filename="paper.pdf",
        markdown="# paper.pdf",
        assets=assets,
        elements=elements,
        ocr_candidates=ocr_candidates,
    )
    return ExtractedDocument(
        text=conversion.markdown,
        assets=assets,
        pdf_conversion=conversion,
    )


def _environment(**overrides: str) -> dict[str, str]:
    values = {
        "RAG_OCR_ENABLED": "true",
        "RAG_VISION_ENABLED": "true",
        "RAG_OCR_MIN_TEXT_CHARS": "80",
        "RAG_OCR_RENDER_DPI": "150",
        "RAG_OCR_MAX_PAGES": "30",
        "RAG_VISION_MIN_IMAGE_SIDE": "100",
        "RAG_VISION_MIN_IMAGE_AREA": "40000",
        "RAG_VISION_MAX_IMAGE_SIDE": "2048",
        "RAG_VISION_MAX_IMAGES": "40",
    }
    values.update(overrides)
    return values


class _FakeAnalyzer:
    def __init__(
        self,
        *,
        ocr_results: list[VisionResult | Exception] | None = None,
        vision_results: list[VisionResult | Exception] | None = None,
    ):
        self.ocr_results = list(ocr_results or [])
        self.vision_results = list(vision_results or [])
        self.calls: list[tuple[object, ...]] = []

    def analyze_ocr_page(self, image_png: bytes, page: int) -> VisionResult:
        self.calls.append(("ocr", page, image_png))
        result = (
            self.ocr_results.pop(0)
            if self.ocr_results
            else VisionResult(kind="scanned_page", ocr_text=f"OCR page {page}")
        )
        if isinstance(result, Exception):
            raise result
        return result

    def analyze_figure(
        self,
        image_bytes: bytes,
        content_type: str,
        page: int,
        image_index: int,
    ) -> VisionResult:
        self.calls.append(("vision", page, image_index, image_bytes, content_type))
        result = (
            self.vision_results.pop(0)
            if self.vision_results
            else VisionResult(kind="figure", description=f"Figure {image_index}")
        )
        if isinstance(result, Exception):
            raise result
        return result


class IngestionConfigTest(unittest.TestCase):
    def test_ingestion_config_uses_documented_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            config = IngestionConfig.from_env()

        self.assertTrue(config.ocr_enabled)
        self.assertTrue(config.vision_enabled)
        self.assertEqual(config.ocr_min_text_chars, 80)
        self.assertEqual(config.ocr_render_dpi, 150)
        self.assertEqual(config.ocr_max_pages, 30)
        self.assertEqual(config.vision_min_image_side, 100)
        self.assertEqual(config.vision_min_image_area, 40000)
        self.assertEqual(config.vision_max_image_side, 2048)
        self.assertEqual(config.vision_max_images, 40)

    def test_ingestion_config_accepts_only_exact_boolean_values(self):
        for name in ("RAG_OCR_ENABLED", "RAG_VISION_ENABLED"):
            for invalid in ("1", "yes", "TRUE", " false", "false "):
                with self.subTest(name=name, invalid=invalid), patch.dict(
                    os.environ, {name: invalid}, clear=True
                ):
                    with self.assertRaisesRegex(ValueError, name):
                        IngestionConfig.from_env()

        with patch.dict(
            os.environ,
            {"RAG_OCR_ENABLED": "false", "RAG_VISION_ENABLED": "true"},
            clear=True,
        ):
            config = IngestionConfig.from_env()

        self.assertFalse(config.ocr_enabled)
        self.assertTrue(config.vision_enabled)

    def test_ingestion_config_rejects_noninteger_and_nonpositive_values(self):
        names = (
            "RAG_OCR_MIN_TEXT_CHARS",
            "RAG_OCR_RENDER_DPI",
            "RAG_OCR_MAX_PAGES",
            "RAG_VISION_MIN_IMAGE_SIDE",
            "RAG_VISION_MIN_IMAGE_AREA",
            "RAG_VISION_MAX_IMAGE_SIDE",
            "RAG_VISION_MAX_IMAGES",
        )
        for name in names:
            for invalid in ("1.5", "abc", " 1", "+1", "0", "-1"):
                with self.subTest(name=name, invalid=invalid), patch.dict(
                    os.environ, {name: invalid}, clear=True
                ):
                    with self.assertRaisesRegex(ValueError, name):
                        IngestionConfig.from_env()

    def test_processing_summary_returns_a_detached_warning_list(self):
        summary = ProcessingSummary(
            ocr_candidates=1,
            ocr_succeeded=1,
            warnings=["경고"],
        )

        payload = summary.to_dict()
        payload["warnings"].append("변경")

        self.assertEqual(
            summary.to_dict(),
            {
                "ocr_candidates": 1,
                "ocr_succeeded": 1,
                "vision_candidates": 0,
                "vision_succeeded": 0,
                "skipped_small_images": 0,
                "skipped_duplicate_images": 0,
                "skipped_by_limit": 0,
                "warning_count": 1,
                "warnings": ["경고"],
            },
        )


class RagIngestionSelectionTest(unittest.TestCase):
    def test_filters_by_size_then_sha256_then_document_limit(self):
        valid = _image_bytes("red")
        duplicate = valid
        second_valid = _image_bytes("blue")
        over_limit = _image_bytes("green")
        assets = (
            _asset("small-side.png", _image_bytes("black"), page=1, image_index=1, width=99, height=500),
            _asset("small-area.png", _image_bytes("white"), page=1, image_index=2, width=100, height=399),
            _asset("valid.png", valid, page=2, image_index=1),
            _asset("duplicate.png", duplicate, page=2, image_index=2),
            _asset("second.png", second_valid, page=3, image_index=1),
            _asset("over-limit.png", over_limit, page=4, image_index=1),
        )
        analyzer = _FakeAnalyzer()
        extracted = _extracted_pdf(assets=assets, elements=tuple(map(_figure, assets)))

        with patch.dict(
            os.environ,
            _environment(RAG_OCR_ENABLED="false", RAG_VISION_MAX_IMAGES="2"),
            clear=True,
        ), patch("util.rag_ingestion.extract_document", return_value=extracted):
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual(
            [(call[1], call[2]) for call in analyzer.calls],
            [(2, 1), (3, 1)],
        )
        self.assertEqual(result.processing.vision_candidates, 2)
        self.assertEqual(result.processing.vision_succeeded, 2)
        self.assertEqual(result.processing.skipped_small_images, 2)
        self.assertEqual(result.processing.skipped_duplicate_images, 1)
        self.assertEqual(result.processing.skipped_by_limit, 1)

    def test_deduplicates_before_counting_images_over_the_limit(self):
        first = _image_bytes("red")
        second = _image_bytes("blue")
        assets = (
            _asset("first.png", first, page=1, image_index=1),
            _asset("second.png", second, page=1, image_index=2),
            _asset("second-copy.png", second, page=1, image_index=3),
        )
        extracted = _extracted_pdf(assets=assets, elements=tuple(map(_figure, assets)))
        analyzer = _FakeAnalyzer()

        with patch.dict(
            os.environ,
            _environment(RAG_OCR_ENABLED="false", RAG_VISION_MAX_IMAGES="1"),
            clear=True,
        ), patch("util.rag_ingestion.extract_document", return_value=extracted):
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual(len(analyzer.calls), 1)
        self.assertEqual(result.processing.skipped_by_limit, 1)
        self.assertEqual(result.processing.skipped_duplicate_images, 1)

    def test_applies_ocr_page_limit_before_calling_analyzer(self):
        candidates = tuple(
            PdfOcrCandidate(page=page, image_png=f"page-{page}".encode(), text_char_count=0)
            for page in range(1, 4)
        )
        extracted = _extracted_pdf(ocr_candidates=candidates)
        analyzer = _FakeAnalyzer()

        with patch.dict(
            os.environ,
            _environment(RAG_VISION_ENABLED="false", RAG_OCR_MAX_PAGES="2"),
            clear=True,
        ), patch("util.rag_ingestion.extract_document", return_value=extracted):
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual([call[:2] for call in analyzer.calls], [("ocr", 1), ("ocr", 2)])
        self.assertEqual(result.processing.ocr_candidates, 2)
        self.assertEqual(result.processing.ocr_succeeded, 2)
        self.assertEqual(result.processing.skipped_by_limit, 1)

    def test_prepares_transparent_png_and_opaque_jpeg_with_lanczos_downscale(self):
        transparent = _image_bytes(
            (255, 0, 0, 0),
            size=(400, 200),
            mode="RGBA",
        )
        opaque = _image_bytes(
            (0, 255, 0, 255),
            size=(200, 400),
            mode="CMYK",
            image_format="TIFF",
        )
        assets = (
            _asset("transparent.png", transparent, page=1, image_index=1, width=400, height=200),
            _asset(
                "opaque.tiff",
                opaque,
                page=1,
                image_index=2,
                width=200,
                height=400,
                content_type="image/tiff",
            ),
        )
        extracted = _extracted_pdf(assets=assets, elements=tuple(map(_figure, assets)))
        analyzer = _FakeAnalyzer()
        original_resize = Image.Image.resize

        with patch.dict(
            os.environ,
            _environment(
                RAG_OCR_ENABLED="false",
                RAG_VISION_MIN_IMAGE_SIDE="1",
                RAG_VISION_MIN_IMAGE_AREA="1",
                RAG_VISION_MAX_IMAGE_SIDE="100",
            ),
            clear=True,
        ), patch("util.rag_ingestion.extract_document", return_value=extracted), patch.object(
            Image.Image,
            "resize",
            autospec=True,
            side_effect=original_resize,
        ) as resize:
            extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        vision_calls = [call for call in analyzer.calls if call[0] == "vision"]
        self.assertEqual([call[4] for call in vision_calls], ["image/png", "image/jpeg"])
        expected = [
            ((100, 50), "RGBA"),
            ((50, 100), "RGB"),
        ]
        for call, (size, mode) in zip(vision_calls, expected):
            with Image.open(BytesIO(call[3])) as prepared:
                self.assertEqual(prepared.size, size)
                self.assertEqual(prepared.mode, mode)
        application_resize_calls = [
            call
            for call in resize.call_args_list
            if "resample" in call.kwargs
        ]
        self.assertEqual(len(application_resize_calls), 2)
        for call in application_resize_calls:
            self.assertIs(call.kwargs["resample"], Image.Resampling.LANCZOS)


class RagIngestionOrchestrationTest(unittest.TestCase):
    def test_passes_shared_prepared_image_to_vision_analyzer(self):
        asset = _asset("figure.png", _image_bytes("red"), page=1, image_index=1)
        extracted = _extracted_pdf(assets=(asset,), elements=(_figure(asset),))
        analyzer = _FakeAnalyzer()
        prepared = PreparedImage(b"prepared-image", "image/jpeg")

        with patch.dict(
            os.environ,
            _environment(RAG_OCR_ENABLED="false"),
            clear=True,
        ), patch("util.rag_ingestion.extract_document", return_value=extracted), patch(
            "util.rag_ingestion.prepare_image_for_model", return_value=prepared
        ):
            extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual(
            analyzer.calls,
            [("vision", 1, 1, b"prepared-image", "image/jpeg")],
        )

    def test_forwards_ocr_configuration_and_skips_rendering_when_disabled(self):
        extracted = ExtractedDocument(text="plain text", assets=())

        with patch.dict(
            os.environ,
            _environment(
                RAG_OCR_ENABLED="false",
                RAG_OCR_MIN_TEXT_CHARS="123",
                RAG_OCR_RENDER_DPI="200",
            ),
            clear=True,
        ), patch(
            "util.rag_ingestion.extract_document",
            return_value=extracted,
        ) as extract:
            result = extract_and_enrich_document(
                "notes.txt",
                "text/plain",
                b"plain text",
                "/assets",
            )

        extract.assert_called_once_with(
            "notes.txt",
            "text/plain",
            b"plain text",
            asset_url_prefix="/assets",
            pdf_collect_ocr_candidates=False,
            pdf_ocr_min_text_chars=123,
            pdf_ocr_render_dpi=200,
        )
        self.assertEqual(result, EnrichedDocument("plain text", (), ProcessingSummary()))

    def test_does_not_construct_analyzer_when_pdf_has_no_selected_targets(self):
        tiny = _asset(
            "tiny.png",
            _image_bytes("red"),
            page=1,
            image_index=1,
            width=50,
            height=50,
        )
        extracted = _extracted_pdf(assets=(tiny,), elements=(_figure(tiny),))

        with patch.dict(
            os.environ,
            _environment(RAG_OCR_ENABLED="false"),
            clear=True,
        ), patch(
            "util.rag_ingestion.extract_document",
            return_value=extracted,
        ), patch("util.rag_ingestion.OpenAIVisionAnalyzer") as analyzer_class:
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
            )

        analyzer_class.assert_not_called()
        self.assertEqual(result.processing.skipped_small_images, 1)

    def test_processes_ocr_candidates_before_figures(self):
        asset = _asset("figure.png", _image_bytes("red"), page=1, image_index=1)
        extracted = _extracted_pdf(
            assets=(asset,),
            ocr_candidates=(PdfOcrCandidate(1, b"page", 0),),
            elements=(_figure(asset),),
        )
        analyzer = _FakeAnalyzer()

        with patch.dict(os.environ, _environment(), clear=True), patch(
            "util.rag_ingestion.extract_document",
            return_value=extracted,
        ):
            extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual([call[0] for call in analyzer.calls], ["ocr", "vision"])

    def test_nonfatal_failure_warns_without_payload_and_continues(self):
        private_payload = "data:image/png;base64,PRIVATE"
        asset = _asset("figure.png", _image_bytes("red"), page=2, image_index=1)
        extracted = _extracted_pdf(
            assets=(asset,),
            ocr_candidates=(PdfOcrCandidate(1, b"page", 0),),
            elements=(_figure(asset),),
        )
        analyzer = _FakeAnalyzer(
            ocr_results=[VisionError(private_payload, fatal=False)],
            vision_results=[VisionResult(kind="chart", description="설명")],
        )

        with patch.dict(os.environ, _environment(), clear=True), patch(
            "util.rag_ingestion.extract_document",
            return_value=extracted,
        ):
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual([call[0] for call in analyzer.calls], ["ocr", "vision"])
        self.assertEqual(result.processing.ocr_succeeded, 0)
        self.assertEqual(result.processing.vision_succeeded, 1)
        self.assertEqual(result.processing.warnings, ["1페이지 OCR 분석에 실패했습니다."])
        self.assertNotIn(private_payload, result.text)
        self.assertNotIn(private_payload, result.processing.warnings[0])
        self.assertNotIn("source_type=ocr", result.text)
        self.assertIn("source_type=vision", result.text)

    def test_fatal_failure_records_one_warning_skips_remaining_work_and_stops(self):
        assets = (
            _asset("first.png", _image_bytes("red"), page=2, image_index=1),
            _asset("second.png", _image_bytes("blue"), page=3, image_index=1),
        )
        extracted = _extracted_pdf(
            assets=assets,
            ocr_candidates=(
                PdfOcrCandidate(1, b"page-1", 0),
                PdfOcrCandidate(2, b"page-2", 0),
            ),
            elements=tuple(map(_figure, assets)),
        )
        analyzer = _FakeAnalyzer(
            ocr_results=[VisionError("secret request data", fatal=True)]
        )

        with patch.dict(os.environ, _environment(), clear=True), patch(
            "util.rag_ingestion.extract_document",
            return_value=extracted,
        ):
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual([call[:2] for call in analyzer.calls], [("ocr", 1)])
        self.assertEqual(result.processing.ocr_candidates, 2)
        self.assertEqual(result.processing.vision_candidates, 2)
        self.assertEqual(result.processing.skipped_by_limit, 3)
        self.assertEqual(len(result.processing.warnings), 1)
        self.assertIn("1페이지", result.processing.warnings[0])
        self.assertNotIn("secret request data", result.processing.warnings[0])

    def test_merges_only_successful_results_and_renders_once(self):
        asset = _asset("figure.png", _image_bytes("red"), page=2, image_index=1)
        extracted = _extracted_pdf(
            assets=(asset,),
            ocr_candidates=(PdfOcrCandidate(1, b"page", 10),),
            elements=(
                PdfElement(page=1, source_type="text", content="짧은 로컬 텍스트"),
                _figure(asset),
            ),
        )
        analyzer = _FakeAnalyzer(
            ocr_results=[
                VisionResult(kind="scanned_page", ocr_text="스캔 본문")
            ],
            vision_results=[
                VisionResult(
                    kind="chart",
                    ocr_text="Accuracy Model A",
                    description="두 모델의 정확도를 비교한 차트",
                    table_markdown=(
                        "| Model | Accuracy |\n"
                        "| --- | --- |\n"
                        "| Model A | 91.2% |"
                    ),
                    formulas_latex=("E = mc^2",),
                )
            ],
        )

        from util import rag_ingestion

        with patch.dict(os.environ, _environment(), clear=True), patch(
            "util.rag_ingestion.extract_document",
            return_value=extracted,
        ), patch(
            "util.rag_ingestion.render_pdf_markdown",
            wraps=rag_ingestion.render_pdf_markdown,
        ) as render:
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertEqual(render.call_count, 1)
        self.assertIs(result.assets, extracted.assets)
        self.assertEqual(
            [(element.source_type, element.page, element.image_index) for element in result.elements],
            [
                ("text", 1, None),
                ("ocr", 1, None),
                ("figure", 2, 1),
                ("vision", 2, 1),
            ],
        )
        self.assertIn("짧은 로컬 텍스트", result.text)
        self.assertIn("<!-- source_type=ocr; page=1 -->", result.text)
        self.assertIn("스캔 본문", result.text)
        self.assertIn(
            "<!-- source_type=vision; page=2; image_index=1; kind=chart -->",
            result.text,
        )
        self.assertIn("| Model | Accuracy |", result.text)
        self.assertIn("$E = mc^2$", result.text)
        self.assertLess(
            result.text.index("![Figure"),
            result.text.index("### Figure 1 분석"),
        )
        self.assertEqual(result.processing.ocr_succeeded, 1)
        self.assertEqual(result.processing.vision_succeeded, 1)

    def test_empty_result_fields_do_not_create_empty_markdown_items(self):
        asset = _asset("figure.png", _image_bytes("red"), page=1, image_index=1)
        extracted = _extracted_pdf(
            assets=(asset,),
            elements=(_figure(asset),),
        )
        analyzer = _FakeAnalyzer(
            vision_results=[VisionResult(kind="other")]
        )

        with patch.dict(
            os.environ,
            _environment(RAG_OCR_ENABLED="false"),
            clear=True,
        ), patch("util.rag_ingestion.extract_document", return_value=extracted):
            result = extract_and_enrich_document(
                "paper.pdf",
                "application/pdf",
                b"%PDF fake",
                "/assets",
                analyzer=analyzer,
            )

        self.assertNotIn("### Figure 1 분석", result.text)
        self.assertNotIn("- 설명:", result.text)
        self.assertNotIn("- 이미지 내 텍스트:", result.text)
        self.assertNotIn("- 수식:", result.text)
        self.assertEqual(result.processing.vision_succeeded, 1)


if __name__ == "__main__":
    unittest.main()
