import hashlib
import os
import re
from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image

from util.rag_pdf import (
    PdfAsset,
    PdfElement,
    PdfOcrCandidate,
    _ELEMENT_ORDER,
    render_pdf_markdown,
)
from util.rag_text import extract_document
from util.rag_vision import OpenAIVisionAnalyzer, VisionError, VisionResult


_BOOLEAN_DEFAULTS = {
    "RAG_OCR_ENABLED": "true",
    "RAG_VISION_ENABLED": "true",
}
_INTEGER_DEFAULTS = {
    "RAG_OCR_MIN_TEXT_CHARS": "80",
    "RAG_OCR_RENDER_DPI": "150",
    "RAG_OCR_MAX_PAGES": "30",
    "RAG_VISION_MIN_IMAGE_SIDE": "100",
    "RAG_VISION_MIN_IMAGE_AREA": "40000",
    "RAG_VISION_MAX_IMAGE_SIDE": "2048",
    "RAG_VISION_MAX_IMAGES": "40",
}


def _read_boolean(name: str) -> bool:
    value = os.getenv(name, _BOOLEAN_DEFAULTS[name])
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"{name} must be exactly 'true' or 'false'.")


def _read_positive_integer(name: str) -> int:
    value = os.getenv(name, _INTEGER_DEFAULTS[name])
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


@dataclass(frozen=True)
class IngestionConfig:
    ocr_enabled: bool
    vision_enabled: bool
    ocr_min_text_chars: int
    ocr_render_dpi: int
    ocr_max_pages: int
    vision_min_image_side: int
    vision_min_image_area: int
    vision_max_image_side: int
    vision_max_images: int

    @classmethod
    def from_env(cls) -> "IngestionConfig":
        return cls(
            ocr_enabled=_read_boolean("RAG_OCR_ENABLED"),
            vision_enabled=_read_boolean("RAG_VISION_ENABLED"),
            ocr_min_text_chars=_read_positive_integer("RAG_OCR_MIN_TEXT_CHARS"),
            ocr_render_dpi=_read_positive_integer("RAG_OCR_RENDER_DPI"),
            ocr_max_pages=_read_positive_integer("RAG_OCR_MAX_PAGES"),
            vision_min_image_side=_read_positive_integer("RAG_VISION_MIN_IMAGE_SIDE"),
            vision_min_image_area=_read_positive_integer("RAG_VISION_MIN_IMAGE_AREA"),
            vision_max_image_side=_read_positive_integer("RAG_VISION_MAX_IMAGE_SIDE"),
            vision_max_images=_read_positive_integer("RAG_VISION_MAX_IMAGES"),
        )


@dataclass
class ProcessingSummary:
    ocr_candidates: int = 0
    ocr_succeeded: int = 0
    vision_candidates: int = 0
    vision_succeeded: int = 0
    skipped_small_images: int = 0
    skipped_duplicate_images: int = 0
    skipped_by_limit: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "ocr_candidates": self.ocr_candidates,
            "ocr_succeeded": self.ocr_succeeded,
            "vision_candidates": self.vision_candidates,
            "vision_succeeded": self.vision_succeeded,
            "skipped_small_images": self.skipped_small_images,
            "skipped_duplicate_images": self.skipped_duplicate_images,
            "skipped_by_limit": self.skipped_by_limit,
            "warning_count": len(self.warnings),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class EnrichedDocument:
    text: str
    assets: tuple[PdfAsset, ...]
    processing: ProcessingSummary
    elements: tuple[PdfElement, ...] = ()


def _select_ocr_candidates(
    candidates: tuple[PdfOcrCandidate, ...],
    config: IngestionConfig,
    summary: ProcessingSummary,
) -> list[PdfOcrCandidate]:
    if not config.ocr_enabled:
        return []

    selected = list(candidates[: config.ocr_max_pages])
    skipped = len(candidates) - len(selected)
    summary.ocr_candidates = len(selected)
    if skipped:
        summary.skipped_by_limit += skipped
        summary.warnings.append(
            f"OCR 페이지 한도로 {skipped}개 후보를 처리하지 않았습니다."
        )
    return selected


def _select_vision_assets(
    assets: tuple[PdfAsset, ...],
    config: IngestionConfig,
    summary: ProcessingSummary,
) -> list[PdfAsset]:
    if not config.vision_enabled:
        return []

    selected: list[PdfAsset] = []
    seen_hashes: set[bytes] = set()
    for asset in assets:
        if (
            min(asset.width, asset.height) < config.vision_min_image_side
            or asset.width * asset.height < config.vision_min_image_area
        ):
            summary.skipped_small_images += 1
            continue

        digest = hashlib.sha256(asset.content).digest()
        if digest in seen_hashes:
            summary.skipped_duplicate_images += 1
            continue
        seen_hashes.add(digest)

        if len(selected) >= config.vision_max_images:
            summary.skipped_by_limit += 1
            continue
        selected.append(asset)

    summary.vision_candidates = len(selected)
    return selected


def _has_transparency(image: Image.Image) -> bool:
    return image.mode in {"LA", "PA", "RGBA"} or "transparency" in image.info


def _prepare_image(asset: PdfAsset, max_side: int) -> tuple[bytes, str]:
    with Image.open(BytesIO(asset.content)) as source:
        source.load()
        transparent = _has_transparency(source)
        target_mode = "RGBA" if transparent else "RGB"
        image = source if source.mode == target_mode else source.convert(target_mode)

        longest_side = max(image.size)
        if longest_side > max_side:
            scale = max_side / longest_side
            resized_size = (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            )
            image = image.resize(resized_size, resample=Image.Resampling.LANCZOS)

        output = BytesIO()
        if transparent:
            image.save(output, format="PNG")
            return output.getvalue(), "image/png"
        image.save(output, format="JPEG", quality=90)
        return output.getvalue(), "image/jpeg"


def _formula_lines(formulas: tuple[str, ...]) -> list[str]:
    return [
        f"- 수식: ${formula.strip()}$"
        for formula in formulas
        if formula.strip()
    ]


def _ocr_content(result: VisionResult) -> str:
    blocks: list[str] = []
    if result.ocr_text.strip():
        blocks.append(result.ocr_text.strip())
    if result.description.strip():
        blocks.append(f"- 설명: {result.description.strip()}")
    if result.table_markdown.strip():
        blocks.append(result.table_markdown.strip())
    blocks.extend(_formula_lines(result.formulas_latex))
    return "\n\n".join(blocks)


def _vision_content(result: VisionResult) -> str:
    blocks: list[str] = []
    if result.description.strip():
        blocks.append(f"- 설명: {result.description.strip()}")
    if result.ocr_text.strip():
        blocks.append(f"- 이미지 내 텍스트: {result.ocr_text.strip()}")
    if result.table_markdown.strip():
        blocks.append(result.table_markdown.strip())
    blocks.extend(_formula_lines(result.formulas_latex))
    return "\n\n".join(blocks)


def _element_sort_key(element: PdfElement) -> tuple[int, int, int]:
    return (
        element.page,
        _ELEMENT_ORDER.get(element.source_type, 99),
        element.image_index or 0,
    )


def extract_and_enrich_document(
    filename: str,
    content_type: str | None,
    raw_bytes: bytes,
    asset_url_prefix: str,
    analyzer: OpenAIVisionAnalyzer | None = None,
) -> EnrichedDocument:
    config = IngestionConfig.from_env()
    extracted = extract_document(
        filename,
        content_type,
        raw_bytes,
        asset_url_prefix=asset_url_prefix,
        pdf_collect_ocr_candidates=config.ocr_enabled,
        pdf_ocr_min_text_chars=config.ocr_min_text_chars,
        pdf_ocr_render_dpi=config.ocr_render_dpi,
    )
    summary = ProcessingSummary()
    conversion = extracted.pdf_conversion
    if conversion is None:
        return EnrichedDocument(extracted.text, extracted.assets, summary)

    ocr_candidates = _select_ocr_candidates(
        conversion.ocr_candidates,
        config,
        summary,
    )
    vision_assets = _select_vision_assets(extracted.assets, config, summary)
    analyzer_instance = (
        analyzer if analyzer is not None else OpenAIVisionAnalyzer()
    ) if ocr_candidates or vision_assets else None

    enrichment_elements: list[PdfElement] = []
    fatal_error = False
    for index, candidate in enumerate(ocr_candidates):
        try:
            result = analyzer_instance.analyze_ocr_page(
                candidate.image_png,
                candidate.page,
            )
        except VisionError as exc:
            summary.warnings.append(
                f"{candidate.page}페이지 OCR 분석에 실패했습니다."
            )
            if exc.fatal:
                remaining = len(ocr_candidates) - index - 1 + len(vision_assets)
                summary.skipped_by_limit += remaining
                fatal_error = True
                break
            continue

        summary.ocr_succeeded += 1
        content = _ocr_content(result)
        if content:
            enrichment_elements.append(
                PdfElement(
                    page=candidate.page,
                    source_type="ocr",
                    content=content,
                )
            )

    if not fatal_error:
        for index, asset in enumerate(vision_assets):
            try:
                prepared_bytes, prepared_content_type = _prepare_image(
                    asset,
                    config.vision_max_image_side,
                )
                result = analyzer_instance.analyze_figure(
                    prepared_bytes,
                    prepared_content_type,
                    asset.page,
                    asset.image_index,
                )
            except VisionError as exc:
                summary.warnings.append(
                    f"{asset.page}페이지 이미지 {asset.image_index} 분석에 실패했습니다."
                )
                if exc.fatal:
                    summary.skipped_by_limit += len(vision_assets) - index - 1
                    break
                continue
            except Exception:
                summary.warnings.append(
                    f"{asset.page}페이지 이미지 {asset.image_index} 처리에 실패했습니다."
                )
                continue

            summary.vision_succeeded += 1
            content = _vision_content(result)
            if content:
                enrichment_elements.append(
                    PdfElement(
                        page=asset.page,
                        source_type="vision",
                        content=content,
                        section=result.kind,
                        image_index=asset.image_index,
                    )
                )

    elements = sorted(
        (*conversion.elements, *enrichment_elements),
        key=_element_sort_key,
    )
    markdown = render_pdf_markdown(conversion.filename or filename, elements)
    return EnrichedDocument(markdown, extracted.assets, summary, tuple(elements))
