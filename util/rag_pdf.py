import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

from util.rag_captions import (
    CaptionCandidate,
    CaptionTarget,
    TaggedCaption,
    match_captions,
)


@dataclass(frozen=True)
class PdfElement:
    page: int
    source_type: str
    content: str
    section: str | None = None
    caption: str | None = None
    image_index: int | None = None


@dataclass(frozen=True)
class PdfAsset:
    filename: str
    content_type: str
    content: bytes
    page: int
    image_index: int
    width: int
    height: int


@dataclass(frozen=True)
class PdfOcrCandidate:
    page: int
    image_png: bytes
    text_char_count: int


@dataclass(frozen=True)
class PdfConversion:
    filename: str = ""
    markdown: str = ""
    assets: tuple[PdfAsset, ...] = ()
    elements: tuple[PdfElement, ...] = ()
    ocr_candidates: tuple[PdfOcrCandidate, ...] = ()


_STRUCTURAL_LINE_PATTERN = re.compile(
    r"^(?:#{1,6}\s+|[-*+]\s+|\d+(?:\.\d+)+\.?\s+\S+|\d+[.)]\s+|>\s?|<!--|\|)"
)
_SECTION_HEADING_PATTERN = re.compile(
    r"^(?:"
    r"abstract|introduction|background|related work|method(?:s|ology)?|"
    r"materials and methods|results?|discussion|conclusion(?:s)?|references|"
    r"acknowledg(?:e)?ments?|appendix|"
    r"초록|요약|서론|배경|관련 연구|연구 방법|방법론|결과|논의|결론|참고문헌|부록"
    r")\s*:?$",
    re.IGNORECASE,
)
_SENTENCE_END_PATTERN = re.compile(r'''[.!?。！？:;]["')\]}]*$''')
_HYPHENATED_WORD_PATTERN = re.compile(r"[A-Za-z]{2,}-$")
_IMAGE_CONTENT_TYPES = {
    "bmp": "image/bmp",
    "jbig2": "image/jbig2",
    "jp2": "image/jp2",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "jpx": "image/jpx",
    "png": "image/png",
    "tiff": "image/tiff",
}
_ELEMENT_ORDER = {"text": 0, "ocr": 1, "table": 2, "figure": 3, "vision": 4}


def _is_fence(line: str) -> bool:
    return line.startswith("```") or line.startswith("~~~")


def _is_math_delimiter(line: str) -> bool:
    return line in {"$$", r"\[", r"\]"}


def _is_structural_line(line: str) -> bool:
    if _STRUCTURAL_LINE_PATTERN.match(line):
        return True
    if _SECTION_HEADING_PATTERN.match(line):
        return True

    letters = [character for character in line if character.isalpha()]
    return bool(letters) and len(line) <= 120 and all(character.isupper() for character in letters)


def _merge_wrapped_lines(previous: str, current: str) -> str:
    if previous.endswith("\u00ad"):
        return previous[:-1] + current
    if _HYPHENATED_WORD_PATTERN.search(previous) and re.match(r"^[a-z]", current):
        return previous[:-1] + current
    return f"{previous} {current}"


def normalize_pdf_text(text: str) -> str:
    """Merge PDF hard wraps while preserving Markdown and document structure."""
    source_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    normalized_lines: list[str] = []
    previous_was_body = False
    in_fenced_block = False
    in_math_block = False

    for source_line in source_lines:
        line = source_line.rstrip()
        stripped = line.strip()

        if not stripped:
            normalized_lines.append("")
            previous_was_body = False
            continue

        if _is_fence(stripped):
            normalized_lines.append(line)
            in_fenced_block = not in_fenced_block
            previous_was_body = False
            continue

        if in_fenced_block:
            normalized_lines.append(line)
            previous_was_body = False
            continue

        if _is_math_delimiter(stripped):
            normalized_lines.append(line)
            if stripped in {"$$", r"\["}:
                in_math_block = not in_math_block if stripped == "$$" else True
            else:
                in_math_block = False
            previous_was_body = False
            continue

        if in_math_block or _is_structural_line(stripped):
            normalized_lines.append(line)
            previous_was_body = False
            continue

        if (
            previous_was_body
            and normalized_lines
            and not _SENTENCE_END_PATTERN.search(normalized_lines[-1])
        ):
            normalized_lines[-1] = _merge_wrapped_lines(normalized_lines[-1], stripped)
        else:
            normalized_lines.append(stripped)
        previous_was_body = True

    return "\n".join(normalized_lines).strip()


def _escape_markdown_table_cell(value: object) -> str:
    text = "" if value is None else str(value)
    return text.replace("\n", "<br>").replace("|", "\\|").strip()


def _table_to_markdown(rows: list[list[object]]) -> str:
    clean_rows = [
        [_escape_markdown_table_cell(cell) for cell in row]
        for row in rows
        if any(str(cell or "").strip() for cell in row)
    ]
    if not clean_rows:
        return ""

    column_count = max(len(row) for row in clean_rows)
    normalized_rows = [row + [""] * (column_count - len(row)) for row in clean_rows]
    header = normalized_rows[0]
    separator = ["---"] * column_count
    body = normalized_rows[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def render_pdf_markdown(filename: str, elements: Iterable[PdfElement]) -> str:
    title = Path(filename or "uploaded.pdf").name
    blocks = [f"# {title}", ""]

    for element in elements:
        content = normalize_pdf_text(element.content)
        if not content:
            continue

        if element.source_type == "ocr":
            blocks.extend(
                [
                    f"<!-- source_type=ocr; page={element.page} -->",
                    content,
                    "",
                ]
            )
            continue

        if element.source_type == "vision":
            image_index = element.image_index or 0
            kind = element.section or "other"
            blocks.extend(
                [
                    f"### Figure {image_index} 분석",
                    (
                        f"<!-- source_type=vision; page={element.page}; "
                        f"image_index={image_index}; kind={kind} -->"
                    ),
                    content,
                    "",
                ]
            )
            continue

        section = element.section or "unknown"
        metadata = f"source_type={element.source_type}; page={element.page}; section={section}"
        heading = f"## Page {element.page} - {element.source_type}"
        if element.image_index is not None:
            metadata += f"; image_index={element.image_index}"
            heading += f" {element.image_index}"
        blocks.extend([f"<!-- {metadata} -->", heading])
        if element.caption:
            blocks.append(f"Caption: {element.caption}")
        blocks.extend([content, ""])

    markdown = "\n".join(blocks).strip()
    if not markdown or markdown == f"# {title}":
        raise ValueError("PDF에서 저장할 텍스트를 추출하지 못했습니다.")
    return markdown


def _extract_text_and_image_elements(
    raw_bytes: bytes,
    asset_url_prefix: str,
    *,
    collect_ocr_candidates: bool,
    ocr_min_text_chars: int,
    ocr_render_dpi: int,
    tagged_captions_by_page: dict[int, tuple[TaggedCaption, ...]] | None = None,
) -> tuple[list[PdfElement], list[PdfAsset], list[PdfOcrCandidate]]:
    try:
        import fitz
    except ModuleNotFoundError as exc:
        raise RuntimeError("PDF 처리를 위해 PyMuPDF 패키지가 필요합니다.") from exc

    elements: list[PdfElement] = []
    assets: list[PdfAsset] = []
    ocr_candidates: list[PdfOcrCandidate] = []
    tagged_captions_by_page = tagged_captions_by_page or {}
    normalized_asset_url_prefix = asset_url_prefix.rstrip("/")
    with fitz.open(stream=raw_bytes, filetype="pdf") as document:
        for page_index, page in enumerate(document, start=1):
            text = normalize_pdf_text(page.get_text("text"))
            if text:
                elements.append(PdfElement(page=page_index, source_type="text", content=text))
            if collect_ocr_candidates and len(text) < ocr_min_text_chars:
                scale = ocr_render_dpi / 72
                pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                ocr_candidates.append(
                    PdfOcrCandidate(
                        page=page_index,
                        image_png=pixmap.tobytes("png"),
                        text_char_count=len(text),
                    )
                )

            page_images: list[tuple[PdfAsset, str, int]] = []
            image_targets: list[CaptionTarget] = []
            for image_index, image in enumerate(page.get_images(full=True), start=1):
                extracted = document.extract_image(image[0])
                if not extracted or not extracted.get("image"):
                    continue

                extension = str(extracted.get("ext") or "bin").lower().lstrip(".")
                if not re.fullmatch(r"[a-z0-9]+", extension):
                    extension = "bin"
                filename = f"page-{page_index:04d}-image-{image_index:03d}.{extension}"
                asset_url = f"{normalized_asset_url_prefix}/{filename}"
                content_type = _IMAGE_CONTENT_TYPES.get(extension, "application/octet-stream")
                width = int(extracted.get("width") or image[2] or 0)
                height = int(extracted.get("height") or image[3] or 0)

                asset = PdfAsset(
                    filename=filename,
                    content_type=content_type,
                    content=bytes(extracted["image"]),
                    page=page_index,
                    image_index=image_index,
                    width=width,
                    height=height,
                )
                assets.append(asset)
                page_images.append((asset, asset_url, image_index))

                image_rects = page.get_image_rects(image[0])
                if len(image_rects) == 1:
                    rect = image_rects[0]
                    image_targets.append(
                        CaptionTarget(
                            ("figure", image_index),
                            "figure",
                            (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                        )
                    )

            image_candidates = tuple(
                CaptionCandidate(
                    block_index,
                    normalize_pdf_text(str(block[4])),
                    (float(block[0]), float(block[1]), float(block[2]), float(block[3])),
                )
                for block_index, block in enumerate(page.get_text("blocks"), start=1)
                if len(block) >= 7 and int(block[6]) == 0 and str(block[4]).strip()
            )
            matched_captions = match_captions(
                tuple(image_targets),
                image_candidates,
                tagged_captions_by_page.get(page_index, ()),
            )

            for asset, asset_url, image_index in page_images:
                elements.append(
                    PdfElement(
                        page=page_index,
                        source_type="figure",
                        content=f"![Figure {image_index} on page {page_index}]({asset_url})",
                        caption=matched_captions.get(
                            ("figure", image_index),
                            f"Figure {image_index} on page {page_index}",
                        ),
                        image_index=image_index,
                    )
                )

    return elements, assets, ocr_candidates


def _extract_tagged_captions(pdf: object, page: object) -> tuple[TaggedCaption, ...]:
    try:
        from pdfplumber.structure import PDFStructTree
        from pdfplumber.utils import extract_text

        structure_tree = PDFStructTree(pdf, page)
        tagged: list[TaggedCaption] = []

        def walk(elements: Iterable[object]) -> Iterable[object]:
            for element in elements:
                yield element
                yield from walk(element.children)

        for element in walk(structure_tree):
            kind = str(element.type).lower()
            if kind not in {"figure", "table"}:
                continue
            caption_elements = [
                child for child in element.children if str(child.type).lower() == "caption"
            ]
            if len(caption_elements) != 1:
                continue

            caption_element = caption_elements[0]
            caption_text = str(caption_element.actual_text or "").strip()
            if not caption_text:
                caption_mcids = {mcid for _, mcid in caption_element.all_mcids()}
                caption_chars = [
                    character
                    for character in page.chars
                    if character.get("mcid") in caption_mcids
                ]
                if caption_chars:
                    caption_text = extract_text(caption_chars).strip()
            if not caption_text:
                caption_bbox = structure_tree.element_bbox(caption_element)
                caption_text = str(page.crop(caption_bbox, strict=False).extract_text() or "").strip()
            if not caption_text:
                continue

            parent_bbox = structure_tree.element_bbox(element)
            tagged.append(
                TaggedCaption(
                    kind,
                    normalize_pdf_text(caption_text),
                    tuple(float(value) for value in parent_bbox),
                )
            )
        return tuple(tagged)
    except Exception:
        return ()


def _boxes_intersect(first: tuple[float, ...], second: tuple[float, ...]) -> bool:
    return not (
        first[2] <= second[0]
        or second[2] <= first[0]
        or first[3] <= second[1]
        or second[3] <= first[1]
    )


def _extract_table_elements(
    raw_bytes: bytes,
) -> tuple[list[PdfElement], dict[int, tuple[TaggedCaption, ...]]]:
    try:
        import pdfplumber
    except ModuleNotFoundError:
        return [], {}

    elements: list[PdfElement] = []
    tagged_captions_by_page: dict[int, tuple[TaggedCaption, ...]] = {}
    with pdfplumber.open(BytesIO(raw_bytes)) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            tagged_captions = _extract_tagged_captions(pdf, page)
            tagged_captions_by_page[page_index] = tagged_captions
            tables = page.find_tables() or []
            table_targets = tuple(
                CaptionTarget(
                    ("table", table_index),
                    "table",
                    tuple(float(value) for value in table.bbox),
                )
                for table_index, table in enumerate(tables, start=1)
            )
            table_bboxes = [target.bbox for target in table_targets]
            table_candidates = tuple(
                CaptionCandidate(
                    line_index,
                    normalize_pdf_text(str(line.get("text") or "")),
                    (
                        float(line["x0"]),
                        float(line["top"]),
                        float(line["x1"]),
                        float(line["bottom"]),
                    ),
                )
                for line_index, line in enumerate(
                    page.extract_text_lines(return_chars=False),
                    start=1,
                )
                if str(line.get("text") or "").strip()
                and not any(
                    _boxes_intersect(
                        (
                            float(line["x0"]),
                            float(line["top"]),
                            float(line["x1"]),
                            float(line["bottom"]),
                        ),
                        table_bbox,
                    )
                    for table_bbox in table_bboxes
                )
            )
            matched_captions = match_captions(
                table_targets,
                table_candidates,
                tagged_captions,
            )

            for table_index, table in enumerate(tables, start=1):
                markdown = _table_to_markdown(table.extract())
                if markdown:
                    elements.append(
                        PdfElement(
                            page=page_index,
                            source_type="table",
                            content=markdown,
                            caption=matched_captions.get(
                                ("table", table_index),
                                f"Table {table_index} on page {page_index}",
                            ),
                        )
                    )
    return elements, tagged_captions_by_page


def extract_pdf(
    filename: str,
    raw_bytes: bytes,
    asset_url_prefix: str = "rag-assets",
    *,
    collect_ocr_candidates: bool = True,
    ocr_min_text_chars: int = 80,
    ocr_render_dpi: int = 150,
) -> PdfConversion:
    if not raw_bytes.startswith(b"%PDF"):
        raise ValueError("PDF 파일 형식이 올바르지 않습니다.")

    if ocr_min_text_chars <= 0:
        raise ValueError("ocr_min_text_chars must be positive")
    if ocr_render_dpi <= 0:
        raise ValueError("ocr_render_dpi must be positive")

    table_elements, tagged_captions_by_page = _extract_table_elements(raw_bytes)
    elements, assets, ocr_candidates = _extract_text_and_image_elements(
        raw_bytes,
        asset_url_prefix,
        collect_ocr_candidates=collect_ocr_candidates,
        ocr_min_text_chars=ocr_min_text_chars,
        ocr_render_dpi=ocr_render_dpi,
        tagged_captions_by_page=tagged_captions_by_page,
    )
    elements.extend(table_elements)
    elements.sort(
        key=lambda element: (
            element.page,
            _ELEMENT_ORDER.get(element.source_type, 99),
            element.image_index or 0,
        )
    )
    sorted_elements = tuple(elements)
    return PdfConversion(
        filename=filename,
        markdown=render_pdf_markdown(filename, sorted_elements),
        assets=tuple(assets),
        elements=sorted_elements,
        ocr_candidates=tuple(ocr_candidates),
    )


def extract_pdf_as_markdown(filename: str, raw_bytes: bytes) -> str:
    return extract_pdf(filename, raw_bytes).markdown
