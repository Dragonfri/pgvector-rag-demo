from dataclasses import dataclass
import re

from util.rag_ingestion import EnrichedDocument
from util.rag_pdf import PdfElement


ALLOWED_CHUNK_TYPES = {"text", "table", "ocr", "figure"}

_SENTENCE_PATTERN = re.compile(
    r".+?(?:[.!?][\"'\u201d\u2019)\]\uFF09\uFF3D\u300D\u300F\u3011]*(?=\s|$)|[\u3002\uFF01\uFF1F][\"'\u201d\u2019)\]\uFF09\uFF3D\u300D\u300F\u3011]*|$)",
    re.DOTALL,
)
_SOURCE_METADATA = re.compile(r"<!--.*?-->", re.DOTALL)
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_GENERIC_FIGURE_CAPTION = re.compile(r"^Figure \d+ on page \d+$")


@dataclass(frozen=True)
class RagChunkDraft:
    content: str
    embedding_text: str
    chunk_type: str
    page: int | None = None
    image_index: int | None = None
    asset_filename: str | None = None


def build_chunk_drafts(
    document: EnrichedDocument,
    chunk_size: int,
    sentence_overlap: int = 1,
) -> tuple[RagChunkDraft, ...]:
    if chunk_size <= 0:
        raise ValueError("chunk_size는 1 이상이어야 합니다.")
    if sentence_overlap not in {0, 1}:
        raise ValueError("sentence_overlap은 0 또는 1이어야 합니다.")
    if not document.elements:
        return tuple(_build_text_drafts(document.text, chunk_size, sentence_overlap))
    return tuple(_build_pdf_drafts(document, chunk_size, sentence_overlap))


def _build_text_drafts(
    text: str,
    chunk_size: int,
    sentence_overlap: int,
    *,
    chunk_type: str = "text",
    page: int | None = None,
) -> list[RagChunkDraft]:
    sentences = [sentence.strip() for sentence in _SENTENCE_PATTERN.findall(text.strip()) if sentence.strip()]
    if not sentences:
        return []

    drafts: list[RagChunkDraft] = []
    current: list[str] = []
    for index, sentence in enumerate(sentences):
        current.append(sentence)
        if len(" ".join(current)) >= chunk_size and index < len(sentences) - 1:
            content = " ".join(current)
            drafts.append(
                RagChunkDraft(
                    content=content,
                    embedding_text=_embedding_text(content),
                    chunk_type=chunk_type,
                    page=page,
                )
            )
            current = current[-sentence_overlap:] if sentence_overlap else []

    if current:
        content = " ".join(current)
        drafts.append(
            RagChunkDraft(
                content=content,
                embedding_text=_embedding_text(content),
                chunk_type=chunk_type,
                page=page,
            )
        )
    return drafts


def _build_pdf_drafts(
    document: EnrichedDocument,
    chunk_size: int,
    sentence_overlap: int,
) -> list[RagChunkDraft]:
    elements = sorted(document.elements, key=_element_sort_key)
    assets = {(asset.page, asset.image_index): asset.filename for asset in document.assets}
    text_context = _text_context_by_page(elements)
    figures: dict[tuple[int, int | None], PdfElement] = {}
    visions: dict[tuple[int, int | None], PdfElement] = {}
    drafts: list[RagChunkDraft] = []

    for element in elements:
        if element.source_type == "figure":
            figures[(element.page, element.image_index)] = element
        elif element.source_type == "vision":
            visions[(element.page, element.image_index)] = element
        elif element.source_type == "table":
            drafts.extend(_build_table_drafts(element, chunk_size))
        elif element.source_type in {"text", "ocr"}:
            drafts.extend(
                _build_text_drafts(
                    element.content,
                    chunk_size,
                    sentence_overlap,
                    chunk_type=element.source_type,
                    page=element.page,
                )
            )

    for key in sorted(set(figures) | set(visions)):
        figure = figures.get(key)
        vision = visions.get(key)
        page, image_index = key
        content_parts = [element.content.strip() for element in (figure, vision) if element and element.content.strip()]
        content = "\n\n".join(content_parts)
        if not content:
            continue
        embedding_parts = [text_context.get(page, "")]
        if figure and figure.caption and not _GENERIC_FIGURE_CAPTION.fullmatch(figure.caption.strip()):
            embedding_parts.append(figure.caption)
        embedding_parts.extend(content_parts)
        embedding_text = _embedding_text("\n\n".join(embedding_parts))
        if not embedding_text:
            fallback = f"Figure asset on page {page}, image {image_index or 0}."
            content = "\n\n".join((content, fallback))
            embedding_text = fallback
        drafts.append(
            RagChunkDraft(
                content=content,
                embedding_text=embedding_text,
                chunk_type="figure",
                page=page,
                image_index=image_index,
                asset_filename=assets.get(key),
            )
        )
    return drafts


def _build_table_drafts(element: PdfElement, chunk_size: int) -> list[RagChunkDraft]:
    lines = [line for line in element.content.splitlines() if line.strip()]
    if len(lines) < 2:
        return _build_text_drafts(element.content, chunk_size, 0, chunk_type="table", page=element.page)

    header = lines[:2]
    rows = lines[2:]
    if not rows:
        content = "\n".join(header)
        return [
            RagChunkDraft(content, _embedding_text(content), "table", page=element.page)
        ]

    drafts: list[RagChunkDraft] = []
    current_rows: list[str] = []
    for row in rows:
        candidate = "\n".join((*header, *current_rows, row))
        if current_rows and len(candidate) > chunk_size:
            content = "\n".join((*header, *current_rows))
            drafts.append(RagChunkDraft(content, _embedding_text(content), "table", page=element.page))
            current_rows = [row]
        else:
            current_rows.append(row)

    content = "\n".join((*header, *current_rows))
    drafts.append(RagChunkDraft(content, _embedding_text(content), "table", page=element.page))
    return drafts


def _text_context_by_page(elements: list[PdfElement]) -> dict[int, str]:
    contexts: dict[int, str] = {}
    for element in elements:
        if element.source_type == "text" and element.content.strip():
            contexts[element.page] = (contexts.get(element.page, "") + "\n" + element.content.strip())[-600:]
    return contexts


def _embedding_text(content: str) -> str:
    text = _SOURCE_METADATA.sub("", content)
    text = _MARKDOWN_IMAGE.sub(r"\1", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line and not _GENERIC_FIGURE_CAPTION.fullmatch(line))


def _element_sort_key(element: PdfElement) -> tuple[int, int, int]:
    order = {"text": 0, "ocr": 1, "table": 2, "figure": 3, "vision": 4}
    return (element.page, order.get(element.source_type, 99), element.image_index or 0)
