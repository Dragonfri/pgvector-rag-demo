from dataclasses import dataclass
import re

from util.rag_ingestion import EnrichedDocument
from util.rag_pdf import PdfElement


ALLOWED_CHUNK_TYPES = {"text", "table", "ocr", "figure"}

_SENTENCE_PATTERN = re.compile(
    r".+?(?:[.!?][\"'\u201d\u2019)\]\uFF09\uFF3D\u300D\u300F\u3011]*(?=\s|$)|[\u3002\uFF01\uFF1F][\"'\u201d\u2019)\]\uFF09\uFF3D\u300D\u300F\u3011]*|$)",
    re.DOTALL,
)
_GENERIC_FIGURE_CAPTION = re.compile(r"^Figure \d+ on page \d+$")
_GENERIC_TABLE_CAPTION = re.compile(r"^Table \d+ on page \d+$")


@dataclass(frozen=True)
class RagChunkDraft:
    content: str
    embedding_text: str
    chunk_type: str
    page: int | None = None
    image_index: int | None = None
    asset_filename: str | None = None


def sanitize_rag_text(text: str) -> str:
    if not text:
        return ""
    sanitized = _remove_html_comments(str(text))
    sanitized = _remove_reference_definitions(sanitized)
    sanitized = _replace_markdown_images(sanitized)
    return sanitized.strip()


def _remove_html_comments(text: str) -> str:
    parts: list[str] = []
    position = 0
    while position < len(text):
        start = text.find("<!--", position)
        if start < 0:
            parts.append(text[position:])
            break
        parts.append(text[position:start])
        end = text.find("-->", start + 4)
        if end < 0:
            parts.append(text[start:])
            break
        position = end + 3
    return "".join(parts)


def _remove_reference_definitions(text: str) -> str:
    return "".join(
        line
        for line in text.splitlines(keepends=True)
        if not _is_reference_definition(line)
    )


def _is_reference_definition(line: str) -> bool:
    position = 0
    while position < len(line) and line[position] == " " and position < 4:
        position += 1
    if position > 3 or position >= len(line) or line[position] != "[":
        return False
    closing = _find_closing_delimiter(line, position, "[", "]")
    return closing >= 0 and closing + 1 < len(line) and line[closing + 1] == ":"


def _replace_markdown_images(text: str) -> str:
    parts: list[str] = []
    position = 0
    while position < len(text):
        if text[position] != "!" or position + 1 >= len(text) or text[position + 1] != "[":
            parts.append(text[position])
            position += 1
            continue

        alt_end = _find_closing_delimiter(text, position + 1, "[", "]")
        if alt_end < 0 or alt_end > _line_end(text, position + 1):
            parts.append(text[position])
            position += 1
            continue

        alt_text = _unescape_markdown(text[position + 2 : alt_end]).strip()
        suffix_start = alt_end + 1
        while suffix_start < len(text) and text[suffix_start] in " \t":
            suffix_start += 1

        image_end = alt_end + 1
        if suffix_start < len(text) and text[suffix_start] == "(":
            destination_end = _find_parenthesized_destination(text, suffix_start)
            if destination_end < 0:
                parts.append(text[position])
                position += 1
                continue
            image_end = destination_end + 1
        elif suffix_start < len(text) and text[suffix_start] == "[":
            reference_end = _find_closing_delimiter(text, suffix_start, "[", "]")
            if reference_end < 0 or reference_end > _line_end(text, suffix_start):
                parts.append(text[position])
                position += 1
                continue
            image_end = reference_end + 1

        if _has_odd_escape_before(text, position) and parts and parts[-1] == "\\":
            parts.pop()
        parts.append(alt_text)
        position = image_end
    return "".join(parts)


def _find_closing_delimiter(
    text: str,
    start: int,
    opening: str,
    closing: str,
) -> int:
    if start >= len(text) or text[start] != opening:
        return -1
    depth = 1
    position = start + 1
    while position < len(text):
        character = text[position]
        if character in "\r\n":
            return -1
        if character == "\\":
            position += 2
            continue
        if character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return position
        position += 1
    return -1


def _find_parenthesized_destination(text: str, start: int) -> int:
    depth = 1
    quote: str | None = None
    in_angle_destination = False
    position = start + 1
    while position < len(text):
        character = text[position]
        if character in "\r\n":
            return -1
        if character == "\\":
            position += 2
            continue
        if quote:
            if character == quote:
                quote = None
        elif in_angle_destination:
            if character == ">":
                in_angle_destination = False
        elif character == "<" and depth == 1:
            in_angle_destination = True
        elif character in {'"', "'"}:
            quote = character
        elif character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return position
        position += 1
    return -1


def _line_end(text: str, start: int) -> int:
    newline = text.find("\n", start)
    return len(text) if newline < 0 else newline


def _has_odd_escape_before(text: str, position: int) -> bool:
    count = 0
    position -= 1
    while position >= 0 and text[position] == "\\":
        count += 1
        position -= 1
    return count % 2 == 1


def _unescape_markdown(text: str) -> str:
    parts: list[str] = []
    position = 0
    while position < len(text):
        if text[position] == "\\" and position + 1 < len(text):
            position += 1
        parts.append(text[position])
        position += 1
    return "".join(parts)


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
    text = sanitize_rag_text(text)
    sentences = [sentence.strip() for sentence in _SENTENCE_PATTERN.findall(text) if sentence.strip()]
    if not sentences:
        return []

    units: list[tuple[str, bool]] = []
    for sentence in sentences:
        if len(sentence) <= chunk_size:
            units.append((sentence, True))
        else:
            units.extend((fragment, False) for fragment in _split_overlong_text(sentence, chunk_size))

    drafts: list[RagChunkDraft] = []
    current: list[tuple[str, bool]] = []
    current_is_overlap_only = False
    for index, unit in enumerate(units):
        if not unit[1]:
            if current and not current_is_overlap_only:
                content = " ".join(value for value, _ in current)
                drafts.append(
                    RagChunkDraft(
                        content=content,
                        embedding_text=_embedding_text(content),
                        chunk_type=chunk_type,
                        page=page,
                    )
                )
                current = []
            current = []
            current_is_overlap_only = False
            drafts.append(
                RagChunkDraft(
                    content=unit[0],
                    embedding_text=_embedding_text(unit[0]),
                    chunk_type=chunk_type,
                    page=page,
                )
            )
            continue
        current.append(unit)
        current_is_overlap_only = False
        if len(" ".join(value for value, _ in current)) >= chunk_size and index < len(units) - 1:
            content = " ".join(value for value, _ in current)
            drafts.append(
                RagChunkDraft(
                    content=content,
                    embedding_text=_embedding_text(content),
                    chunk_type=chunk_type,
                    page=page,
                )
            )
            current = [current[-1]] if sentence_overlap and current[-1][1] else []
            current_is_overlap_only = bool(current)

    if current and not current_is_overlap_only:
        content = " ".join(value for value, _ in current)
        drafts.append(
            RagChunkDraft(
                content=content,
                embedding_text=_embedding_text(content),
                chunk_type=chunk_type,
                page=page,
            )
        )
    return drafts


def _split_overlong_text(text: str, chunk_size: int) -> list[str]:
    fragments: list[str] = []
    remaining = text.strip()
    while len(remaining) > chunk_size:
        whitespace_positions = [
            match.start()
            for match in re.finditer(r"\s+", remaining[: chunk_size + 1])
        ]
        boundary = whitespace_positions[-1] if whitespace_positions else chunk_size
        if boundary <= 0:
            boundary = chunk_size
        fragment = remaining[:boundary].strip()
        if fragment:
            fragments.append(fragment)
        remaining = remaining[boundary:].strip()
    if remaining:
        fragments.append(remaining)
    return fragments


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
        caption = sanitize_rag_text(figure.caption) if figure and figure.caption else ""
        caption_line = _caption_line(caption, _GENERIC_FIGURE_CAPTION)
        content_parts: list[str] = [caption_line] if caption_line else []
        for element in (figure, vision):
            if element:
                sanitized_content = sanitize_rag_text(element.content)
                if sanitized_content and sanitized_content not in content_parts:
                    content_parts.append(sanitized_content)
        content = "\n\n".join(content_parts)
        fallback = f"Figure asset on page {page}, image {image_index or 0}."
        if not content:
            content = fallback
        embedding_parts = list(content_parts)
        embedding_parts.append(text_context.get(page, ""))
        embedding_text = _embedding_text("\n\n".join(embedding_parts))
        if not embedding_text:
            if fallback not in content:
                content = "\n\n".join((content, fallback))
            embedding_text = fallback
        content = _bounded_text(content, chunk_size)
        embedding_text = _bounded_text(embedding_text, chunk_size)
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
    sanitized_content = sanitize_rag_text(element.content)
    lines = [line for line in sanitized_content.splitlines() if line.strip()]
    caption = sanitize_rag_text(element.caption) if element.caption else ""
    caption_line = _caption_line(caption, _GENERIC_TABLE_CAPTION)
    if len(lines) < 2:
        plain_content = "\n".join(part for part in (caption_line, sanitized_content) if part)
        return _build_text_drafts(plain_content, chunk_size, 0, chunk_type="table", page=element.page)

    header = lines[:2]
    caption_line = _bounded_table_caption(caption_line, header, chunk_size)
    content_prefix = [line for line in (caption_line, *header) if line]
    rows = [
        fragment
        for row in lines[2:]
        for fragment in _split_oversized_table_row(
            header,
            row,
            chunk_size,
            caption_line=caption_line,
        )
    ]
    if not rows:
        content = _bounded_text("\n".join(content_prefix), chunk_size)
        embedding_text = _join_table_embedding(caption_line, header[0], ())
        return [
            RagChunkDraft(
                content,
                _bounded_text(embedding_text, chunk_size),
                "table",
                page=element.page,
            )
        ]

    drafts: list[RagChunkDraft] = []
    current_rows: list[str] = []
    for row in rows:
        candidate = "\n".join((*content_prefix, *current_rows, row))
        candidate_embedding = _join_table_embedding(
            caption_line,
            header[0],
            [*current_rows, row],
        )
        if current_rows and (
            len(candidate) > chunk_size or len(candidate_embedding) > chunk_size
        ):
            content = "\n".join((*content_prefix, *current_rows))
            drafts.append(
                RagChunkDraft(
                    content,
                    _bounded_text(
                        _join_table_embedding(caption_line, header[0], current_rows),
                        chunk_size,
                    ),
                    "table",
                    page=element.page,
                )
            )
            current_rows = [row]
        else:
            current_rows.append(row)

    content = "\n".join((*content_prefix, *current_rows))
    drafts.append(
        RagChunkDraft(
            content,
            _bounded_text(
                _join_table_embedding(caption_line, header[0], current_rows),
                chunk_size,
            ),
            "table",
            page=element.page,
        )
    )
    return drafts


def _split_oversized_table_row(
    header: list[str],
    row: str,
    chunk_size: int,
    *,
    caption_line: str = "",
) -> list[str]:
    prefix = "\n".join(line for line in (caption_line, *header) if line) + "\n"
    if len(prefix) + len(row) <= chunk_size:
        return [row]

    cells = _markdown_table_cells(row)
    if not cells:
        return _split_overlong_text(row, max(1, chunk_size - len(prefix)))

    row_overhead = 3 * len(cells) + 1
    headers = _markdown_table_cells(header[0])
    embedding_overhead = len(caption_line) + (1 if caption_line else 0) + sum(
        len(headers[index] if index < len(headers) and headers[index] else f"Column {index + 1}") + 2
        for index in range(len(cells))
    ) + (2 * max(0, len(cells) - 1))
    payload_budget = min(
        chunk_size - len(prefix) - row_overhead,
        chunk_size - embedding_overhead,
    )
    if payload_budget < len(cells):
        return _split_overlong_text(row, max(1, chunk_size - len(prefix)))

    cell_budget = max(1, payload_budget // len(cells))
    cell_fragments = [
        _split_overlong_text(cell, cell_budget) or [""]
        for cell in cells
    ]
    fragments: list[str] = []
    for index in range(max(len(parts) for parts in cell_fragments)):
        values = [parts[index] if index < len(parts) else "" for parts in cell_fragments]
        fragments.append("| " + " | ".join(values) + " |")
    return fragments


def _bounded_text(text: str, chunk_size: int) -> str:
    if len(text) <= chunk_size:
        return text
    return _split_overlong_text(text, chunk_size)[0]


def _caption_line(caption: str, generic_pattern: re.Pattern[str]) -> str:
    if not caption:
        return ""
    if generic_pattern.fullmatch(caption):
        return caption
    return f"Caption: {caption}"


def _bounded_table_caption(caption_line: str, header: list[str], chunk_size: int) -> str:
    if not caption_line:
        return ""
    header_content_length = len("\n".join(header))
    header_embedding_length = len(_table_embedding_text(header[0], ()))
    budget = chunk_size - max(header_content_length, header_embedding_length) - 2
    if budget <= 0:
        return _bounded_text(caption_line, 1)
    return _bounded_text(caption_line, budget)


def _join_table_embedding(
    caption_line: str,
    header_row: str,
    rows: tuple[str, ...] | list[str],
) -> str:
    table_text = _table_embedding_text(header_row, rows)
    return "\n".join(part for part in (caption_line, table_text) if part)


def _table_embedding_text(header_row: str, rows: tuple[str, ...] | list[str]) -> str:
    headers = _markdown_table_cells(header_row)
    if not rows:
        return "; ".join(headers)

    embedding_rows: list[str] = []
    for row in rows:
        cells = _markdown_table_cells(row)
        values: list[str] = []
        for index, cell in enumerate(cells):
            if not cell:
                continue
            label = headers[index] if index < len(headers) and headers[index] else f"Column {index + 1}"
            values.append(f"{label}: {cell}")
        if values:
            embedding_rows.append("; ".join(values))
    return "\n".join(embedding_rows) or "; ".join(headers)


def _markdown_table_cells(row: str) -> list[str]:
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]

    cells: list[str] = []
    current: list[str] = []
    position = 0
    while position < len(stripped):
        character = stripped[position]
        if character == "\\" and position + 1 < len(stripped):
            position += 1
            current.append(stripped[position])
        elif character == "|":
            cells.append("".join(current).strip().replace("|", "/"))
            current = []
        else:
            current.append(character)
        position += 1
    cells.append("".join(current).strip().replace("|", "/"))
    return cells


def _text_context_by_page(elements: list[PdfElement]) -> dict[int, str]:
    contexts: dict[int, str] = {}
    for element in elements:
        content = sanitize_rag_text(element.content)
        if element.source_type == "text" and content:
            contexts[element.page] = (contexts.get(element.page, "") + "\n" + content)[-600:]
    return contexts


def _embedding_text(content: str) -> str:
    text = sanitize_rag_text(content)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _element_sort_key(element: PdfElement) -> tuple[int, int, int]:
    order = {"text": 0, "ocr": 1, "table": 2, "figure": 3, "vision": 4}
    return (element.page, order.get(element.source_type, 99), element.image_index or 0)
