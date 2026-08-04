import hashlib
from dataclasses import dataclass, field
import uuid

from util.rag_assets import get_document_asset_path
from util.rag_images import prepare_image_for_model


@dataclass(frozen=True)
class RagImageInput:
    label: str
    source_number: int
    content: bytes = field(repr=False)
    content_type: str


def deduplicate_chunks(chunks: list[dict], limit: int) -> list[dict]:
    if limit <= 0:
        return []

    result: list[dict] = []
    seen: set[tuple] = set()
    for chunk in chunks:
        identity = _chunk_identity(chunk)
        if identity in seen:
            continue
        seen.add(identity)
        result.append(chunk)
        if len(result) >= limit:
            break
    return result


def load_retrieved_images(
    chunks: list[dict],
    max_images: int,
    max_side: int,
) -> tuple[RagImageInput, ...]:
    if max_side <= 0:
        raise ValueError("max_side must be positive.")
    if max_images <= 0:
        return ()

    images: list[RagImageInput] = []
    seen_figures: set[tuple[str, int, int]] = set()
    for source_number, chunk in enumerate(chunks, start=1):
        if len(images) >= max_images or chunk.get("chunk_type") != "figure":
            continue

        figure = _figure_metadata(chunk)
        if figure is None or figure in seen_figures:
            continue
        seen_figures.add(figure)

        document_id, _, _ = figure
        filename = chunk.get("asset_filename")
        if not isinstance(filename, str) or not filename:
            continue

        try:
            asset_path = get_document_asset_path(document_id, filename)
            if asset_path is None:
                continue
            prepared = prepare_image_for_model(asset_path.read_bytes(), max_side)
        except Exception:
            continue

        images.append(
            RagImageInput(
                label=f"IMG{len(images) + 1}",
                source_number=source_number,
                content=prepared.content,
                content_type=prepared.content_type,
            )
        )
    return tuple(images)


def _figure_metadata(chunk: dict) -> tuple[str, int, int] | None:
    document_id = chunk.get("document_id")
    page = chunk.get("page")
    image_index = chunk.get("image_index")
    if not isinstance(page, int) or isinstance(page, bool):
        return None
    if not isinstance(image_index, int) or isinstance(image_index, bool):
        return None
    try:
        normalized_document_id = str(uuid.UUID(str(document_id)))
    except (ValueError, AttributeError, TypeError):
        return None
    return normalized_document_id, page, image_index


def _chunk_identity(chunk: dict) -> tuple:
    structured_fields = ("document_id", "page", "image_index")
    if all(chunk.get(field) is not None for field in structured_fields):
        return ("figure", *(chunk[field] for field in structured_fields))

    content = " ".join(str(chunk.get("content", "") or "").split())
    fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return ("content", fingerprint)
