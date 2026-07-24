from dataclasses import dataclass
from pathlib import Path

from util.rag_pdf import PdfAsset, PdfConversion, extract_pdf

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}
SUPPORTED_CONTENT_TYPES = {"text/plain", "text/markdown", "text/x-markdown", "application/pdf"}


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    assets: tuple[PdfAsset, ...]
    pdf_conversion: PdfConversion | None = None


def extract_document(
    filename: str,
    content_type: str | None,
    raw_bytes: bytes,
    *,
    asset_url_prefix: str = "rag-assets",
    pdf_collect_ocr_candidates: bool = True,
    pdf_ocr_min_text_chars: int = 80,
    pdf_ocr_render_dpi: int = 150,
) -> ExtractedDocument:
    suffix = Path(filename or "").suffix.lower()
    normalized_content_type = (content_type or "").split(";")[0].strip().lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("지원하지 않는 파일 형식입니다. .txt, .md, .pdf 파일만 지원합니다.")
    if normalized_content_type and normalized_content_type not in SUPPORTED_CONTENT_TYPES:
        raise ValueError("지원하지 않는 파일 형식입니다. .txt, .md, .pdf 파일만 지원합니다.")

    if suffix == ".pdf":
        conversion = extract_pdf(
            filename,
            raw_bytes,
            asset_url_prefix=asset_url_prefix,
            collect_ocr_candidates=pdf_collect_ocr_candidates,
            ocr_min_text_chars=pdf_ocr_min_text_chars,
            ocr_render_dpi=pdf_ocr_render_dpi,
        )
        return ExtractedDocument(
            text=conversion.markdown,
            assets=conversion.assets,
            pdf_conversion=conversion,
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("문서를 UTF-8 텍스트로 읽을 수 없습니다.") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("문서 내용이 비어 있습니다.")
    return ExtractedDocument(text=text, assets=())


def extract_text(filename: str, content_type: str | None, raw_bytes: bytes) -> str:
    return extract_document(filename, content_type, raw_bytes).text


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size는 1 이상이어야 합니다.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap은 0 이상이고 chunk_size보다 작아야 합니다.")

    normalized = "\n".join(
        line.rstrip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(normalized):
        end = start + chunk_size
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start += step

    return chunks
