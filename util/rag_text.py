from pathlib import Path


SUPPORTED_SUFFIXES = {".txt", ".md"}
SUPPORTED_CONTENT_TYPES = {"text/plain", "text/markdown", "text/x-markdown"}


def extract_text(filename: str, content_type: str | None, raw_bytes: bytes) -> str:
    suffix = Path(filename or "").suffix.lower()
    normalized_content_type = (content_type or "").split(";")[0].strip().lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("지원하지 않는 파일 형식입니다. 첫 데모에서는 .txt, .md 파일만 지원합니다.")
    if normalized_content_type and normalized_content_type not in SUPPORTED_CONTENT_TYPES:
        raise ValueError("지원하지 않는 파일 형식입니다. 첫 데모에서는 .txt, .md 파일만 지원합니다.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("문서를 UTF-8 텍스트로 읽을 수 없습니다.") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("문서 내용이 비어 있습니다.")
    return text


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
