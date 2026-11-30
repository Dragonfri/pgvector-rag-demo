from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from rag_pipeline.core.models import SourceDocument

from .errors import KordocDocumentError


@dataclass(frozen=True)
class DocumentFormat:
    extension: str
    media_types: frozenset[str]
    magic_family: str
    kordoc_types: frozenset[str]
    is_image: bool = False


SUPPORTED_DOCUMENT_FORMATS: Mapping[str, DocumentFormat] = MappingProxyType(
    {
        ".pdf": DocumentFormat(".pdf", frozenset({"application/pdf"}), "pdf", frozenset({"pdf"})),
        ".hwp": DocumentFormat(
            ".hwp",
            frozenset({"application/x-hwp", "application/haansofthwp", "application/octet-stream"}),
            "ole",
            frozenset({"hwp", "hwp3"}),
        ),
        ".hwpx": DocumentFormat(
            ".hwpx",
            frozenset({"application/hwp+zip", "application/zip", "application/octet-stream"}),
            "zip",
            frozenset({"hwpx"}),
        ),
        ".hml": DocumentFormat(
            ".hml",
            frozenset({"application/xml", "text/xml", "application/octet-stream"}),
            "xml",
            frozenset({"hwpml"}),
        ),
        ".hwpml": DocumentFormat(
            ".hwpml",
            frozenset({"application/xml", "text/xml", "application/octet-stream"}),
            "xml",
            frozenset({"hwpml"}),
        ),
        ".xls": DocumentFormat(
            ".xls",
            frozenset({"application/vnd.ms-excel", "application/octet-stream"}),
            "ole",
            frozenset({"xls"}),
        ),
        ".xlsx": DocumentFormat(
            ".xlsx",
            frozenset({"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/zip", "application/octet-stream"}),
            "zip",
            frozenset({"xlsx"}),
        ),
        ".docx": DocumentFormat(
            ".docx",
            frozenset({"application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/zip", "application/octet-stream"}),
            "zip",
            frozenset({"docx"}),
        ),
        ".pptx": DocumentFormat(
            ".pptx",
            frozenset({"application/vnd.openxmlformats-officedocument.presentationml.presentation", "application/zip", "application/octet-stream"}),
            "zip",
            frozenset({"pptx"}),
        ),
        ".png": DocumentFormat(".png", frozenset({"image/png"}), "png", frozenset({"image"}), True),
        ".jpg": DocumentFormat(".jpg", frozenset({"image/jpeg"}), "jpeg", frozenset({"image"}), True),
        ".jpeg": DocumentFormat(".jpeg", frozenset({"image/jpeg"}), "jpeg", frozenset({"image"}), True),
        ".webp": DocumentFormat(".webp", frozenset({"image/webp"}), "webp", frozenset({"image"}), True),
    }
)
SUPPORTED_DOCUMENT_EXTENSIONS = frozenset(SUPPORTED_DOCUMENT_FORMATS)


def validate_document_source(source: SourceDocument) -> DocumentFormat:
    suffix = Path(source.filename or "").suffix.lower()
    document_format = SUPPORTED_DOCUMENT_FORMATS.get(suffix)
    if document_format is None:
        raise KordocDocumentError(
            "지원하지 않는 문서 형식입니다.", code="UNSUPPORTED_DOCUMENT_FORMAT"
        )
    media_type = (source.content_type or "").split(";", 1)[0].strip().lower()
    if media_type not in document_format.media_types:
        raise KordocDocumentError(
            "파일 확장자와 콘텐츠 형식이 일치하지 않습니다.",
            code="DOCUMENT_MEDIA_TYPE_MISMATCH",
        )
    if not _matches_magic(source.content, document_format.magic_family):
        raise KordocDocumentError(
            "파일 확장자와 실제 문서 형식이 일치하지 않습니다.",
            code="DOCUMENT_MAGIC_MISMATCH",
        )
    return document_format


def _matches_magic(content: bytes, family: str) -> bool:
    if not content:
        return False
    if family == "pdf":
        return content[:1024].lstrip().startswith(b"%PDF-")
    if family == "ole":
        return content.startswith(bytes.fromhex("D0CF11E0A1B11AE1"))
    if family == "zip":
        return content.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"))
    if family == "xml":
        return content.lstrip(b"\xef\xbb\xbf\x00\t\r\n ").startswith(b"<")
    if family == "png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if family == "jpeg":
        return content.startswith(b"\xff\xd8\xff")
    if family == "webp":
        return len(content) >= 12 and content.startswith(b"RIFF") and content[8:12] == b"WEBP"
    return False
