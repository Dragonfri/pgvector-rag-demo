from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_pipeline.core.models import (
    BinaryAsset,
    DocumentElement,
    NormalizedDocument,
    ProcessingReport,
    SourceDocument,
    metadata_to_jsonable,
)

from .errors import KordocDocumentError
from .formats import DocumentFormat, validate_document_source


SUPPORTED_ASSET_MEDIA_TYPES = frozenset(
    {
        "image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp",
        "image/wmf", "image/emf",
    }
)
PERMANENT_CODES = frozenset(
    {
        "UNSUPPORTED_FORMAT", "ENCRYPTED", "DRM_PROTECTED", "CORRUPTED",
        "DECOMPRESSION_BOMB", "ZIP_BOMB", "IMAGE_BASED_PDF", "NO_SECTIONS",
        "PARSE_ERROR", "OUTPUT_TOO_LARGE", "EMPTY_INPUT", "FILE_NOT_FOUND",
    }
)


@dataclass(frozen=True)
class KordocLimits:
    max_pages: int
    max_markdown_bytes: int
    max_assets: int
    max_asset_bytes: int
    max_total_asset_bytes: int

    def __post_init__(self) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in self.__dict__.values()):
            raise ValueError("Kordoc limits must be positive integers")


@dataclass(frozen=True)
class _ImageHolder:
    entry: dict[str, Any]
    page: int | None
    caption: str | None
    bbox: dict[str, Any] | None


class KordocDocumentLoader:
    def __init__(self, process, limits: KordocLimits, *, temp_root: str | Path | None = None) -> None:
        self.process = process
        self.limits = limits
        self.temp_root = Path(temp_root).resolve() if temp_root else None

    def load(self, source: SourceDocument, *, asset_url_prefix: str) -> NormalizedDocument:
        document_format = validate_document_source(source)
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            request_root = Path(temporary).resolve()
            input_path = request_root / f"input{document_format.extension}"
            input_path.write_bytes(source.content)
            force_ocr = document_format.is_image
            assets_root = request_root / "assets-1"
            response = self._parse(input_path, assets_root, ocr=force_ocr)
            result = self._result_or_raise(response, allow_image_pdf_retry=document_format.extension == ".pdf")
            quality = result.get("qualitySummary") or {}
            candidate_pages = quality.get("ocrCandidatePages") or ()
            ocr_candidate_count = (
                len(candidate_pages) if isinstance(candidate_pages, (list, tuple)) else 0
            )
            used_ocr = force_ocr
            if not force_ocr and quality.get("needsOcr") is True:
                ocr_candidate_count = max(1, ocr_candidate_count)
                used_ocr = True
                assets_root = request_root / "assets-2"
                response = self._parse(input_path, assets_root, ocr=True)
                result = self._result_or_raise(response, allow_image_pdf_retry=False)
            return self._convert_result(
                source,
                document_format,
                result,
                response,
                assets_root,
                asset_url_prefix.rstrip("/"),
                used_ocr,
                ocr_candidate_count,
            )

    def _parse(self, input_path: Path, assets_root: Path, *, ocr: bool) -> dict[str, Any]:
        assets_root.mkdir()
        return self.process.request(
            {
                "cmd": "parse",
                "file": str(input_path),
                "options": {
                    "tableFormat": "gfm",
                    "removeHeaderFooter": True,
                    "dedupeRunningHeaders": True,
                    "images": True,
                    "ocr": ocr,
                },
                "transport": {"images": "files", "assetsDir": str(assets_root)},
            }
        )

    def _result_or_raise(self, response: dict[str, Any], *, allow_image_pdf_retry: bool) -> dict[str, Any]:
        top_error = response.get("error")
        if isinstance(top_error, dict):
            self._raise_failure(str(top_error.get("code") or "PARSE_ERROR"))
        result = response.get("result")
        if not isinstance(result, dict):
            raise KordocDocumentError("문서 변환 결과 형식이 올바르지 않습니다.", code="KORDOC_INVALID_RESPONSE")
        if result.get("success") is not True:
            code = str(result.get("code") or "PARSE_ERROR")
            if allow_image_pdf_retry and code == "IMAGE_BASED_PDF":
                return {"success": True, "qualitySummary": {"needsOcr": True}}
            self._raise_failure(code)
        return result

    @staticmethod
    def _raise_failure(code: str) -> None:
        if code == "MISSING_DEPENDENCY":
            raise KordocDocumentError("문서 변환 실행 환경이 올바르지 않습니다.", code="KORDOC_CONFIGURATION_ERROR")
        stable = code if code in PERMANENT_CODES else "PARSE_ERROR"
        raise KordocDocumentError("지원하지 않거나 손상된 문서입니다.", code=f"KORDOC_{stable}")

    def _convert_result(
        self,
        source: SourceDocument,
        document_format: DocumentFormat,
        result: dict[str, Any],
        response: dict[str, Any],
        assets_root: Path,
        asset_url_prefix: str,
        used_ocr: bool,
        ocr_candidate_count: int,
    ) -> NormalizedDocument:
        detected = result.get("fileType")
        if detected not in document_format.kordoc_types:
            raise KordocDocumentError("파일 확장자와 실제 문서 형식이 다릅니다.", code="KORDOC_FORMAT_MISMATCH")
        markdown = result.get("markdown")
        if not isinstance(markdown, str):
            raise KordocDocumentError("문서 변환 결과 형식이 올바르지 않습니다.", code="KORDOC_INVALID_RESPONSE")
        if len(markdown.encode("utf-8")) > self.limits.max_markdown_bytes:
            raise KordocDocumentError("변환된 문서 본문이 허용 크기를 초과했습니다.", code="MARKDOWN_TOO_LARGE")
        page_count = result.get("pageCount")
        if page_count is not None and (isinstance(page_count, bool) or not isinstance(page_count, int) or page_count <= 0):
            raise KordocDocumentError("문서 페이지 정보가 올바르지 않습니다.", code="KORDOC_INVALID_RESPONSE")
        if page_count is not None and page_count > self.limits.max_pages:
            raise KordocDocumentError("문서 페이지 수가 허용 범위를 초과했습니다.", code="PAGE_LIMIT_EXCEEDED")

        blocks = result.get("blocks") or []
        if not isinstance(blocks, list):
            raise KordocDocumentError("문서 블록 정보가 올바르지 않습니다.", code="KORDOC_INVALID_RESPONSE")
        holders = self._image_holders(result, blocks)
        assets, asset_info, replacements = self._load_assets(
            holders, response.get("assetsDir"), assets_root
        )
        for original, safe_name in replacements.items():
            markdown = markdown.replace(f"({original})", f"({asset_url_prefix}/{safe_name})")
        elements = self._map_elements(blocks, holders, asset_info)
        if not markdown.strip() and not assets:
            raise KordocDocumentError("문서에서 처리할 내용을 찾을 수 없습니다.", code="EMPTY_DOCUMENT")
        warnings = tuple(self._warning_text(value) for value in result.get("warnings") or ())
        if used_ocr and ocr_candidate_count == 0:
            ocr_candidate_count = page_count or 1
        return NormalizedDocument(
            source_type=source.source_type,
            source_id=source.source_id,
            title=source.title,
            content=markdown,
            content_type=source.content_type,
            elements=elements,
            assets=assets,
            metadata={
                **metadata_to_jsonable(source.metadata),
                "detected_format": detected,
                "page_count": page_count,
            },
            processing=ProcessingReport(
                {
                    "ocr_candidates": ocr_candidate_count,
                    "ocr_succeeded": ocr_candidate_count if used_ocr else 0,
                    "assets_extracted": len(assets),
                },
                warnings,
            ),
        )

    def _image_holders(self, result: dict[str, Any], blocks: list[Any]) -> tuple[_ImageHolder, ...]:
        holders: list[_ImageHolder] = []
        images = result.get("images")
        if isinstance(images, list):
            for entry in images:
                if not isinstance(entry, dict):
                    raise KordocDocumentError("추출 이미지 정보가 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")
                holders.append(_ImageHolder(entry, None, None, None))
        elif images is not None:
            raise KordocDocumentError("추출 이미지 정보가 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")

        def walk(values: Any, inherited_page: int | None = None, depth: int = 0) -> None:
            if not isinstance(values, list) or depth > 64:
                return
            for block in values:
                if not isinstance(block, dict):
                    continue
                page = block.get("pageNumber")
                bbox = block.get("bbox")
                bbox_page = bbox.get("page") if isinstance(bbox, dict) else None
                page = page if isinstance(page, int) and not isinstance(page, bool) and page > 0 else (
                    bbox_page if isinstance(bbox_page, int) and not isinstance(bbox_page, bool) and bbox_page > 0 else inherited_page
                )
                image_data = block.get("imageData")
                if isinstance(image_data, dict):
                    caption = block.get("text") or block.get("caption")
                    holders.append(_ImageHolder(image_data, page, caption if isinstance(caption, str) else None, block.get("bbox") if isinstance(block.get("bbox"), dict) else None))
                walk(block.get("children"), page, depth + 1)
                table = block.get("table")
                if isinstance(table, dict):
                    cells = table.get("cells")
                    if isinstance(cells, list):
                        for row in cells:
                            if isinstance(row, list):
                                for cell in row:
                                    if isinstance(cell, dict):
                                        walk(cell.get("blocks"), page, depth + 1)
                    walk(table.get("captionBlocks"), page, depth + 1)

        walk(blocks)
        return tuple(holders)

    def _load_assets(
        self,
        holders: tuple[_ImageHolder, ...],
        returned_dir: Any,
        assets_root: Path,
    ) -> tuple[tuple[BinaryAsset, ...], dict[str, dict[str, Any]], dict[str, str]]:
        if not holders:
            return (), {}, {}
        if not isinstance(returned_dir, str):
            raise KordocDocumentError("추출 이미지 경로가 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")
        output_dir = Path(returned_dir)
        resolved_output = output_dir.resolve()
        expected_root = assets_root.resolve()
        if output_dir.is_symlink() or not resolved_output.is_relative_to(expected_root):
            raise KordocDocumentError("추출 이미지 경로가 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")
        unique: dict[str, dict[str, Any]] = {}
        replacements: dict[str, str] = {}
        total = 0
        for holder in holders:
            entry = holder.entry
            data_ref = entry.get("dataRef")
            name = data_ref.get("path") if isinstance(data_ref, dict) else None
            media_type = entry.get("mimeType")
            if (
                not isinstance(name, str) or Path(name).name != name or name.startswith(".")
                or "/" in name or "\\" in name or media_type not in SUPPORTED_ASSET_MEDIA_TYPES
            ):
                raise KordocDocumentError("추출 이미지 정보가 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")
            expected_bytes = data_ref.get("byteLength")
            if expected_bytes is not None and (isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0):
                raise KordocDocumentError("추출 이미지 정보가 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")
            existing = unique.get(name)
            if existing is None:
                path = resolved_output / name
                resolved = path.resolve()
                if path.is_symlink() or not resolved.is_relative_to(resolved_output) or not path.is_file():
                    raise KordocDocumentError("추출 이미지 파일이 올바르지 않습니다.", code="KORDOC_INVALID_ASSET")
                content = path.read_bytes()
                if not content or len(content) > self.limits.max_asset_bytes:
                    raise KordocDocumentError("추출 이미지가 허용 크기를 초과했습니다.", code="ASSET_LIMIT_EXCEEDED")
                if expected_bytes is not None and expected_bytes != len(content):
                    raise KordocDocumentError("추출 이미지 크기가 일치하지 않습니다.", code="KORDOC_INVALID_ASSET")
                total += len(content)
                if len(unique) + 1 > self.limits.max_assets or total > self.limits.max_total_asset_bytes:
                    raise KordocDocumentError("추출 이미지가 허용 범위를 초과했습니다.", code="ASSET_LIMIT_EXCEEDED")
                unique[name] = {"content": content, "content_type": media_type, "page": holder.page, "bbox": holder.bbox}
            else:
                if existing["content_type"] != media_type or (expected_bytes is not None and expected_bytes != len(existing["content"])):
                    raise KordocDocumentError("추출 이미지 정보가 일치하지 않습니다.", code="KORDOC_INVALID_ASSET")
                if existing["page"] is None and holder.page is not None:
                    existing["page"] = holder.page
                    existing["bbox"] = holder.bbox
            original = entry.get("filename")
            if isinstance(original, str):
                replacements[original] = name

        page_counts: dict[int, int] = {}
        assets: list[BinaryAsset] = []
        asset_info: dict[str, dict[str, Any]] = {}
        for name, value in unique.items():
            page = value["page"] or 1
            page_counts[page] = page_counts.get(page, 0) + 1
            index = page_counts[page]
            bbox = value.get("bbox") or {}
            metadata = {
                "page": page,
                "image_index": index,
                "width": _positive_number(bbox.get("width")),
                "height": _positive_number(bbox.get("height")),
            }
            metadata = {key: item for key, item in metadata.items() if item is not None}
            asset = BinaryAsset(name, value["content_type"], value["content"], metadata)
            assets.append(asset)
            asset_info[name] = metadata
        return tuple(assets), asset_info, replacements

    def _map_elements(
        self,
        blocks: list[Any],
        holders: tuple[_ImageHolder, ...],
        asset_info: dict[str, dict[str, Any]],
    ) -> tuple[DocumentElement, ...]:
        elements: list[DocumentElement] = []
        emitted_assets: set[str] = set()

        holder_candidates: dict[str, list[_ImageHolder]] = {}
        for holder in holders:
            data_ref = holder.entry.get("dataRef")
            name = data_ref.get("path") if isinstance(data_ref, dict) else None
            if isinstance(name, str) and name in asset_info:
                holder_candidates.setdefault(name, []).append(holder)

        def append_figure(
            name: str,
            *,
            page: int | None = None,
            caption: str | None = None,
        ) -> None:
            if name in emitted_assets or name not in asset_info:
                return
            emitted_assets.add(name)
            metadata = {**asset_info[name], "asset_filename": name}
            if page is not None:
                metadata["page"] = page
            if caption:
                metadata["caption"] = caption
            elements.append(
                DocumentElement("figure", caption or name, metadata)
            )

        def walk(values: Any, inherited_page: int | None = None, depth: int = 0) -> None:
            if not isinstance(values, list) or depth > 64:
                return
            for block in values:
                if not isinstance(block, dict):
                    continue
                page_value = block.get("pageNumber")
                bbox = block.get("bbox")
                bbox_page = bbox.get("page") if isinstance(bbox, dict) else None
                page = page_value if isinstance(page_value, int) and not isinstance(page_value, bool) and page_value > 0 else (
                    bbox_page if isinstance(bbox_page, int) and not isinstance(bbox_page, bool) and bbox_page > 0 else inherited_page or 1
                )
                block_type = block.get("type")
                text = block.get("text")
                if block_type == "image":
                    image_data = block.get("imageData")
                    data_ref = image_data.get("dataRef") if isinstance(image_data, dict) else None
                    name = data_ref.get("path") if isinstance(data_ref, dict) else None
                    if isinstance(name, str):
                        caption = text if isinstance(text, str) and text.strip() else None
                        append_figure(name, page=page, caption=caption)
                elif block_type == "table":
                    table = block.get("table")
                    table_content = _table_to_gfm(table)
                    if table_content:
                        metadata: dict[str, Any] = {"page": page}
                        caption = table.get("caption") if isinstance(table, dict) else None
                        if isinstance(caption, str) and caption.strip():
                            metadata["caption"] = caption
                        elements.append(DocumentElement("table", table_content, metadata))
                elif isinstance(text, str) and text.strip():
                    elements.append(DocumentElement("text", text, {"page": page}))
                walk(block.get("children"), page, depth + 1)
                table = block.get("table")
                if isinstance(table, dict):
                    cells = table.get("cells")
                    if isinstance(cells, list):
                        for row in cells:
                            if isinstance(row, list):
                                for cell in row:
                                    if isinstance(cell, dict):
                                        walk(cell.get("blocks"), page, depth + 1)
                    walk(table.get("captionBlocks"), page, depth + 1)

        walk(blocks)
        for name in asset_info:
            if name in emitted_assets:
                continue
            holder = max(
                holder_candidates[name],
                key=lambda value: (value.caption is not None, value.page is not None),
            )
            append_figure(name, page=holder.page, caption=holder.caption)
        return tuple(elements)

    @staticmethod
    def _warning_text(warning: Any) -> str:
        if not isinstance(warning, dict):
            return "KORDOC_WARNING"
        code = str(warning.get("code") or "KORDOC_WARNING")[:80]
        page = warning.get("page")
        return f"{code}: page {page}" if isinstance(page, int) and page > 0 else code

    def close(self) -> None:
        self.process.close()


def _positive_number(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return max(1, round(value))


def _table_to_gfm(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    raw_rows = value.get("cells")
    if not isinstance(raw_rows, list) or not raw_rows:
        return ""
    rows: list[list[str]] = []
    width = 0
    for raw_row in raw_rows:
        if not isinstance(raw_row, list):
            continue
        row = []
        for cell in raw_row:
            text = cell.get("text") if isinstance(cell, dict) else ""
            row.append(_escape_gfm_cell(text if isinstance(text, str) else ""))
        width = max(width, len(row))
        rows.append(row)
    if not rows or width == 0:
        return ""
    rows = [row + [""] * (width - len(row)) for row in rows]
    if value.get("hasHeader") is True:
        header, body = rows[0], rows[1:]
    else:
        header = [f"Column {index}" for index in range(1, width + 1)]
        body = rows
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def _escape_gfm_cell(value: str) -> str:
    return value.strip().replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")
