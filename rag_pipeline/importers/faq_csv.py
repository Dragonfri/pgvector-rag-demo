from collections.abc import Callable, Sequence
from dataclasses import dataclass
import uuid

from rag_pipeline.adapters.faq import (
    FaqColumnMapping,
    FaqRowFailure,
    build_faq_ingestion_pipeline,
    parse_faq_csv,
)
from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.models import ChunkingOptions, IngestionRequest, SourceDocument


class FaqCsvNoSuccessfulRowsError(ValueError):
    pass


@dataclass(frozen=True)
class FaqImportDocument:
    document_id: str
    source_id: str
    row_number: int


@dataclass(frozen=True)
class FaqImportResult:
    filename: str
    total_rows: int
    documents: tuple[FaqImportDocument, ...]
    failures: tuple[FaqRowFailure, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "total_rows": self.total_rows,
            "succeeded": len(self.documents),
            "failed": len(self.failures),
            "documents": [
                {
                    "document_id": item.document_id,
                    "source_id": item.source_id,
                    "row_number": item.row_number,
                }
                for item in self.documents
            ],
            "failures": [
                {"row_number": item.row_number, "reason": item.reason}
                for item in self.failures
            ],
        }


def _new_document_id() -> str:
    return str(uuid.uuid4())


def _no_success_error(
    failures: Sequence[FaqRowFailure],
) -> FaqCsvNoSuccessfulRowsError:
    ordered = sorted(failures, key=lambda item: item.row_number)
    first = ordered[0]
    return FaqCsvNoSuccessfulRowsError(
        "FAQ CSV에서 저장된 행이 없습니다. "
        f"실패 {len(ordered)}건, 첫 실패: {first.row_number}행 {first.reason}"
    )


class FaqCsvImporter:
    def __init__(
        self,
        *,
        pipeline: IngestionPipeline | None = None,
        pipeline_factory: Callable[[], IngestionPipeline] = build_faq_ingestion_pipeline,
        document_id_factory: Callable[[], str] = _new_document_id,
    ) -> None:
        self._pipeline = pipeline
        self._pipeline_factory = pipeline_factory
        self._document_id_factory = document_id_factory

    def import_csv(
        self,
        *,
        scope_id: str,
        upload_title: str,
        filename: str,
        content_type: str | None,
        raw_bytes: bytes,
        mapping: FaqColumnMapping,
        chunking: ChunkingOptions,
    ) -> FaqImportResult:
        parsed = parse_faq_csv(raw_bytes, filename, upload_title, mapping)
        if not parsed.rows:
            raise _no_success_error(parsed.failures)

        pipeline = self._pipeline or self._pipeline_factory()
        documents: list[FaqImportDocument] = []
        failures = list(parsed.failures)
        for row in parsed.rows:
            document_id = self._document_id_factory()
            request = IngestionRequest(
                document_id=document_id,
                scope_id=scope_id,
                source=SourceDocument(
                    source_type="faq",
                    source_id=row.source_id,
                    title=row.title,
                    filename=filename,
                    content_type=content_type or "text/csv",
                    content=row.content.encode("utf-8"),
                    metadata=row.metadata,
                ),
                chunking=chunking,
            )
            try:
                pipeline.ingest(request)
            except Exception:
                failures.append(
                    FaqRowFailure(row.row_number, "행 저장에 실패했습니다.")
                )
                continue
            documents.append(
                FaqImportDocument(document_id, row.source_id, row.row_number)
            )

        ordered_failures = tuple(sorted(failures, key=lambda item: item.row_number))
        if not documents:
            raise _no_success_error(ordered_failures)
        return FaqImportResult(
            filename,
            parsed.total_rows,
            tuple(documents),
            ordered_failures,
        )
