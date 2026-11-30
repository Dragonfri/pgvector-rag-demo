import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import os
from collections.abc import Mapping

from rag_pipeline.adapters.existing import (
    LocalAssetRepository,
    OpenAIEmbedder,
    PgvectorDocumentRepository,
)
from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.models import (
    ChunkDraft,
    ChunkingOptions,
    Metadata,
    NormalizedDocument,
    SourceDocument,
    freeze_metadata,
)


class FaqConfigurationError(RuntimeError):
    pass


class FaqCsvFormatError(ValueError):
    pass


@dataclass(frozen=True)
class FaqColumnMapping:
    question: str
    answer: str
    source_id: str | None = None
    title: str | None = None

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "FaqColumnMapping":
        values = os.environ if environment is None else environment

        def required(name: str, default: str) -> str:
            value = values.get(name, default).strip()
            if not value:
                raise FaqConfigurationError(f"{name} must not be empty.")
            return value

        def optional(name: str) -> str | None:
            value = values.get(name, "").strip()
            return value or None

        mapping = cls(
            question=required("RAG_FAQ_QUESTION_COLUMN", "question"),
            answer=required("RAG_FAQ_ANSWER_COLUMN", "answer"),
            source_id=optional("RAG_FAQ_ID_COLUMN"),
            title=optional("RAG_FAQ_TITLE_COLUMN"),
        )
        if mapping.question == mapping.answer:
            raise FaqConfigurationError(
                "RAG_FAQ_QUESTION_COLUMN and RAG_FAQ_ANSWER_COLUMN must differ."
            )
        for name, value in (
            ("RAG_FAQ_ID_COLUMN", mapping.source_id),
            ("RAG_FAQ_TITLE_COLUMN", mapping.title),
        ):
            if value in {mapping.question, mapping.answer}:
                raise FaqConfigurationError(
                    f"{name} must differ from question and answer columns."
                )
        return mapping


@dataclass(frozen=True)
class FaqRow:
    row_number: int
    source_id: str
    title: str
    content: str
    metadata: Metadata

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))


@dataclass(frozen=True)
class FaqRowFailure:
    row_number: int
    reason: str


@dataclass(frozen=True)
class FaqCsvParseResult:
    total_rows: int
    rows: tuple[FaqRow, ...]
    failures: tuple[FaqRowFailure, ...]


def _decode_csv(raw_bytes: bytes) -> str:
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FaqCsvFormatError("FAQ CSV는 UTF-8 형식이어야 합니다.") from exc


def _read_csv_records(decoded: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    reader = csv.reader(StringIO(decoded, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration as exc:
        raise FaqCsvFormatError("FAQ CSV가 비어 있습니다.") from exc
    except csv.Error as exc:
        raise FaqCsvFormatError("FAQ CSV 형식이 올바르지 않습니다.") from exc

    records: list[tuple[int, list[str]]] = []
    while True:
        row_number = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise FaqCsvFormatError("FAQ CSV 형식이 올바르지 않습니다.") from exc
        records.append((row_number, row))
    if not records:
        raise FaqCsvFormatError("FAQ CSV에 데이터 행이 없습니다.")
    return header, records


def _validate_headers(
    raw_header: list[str],
    mapping: FaqColumnMapping,
) -> list[str]:
    headers = [name.strip() for name in raw_header]
    if not headers or any(not name for name in headers):
        raise FaqCsvFormatError("FAQ CSV 헤더 이름은 비어 있을 수 없습니다.")
    if len(set(headers)) != len(headers):
        raise FaqCsvFormatError("FAQ CSV 헤더 이름은 중복될 수 없습니다.")

    required = [mapping.question, mapping.answer]
    required.extend(
        name for name in (mapping.source_id, mapping.title) if name is not None
    )
    missing = [name for name in required if name not in headers]
    if missing:
        raise FaqCsvFormatError(
            f"FAQ CSV에 설정된 열이 없습니다: {', '.join(missing)}"
        )
    return headers


def _hash_source_id(question: str, answer: str) -> str:
    normalized_question = " ".join(question.split())
    normalized_answer = " ".join(answer.split())
    digest = hashlib.sha256(
        f"{normalized_question}\n{normalized_answer}".encode("utf-8")
    ).hexdigest()
    return f"faq:{digest}"


def parse_faq_csv(
    raw_bytes: bytes,
    filename: str,
    upload_title: str,
    mapping: FaqColumnMapping,
) -> FaqCsvParseResult:
    header, records = _read_csv_records(_decode_csv(raw_bytes))
    headers = _validate_headers(header, mapping)
    mapped_columns = {
        name
        for name in (
            mapping.question,
            mapping.answer,
            mapping.source_id,
            mapping.title,
        )
        if name is not None
    }
    rows: list[FaqRow] = []
    failures: list[FaqRowFailure] = []

    for row_number, raw_values in records:
        if not raw_values or all(not value.strip() for value in raw_values):
            failures.append(FaqRowFailure(row_number, "row is empty"))
            continue
        if len(raw_values) > len(headers):
            failures.append(
                FaqRowFailure(row_number, "row has more values than headers")
            )
            continue

        padded = raw_values + [""] * (len(headers) - len(raw_values))
        values = {
            name: value.strip() for name, value in zip(headers, padded, strict=True)
        }
        question = values[mapping.question]
        answer = values[mapping.answer]
        if not question:
            failures.append(FaqRowFailure(row_number, "question is empty"))
            continue
        if not answer:
            failures.append(FaqRowFailure(row_number, "answer is empty"))
            continue

        explicit_source_id = values[mapping.source_id] if mapping.source_id else ""
        row_title = values[mapping.title] if mapping.title else ""
        rows.append(
            FaqRow(
                row_number=row_number,
                source_id=explicit_source_id or _hash_source_id(question, answer),
                title=row_title or upload_title.strip(),
                content=f"Question: {question}\n\nAnswer: {answer}",
                metadata={
                    "row_number": row_number,
                    "filename": filename,
                    "fields": {
                        name: value
                        for name, value in values.items()
                        if name not in mapped_columns
                    },
                },
            )
        )

    return FaqCsvParseResult(len(records), tuple(rows), tuple(failures))


class FaqDocumentLoader:
    def load(
        self,
        source: SourceDocument,
        *,
        asset_url_prefix: str,
    ) -> NormalizedDocument:
        if source.source_type != "faq":
            raise ValueError("FAQ loader requires source_type=faq.")
        content = source.content.decode("utf-8")
        return NormalizedDocument(
            source_type="faq",
            source_id=source.source_id,
            title=source.title,
            content=content,
            content_type=source.content_type,
            metadata=source.metadata,
        )


class FaqDocumentChunker:
    def split(
        self,
        document: NormalizedDocument,
        options: ChunkingOptions,
    ) -> tuple[ChunkDraft, ...]:
        return (
            ChunkDraft(
                content=document.content,
                embedding_text=document.content,
                chunk_type="faq",
                metadata=document.metadata,
            ),
        )


def build_faq_ingestion_pipeline() -> IngestionPipeline:
    return IngestionPipeline(
        FaqDocumentLoader(),
        FaqDocumentChunker(),
        OpenAIEmbedder(),
        LocalAssetRepository(),
        PgvectorDocumentRepository(),
    )
