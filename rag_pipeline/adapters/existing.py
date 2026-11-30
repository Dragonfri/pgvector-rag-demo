from collections.abc import Mapping, Sequence

import db.rag as rag_db
from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.ports import DocumentLoader
from rag_pipeline.core.models import (
    BinaryAsset,
    ChunkDraft,
    ChunkingOptions,
    DocumentElement,
    EmbeddedChunk,
    IngestionRequest,
    NormalizedDocument,
    ProcessingReport,
    SourceDocument,
    metadata_to_jsonable,
)
from util.rag_assets import delete_document_assets, save_document_assets
from util.rag_chunks import RagChunkDraft, build_chunk_drafts
from util.rag_embeddings import create_embedding, create_embeddings
from util.rag_ingestion import (
    EnrichedDocument,
    ProcessingSummary,
    extract_and_enrich_document,
)
from util.rag_pdf import PdfAsset, PdfElement


_PROCESSING_FIELDS = (
    "ocr_candidates",
    "ocr_succeeded",
    "vision_candidates",
    "vision_succeeded",
    "skipped_small_images",
    "skipped_duplicate_images",
    "skipped_by_limit",
)


def _without_none(**values):
    return {name: value for name, value in values.items() if value is not None}


def _integer_metadata(metadata, name: str, *, default: int | None = None) -> int:
    value = metadata.get(name)
    if value is None and default is not None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} metadata must be an integer.")
    return value


def _optional_integer_metadata(metadata, name: str) -> int | None:
    value = metadata.get(name)
    if value is None:
        return None
    return _integer_metadata(metadata, name)


def _optional_string_metadata(metadata, name: str) -> str | None:
    value = metadata.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} metadata must be a string.")
    return value


def _asset_from_legacy(asset: PdfAsset) -> BinaryAsset:
    return BinaryAsset(
        asset.filename,
        asset.content_type,
        asset.content,
        {
            "page": asset.page,
            "image_index": asset.image_index,
            "width": asset.width,
            "height": asset.height,
        },
    )


def _asset_to_legacy(asset: BinaryAsset, fallback_image_index: int = 1) -> PdfAsset:
    return PdfAsset(
        filename=asset.filename,
        content_type=asset.content_type,
        content=asset.content,
        page=_integer_metadata(asset.metadata, "page", default=1),
        image_index=_integer_metadata(
            asset.metadata,
            "image_index",
            default=fallback_image_index,
        ),
        width=_integer_metadata(asset.metadata, "width", default=1),
        height=_integer_metadata(asset.metadata, "height", default=1),
    )


def _element_from_legacy(element: PdfElement) -> DocumentElement:
    return DocumentElement(
        element.source_type,
        element.content,
        _without_none(
            page=element.page,
            section=element.section,
            caption=element.caption,
            image_index=element.image_index,
        ),
    )


def _element_to_legacy(element: DocumentElement) -> PdfElement:
    return PdfElement(
        page=_integer_metadata(element.metadata, "page"),
        source_type=element.kind,
        content=element.content,
        section=_optional_string_metadata(element.metadata, "section"),
        caption=_optional_string_metadata(element.metadata, "caption"),
        image_index=_optional_integer_metadata(element.metadata, "image_index"),
    )


def _chunk_from_legacy(chunk: RagChunkDraft) -> ChunkDraft:
    return ChunkDraft(
        chunk.content,
        chunk.embedding_text,
        chunk.chunk_type,
        _without_none(
            page=chunk.page,
            image_index=chunk.image_index,
            asset_filename=chunk.asset_filename,
        ),
    )


def _processing_from_legacy(summary: ProcessingSummary) -> ProcessingReport:
    return ProcessingReport(
        {name: getattr(summary, name) for name in _PROCESSING_FIELDS},
        tuple(summary.warnings),
    )


def _processing_to_legacy(report: ProcessingReport) -> ProcessingSummary:
    return ProcessingSummary(
        ocr_candidates=report.counts.get("ocr_candidates", 0),
        ocr_succeeded=report.counts.get("ocr_succeeded", 0),
        vision_candidates=report.counts.get("vision_candidates", 0),
        vision_succeeded=report.counts.get("vision_succeeded", 0),
        skipped_small_images=report.counts.get("skipped_small_images", 0),
        skipped_duplicate_images=report.counts.get("skipped_duplicate_images", 0),
        skipped_by_limit=report.counts.get("skipped_by_limit", 0),
        warnings=list(report.warnings),
    )


class ExistingDocumentLoader:
    def load(
        self,
        source: SourceDocument,
        *,
        asset_url_prefix: str,
    ) -> NormalizedDocument:
        enriched = extract_and_enrich_document(
            source.filename or "",
            source.content_type,
            source.content,
            asset_url_prefix=asset_url_prefix,
        )
        return NormalizedDocument(
            source_type=source.source_type,
            source_id=source.source_id,
            title=source.title,
            content=enriched.text,
            content_type=source.content_type,
            elements=tuple(
                _element_from_legacy(value) for value in enriched.elements
            ),
            assets=tuple(_asset_from_legacy(value) for value in enriched.assets),
            metadata=source.metadata,
            processing=_processing_from_legacy(enriched.processing),
        )


class ExistingDocumentChunker:
    def split(
        self,
        document: NormalizedDocument,
        options: ChunkingOptions,
    ) -> tuple[ChunkDraft, ...]:
        legacy = EnrichedDocument(
            text=document.content,
            assets=tuple(
                _asset_to_legacy(value, index)
                for index, value in enumerate(document.assets, start=1)
            ),
            processing=_processing_to_legacy(document.processing),
            elements=tuple(
                _element_to_legacy(value) for value in document.elements
            ),
        )
        drafts = build_chunk_drafts(
            legacy,
            chunk_size=options.size,
            sentence_overlap=options.sentence_overlap,
        )
        return tuple(_chunk_from_legacy(value) for value in drafts)


class OpenAIEmbedder:
    def embed(self, text: str) -> tuple[float, ...]:
        return tuple(create_embedding(text))

    def embed_many(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(embedding) for embedding in create_embeddings(texts))


class LocalAssetRepository:
    def save(
        self,
        document_id: str,
        assets: Sequence[BinaryAsset],
    ) -> None:
        save_document_assets(
            document_id,
            tuple(assets),
        )

    def delete(self, document_id: str) -> None:
        delete_document_assets(document_id)


class PgvectorDocumentRepository:
    def __init__(self, write_guard=None):
        self.write_guard = write_guard

    def insert(
        self,
        request: IngestionRequest,
        document: NormalizedDocument,
        chunks: Sequence[EmbeddedChunk],
    ) -> Mapping[str, object]:
        rows = [
            {
                "content": chunk.draft.content,
                "embedding_text": chunk.draft.embedding_text,
                "chunk_type": chunk.draft.chunk_type,
                "page": chunk.draft.metadata.get("page"),
                "image_index": chunk.draft.metadata.get("image_index"),
                "asset_filename": chunk.draft.metadata.get("asset_filename"),
                "metadata": metadata_to_jsonable(chunk.draft.metadata),
                "embedding": list(chunk.embedding),
            }
            for chunk in chunks
        ]
        return rag_db.insert_document(
            user_uuid=request.scope_id,
            title=document.title,
            filename=request.source.filename,
            content_type=document.content_type,
            converted_markdown=document.content,
            chunks=rows,
            document_id=request.document_id,
            source_type=document.source_type,
            source_id=document.source_id,
            metadata=metadata_to_jsonable(document.metadata),
            version=1,
            status="completed",
            **({"write_guard": self.write_guard} if self.write_guard else {}),
        )


def build_existing_ingestion_pipeline(
    loader: DocumentLoader | None = None,
) -> IngestionPipeline:
    return IngestionPipeline(
        loader or ExistingDocumentLoader(),
        ExistingDocumentChunker(),
        OpenAIEmbedder(),
        LocalAssetRepository(),
        PgvectorDocumentRepository(),
    )
