from rag_pipeline.core.models import EmbeddedChunk, IngestionRequest, IngestionResult
from rag_pipeline.core.ports import (
    AssetRepository,
    DocumentChunker,
    DocumentLoader,
    DocumentRepository,
    Embedder,
)


class IngestionPipeline:
    def __init__(
        self,
        loader: DocumentLoader,
        chunker: DocumentChunker,
        embedder: Embedder,
        assets: AssetRepository,
        documents: DocumentRepository,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._embedder = embedder
        self._assets = assets
        self._documents = documents

    def ingest(self, request: IngestionRequest) -> IngestionResult:
        document = self._loader.load(
            request.source,
            asset_url_prefix=f"/rags/documents/{request.document_id}/assets",
        )
        drafts = tuple(self._chunker.split(document, request.chunking))
        if not drafts:
            raise ValueError("저장할 청크가 없습니다.")

        chunks = tuple(
            EmbeddedChunk(
                draft,
                tuple(self._embedder.embed(draft.embedding_text)),
            )
            for draft in drafts
        )
        self._assets.save(request.document_id, document.assets)
        try:
            stored = self._documents.insert(request, document, chunks)
        except Exception:
            self._assets.delete(request.document_id)
            raise
        return IngestionResult(stored, document.processing)
