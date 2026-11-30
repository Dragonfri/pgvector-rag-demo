from typing import Mapping, Protocol, Sequence

from rag_pipeline.core.models import (
    BinaryAsset,
    ChunkDraft,
    ChunkingOptions,
    EmbeddedChunk,
    IngestionRequest,
    NormalizedDocument,
    RetrievedImage,
    SourceDocument,
)


class DocumentLoader(Protocol):
    def load(
        self,
        source: SourceDocument,
        *,
        asset_url_prefix: str,
    ) -> NormalizedDocument: ...


class DocumentChunker(Protocol):
    def split(
        self,
        document: NormalizedDocument,
        options: ChunkingOptions,
    ) -> Sequence[ChunkDraft]: ...


class Embedder(Protocol):
    def embed(self, text: str) -> Sequence[float]: ...


class AssetRepository(Protocol):
    def save(
        self,
        document_id: str,
        assets: Sequence[BinaryAsset],
    ) -> None: ...

    def delete(self, document_id: str) -> None: ...


class DocumentRepository(Protocol):
    def insert(
        self,
        request: IngestionRequest,
        document: NormalizedDocument,
        chunks: Sequence[EmbeddedChunk],
    ) -> Mapping[str, object]: ...


class QueryEmbedder(Protocol):
    def embed(self, text: str) -> Sequence[float]: ...


class ChunkRetriever(Protocol):
    def retrieve(
        self,
        scope_id: str,
        query_embedding: Sequence[float],
        candidate_limit: int,
        *,
        query: str = "",
    ) -> Sequence[Mapping[str, object]]: ...


class ResultProcessor(Protocol):
    def process(
        self,
        candidates: Sequence[Mapping[str, object]],
        limit: int,
    ) -> Sequence[Mapping[str, object]]: ...


class RetrievedImageProvider(Protocol):
    def load(
        self,
        sources: Sequence[Mapping[str, object]],
        max_images: int,
        max_side: int,
    ) -> Sequence[RetrievedImage]: ...


class PromptBuilder(Protocol):
    def build(
        self,
        question: str,
        sources: Sequence[Mapping[str, object]],
        max_context_chars: int,
        images: Sequence[RetrievedImage],
    ) -> Sequence[Mapping[str, object]]: ...


class AnswerGenerator(Protocol):
    def generate(self, messages: Sequence[Mapping[str, object]]) -> str: ...
