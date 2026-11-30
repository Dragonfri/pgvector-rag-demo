from rag_pipeline.core.models import SearchRequest, SearchResult
from rag_pipeline.core.ports import ChunkRetriever, QueryEmbedder, ResultProcessor


def candidate_limit(top_k: int) -> int:
    return max(15, min(50, top_k * 3))


class SearchPipeline:
    def __init__(
        self,
        embedder: QueryEmbedder,
        retriever: ChunkRetriever,
        processor: ResultProcessor,
    ) -> None:
        self._embedder = embedder
        self._retriever = retriever
        self._processor = processor

    def search(self, request: SearchRequest) -> SearchResult:
        embedding = tuple(self._embedder.embed(request.query))
        candidates = tuple(
            self._retriever.retrieve(
                request.scope_id,
                embedding,
                candidate_limit(request.top_k),
                query=request.query,
            )
        )
        sources = tuple(self._processor.process(candidates, request.top_k))
        return SearchResult(sources)
