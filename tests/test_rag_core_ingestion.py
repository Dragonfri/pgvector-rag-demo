import unittest

from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.models import (
    BinaryAsset,
    ChunkDraft,
    ChunkingOptions,
    IngestionRequest,
    NormalizedDocument,
    ProcessingReport,
    SourceDocument,
)


def _request() -> IngestionRequest:
    return IngestionRequest(
        document_id="12345678-1234-5678-1234-567812345678",
        scope_id="user-1",
        source=SourceDocument(
            source_type="pdf",
            source_id="paper.pdf",
            title="Paper",
            filename="paper.pdf",
            content_type="application/pdf",
            content=b"%PDF",
        ),
        chunking=ChunkingOptions(1000, 1),
    )


class _Loader:
    def __init__(self, events, document):
        self.events = events
        self.document = document

    def load(self, source, *, asset_url_prefix):
        self.events.append("load")
        return self.document


class _Chunker:
    def __init__(self, events, chunks):
        self.events = events
        self.chunks = chunks

    def split(self, document, options):
        self.events.append("split")
        return self.chunks


class _Embedder:
    def __init__(self, events, embedding):
        self.events = events
        self.embedding = embedding

    def embed(self, text):
        self.events.append(f"embed:{text}")
        return self.embedding


class _FailingEmbedder:
    def __init__(self, events):
        self.events = events

    def embed(self, text):
        self.events.append(f"embed:{text}")
        raise RuntimeError("embedding failed")


class _Assets:
    def __init__(self, events):
        self.events = events

    def save(self, document_id, assets):
        self.events.append("assets:save")

    def delete(self, document_id):
        self.events.append("assets:delete")


class _Documents:
    def __init__(self, events, result):
        self.events = events
        self.result = result

    def insert(self, request, document, chunks):
        self.events.append("documents:insert")
        return self.result


class _FailingDocuments:
    def __init__(self, events):
        self.events = events

    def insert(self, request, document, chunks):
        self.events.append("documents:insert")
        raise RuntimeError("db failed")


class RagCoreIngestionTest(unittest.TestCase):
    def test_ingest_runs_ports_in_order_and_returns_document_and_processing(self):
        events = []
        normalized = NormalizedDocument(
            "pdf",
            "paper.pdf",
            "Paper",
            "# Paper",
            assets=(BinaryAsset("figure.png", "image/png", b"png"),),
            processing=ProcessingReport({"ocr_candidates": 1}),
        )
        loader = _Loader(events, normalized)
        chunker = _Chunker(events, (ChunkDraft("body", "body"),))
        embedder = _Embedder(events, (0.0, 1.0))
        assets = _Assets(events)
        documents = _Documents(events, {"document_id": _request().document_id})

        result = IngestionPipeline(loader, chunker, embedder, assets, documents).ingest(
            _request()
        )

        self.assertEqual(
            events,
            ["load", "split", "embed:body", "assets:save", "documents:insert"],
        )
        self.assertEqual(result.document["document_id"], _request().document_id)
        self.assertEqual(result.processing.to_dict()["ocr_candidates"], 1)

    def test_ingest_rejects_zero_chunks_before_embedding_or_writes(self):
        events = []
        pipeline = IngestionPipeline(
            _Loader(events, NormalizedDocument("pdf", "paper.pdf", "Paper", "body")),
            _Chunker(events, ()),
            _Embedder(events, (0.0,)),
            _Assets(events),
            _Documents(events, {}),
        )

        with self.assertRaisesRegex(ValueError, "저장할 청크"):
            pipeline.ingest(_request())

        self.assertEqual(events, ["load", "split"])

    def test_embedding_failure_does_not_write_assets_or_document(self):
        events = []
        pipeline = IngestionPipeline(
            _Loader(events, NormalizedDocument("pdf", "paper.pdf", "Paper", "body")),
            _Chunker(events, (ChunkDraft("body", "body"),)),
            _FailingEmbedder(events),
            _Assets(events),
            _Documents(events, {}),
        )

        with self.assertRaisesRegex(RuntimeError, "embedding failed"):
            pipeline.ingest(_request())

        self.assertEqual(events, ["load", "split", "embed:body"])

    def test_document_failure_removes_saved_assets(self):
        events = []
        pipeline = IngestionPipeline(
            _Loader(events, NormalizedDocument("pdf", "paper.pdf", "Paper", "body")),
            _Chunker(events, (ChunkDraft("body", "body"),)),
            _Embedder(events, (0.0,)),
            _Assets(events),
            _FailingDocuments(events),
        )

        with self.assertRaisesRegex(RuntimeError, "db failed"):
            pipeline.ingest(_request())

        self.assertEqual(
            events,
            [
                "load",
                "split",
                "embed:body",
                "assets:save",
                "documents:insert",
                "assets:delete",
            ],
        )


if __name__ == "__main__":
    unittest.main()
