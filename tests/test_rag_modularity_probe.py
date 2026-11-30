import json
import unittest

from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.models import (
    ChunkDraft,
    ChunkingOptions,
    DocumentElement,
    IngestionRequest,
    NormalizedDocument,
    SourceDocument,
)


class JsonFaqFormatError(ValueError):
    pass


class JsonFaqLoader:
    def __init__(self, events):
        self._events = events

    def load(self, source, *, asset_url_prefix):
        self._events.append("load")
        records = json.loads(source.content.decode("utf-8"))
        if not isinstance(records, list):
            raise JsonFaqFormatError("JSON FAQ must be an array.")
        for record in records:
            if not isinstance(record, dict) or any(
                not isinstance(record.get(field), str)
                or not record[field].strip()
                for field in ("id", "question", "answer")
            ):
                raise JsonFaqFormatError(
                    "Each JSON FAQ item requires id, question, and answer."
                )
        elements = tuple(
            DocumentElement(
                "faq",
                f"Question: {record['question']}\n\nAnswer: {record['answer']}",
                {"source_id": record["id"]},
            )
            for record in records
        )
        return NormalizedDocument(
            source_type=source.source_type,
            source_id=source.source_id,
            title=source.title,
            content="\n\n".join(element.content for element in elements),
            content_type=source.content_type,
            elements=elements,
            metadata=source.metadata,
        )


class JsonFaqChunker:
    def __init__(self, events):
        self._events = events

    def split(self, document, options):
        self._events.append("split")
        return tuple(
            ChunkDraft(
                element.content,
                element.content,
                "faq",
                element.metadata,
            )
            for element in document.elements
        )


class DeterministicEmbedder:
    def __init__(self, events):
        self._events = events

    def embed(self, text):
        self._events.append("embed")
        return (0.1, 0.2, 0.3)


class MemoryAssetRepository:
    def __init__(self, events):
        self._events = events
        self.saved_assets = None

    def save(self, document_id, assets):
        self._events.append("assets.save")
        self.saved_assets = tuple(assets)

    def delete(self, document_id):
        self._events.append("assets.delete")


class MemoryDocumentRepository:
    def __init__(self, events):
        self._events = events
        self.saved_document = None
        self.saved_chunks = ()

    def insert(self, request, document, chunks):
        self._events.append("documents.insert")
        self.saved_document = document
        self.saved_chunks = tuple(chunks)
        return {
            "id": request.document_id,
            "chunk_count": len(self.saved_chunks),
        }


class RagModularityProbeTest(unittest.TestCase):
    def test_json_faq_adapters_run_through_unchanged_ingestion_pipeline(self):
        events = []
        assets = MemoryAssetRepository(events)
        documents = MemoryDocumentRepository(events)
        pipeline = IngestionPipeline(
            JsonFaqLoader(events),
            JsonFaqChunker(events),
            DeterministicEmbedder(events),
            assets,
            documents,
        )
        request = IngestionRequest(
            document_id="json-document-1",
            scope_id="scope-1",
            source=SourceDocument(
                source_type="json-faq",
                source_id="json-upload-1",
                title="배송 FAQ",
                filename="faq.json",
                content_type="application/json",
                content=(
                    b'[{"id":"faq-1","question":"delivery time?",'
                    b'"answer":"two or three days"},'
                    b'{"id":"faq-2","question":"refund method?",'
                    b'"answer":"contact support"}]'
                ),
                metadata={"filename": "faq.json"},
            ),
            chunking=ChunkingOptions(size=1000, sentence_overlap=1),
        )

        result = pipeline.ingest(request)

        self.assertEqual(result.document["chunk_count"], 2)
        self.assertEqual(len(documents.saved_chunks), 2)
        self.assertEqual(
            [chunk.draft.metadata["source_id"] for chunk in documents.saved_chunks],
            ["faq-1", "faq-2"],
        )
        self.assertEqual(
            [chunk.embedding for chunk in documents.saved_chunks],
            [(0.1, 0.2, 0.3), (0.1, 0.2, 0.3)],
        )
        self.assertEqual(assets.saved_assets, ())
        self.assertEqual(
            events,
            [
                "load",
                "split",
                "embed",
                "embed",
                "assets.save",
                "documents.insert",
            ],
        )

    def test_invalid_json_faq_stops_before_embedding_or_storage(self):
        events = []
        assets = MemoryAssetRepository(events)
        documents = MemoryDocumentRepository(events)
        pipeline = IngestionPipeline(
            JsonFaqLoader(events),
            JsonFaqChunker(events),
            DeterministicEmbedder(events),
            assets,
            documents,
        )
        request = IngestionRequest(
            document_id="json-document-invalid",
            scope_id="scope-1",
            source=SourceDocument(
                source_type="json-faq",
                source_id="json-upload-invalid",
                title="잘못된 FAQ",
                filename="invalid.json",
                content_type="application/json",
                content=b'[{"id":"faq-1","question":"delivery time?"}]',
            ),
            chunking=ChunkingOptions(size=1000, sentence_overlap=1),
        )

        try:
            pipeline.ingest(request)
        except Exception as exc:
            self.assertIsInstance(exc, JsonFaqFormatError)
        else:
            self.fail("invalid JSON FAQ must be rejected")

        self.assertEqual(events, ["load"])
        self.assertIsNone(assets.saved_assets)
        self.assertEqual(documents.saved_chunks, ())


if __name__ == "__main__":
    unittest.main()
