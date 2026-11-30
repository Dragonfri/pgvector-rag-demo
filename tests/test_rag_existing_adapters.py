import unittest
from unittest.mock import patch

from rag_pipeline.adapters.existing import (
    ExistingDocumentChunker,
    ExistingDocumentLoader,
    LocalAssetRepository,
    OpenAIEmbedder,
    PgvectorDocumentRepository,
)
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
)
from util.rag_chunks import RagChunkDraft
from util.rag_ingestion import EnrichedDocument, ProcessingSummary
from util.rag_pdf import PdfAsset, PdfElement


def _normalized_pdf_fixture() -> NormalizedDocument:
    return NormalizedDocument(
        source_type="pdf",
        source_id="paper.pdf",
        title="Paper",
        content="# Paper",
        content_type="application/pdf",
        elements=(
            DocumentElement(
                "figure",
                "chart",
                {
                    "page": 2,
                    "section": "results",
                    "caption": "Accuracy",
                    "image_index": 1,
                },
            ),
        ),
        assets=(
            BinaryAsset(
                "page-0002-image-001.png",
                "image/png",
                b"png",
                {
                    "page": 2,
                    "image_index": 1,
                    "width": 640,
                    "height": 480,
                },
            ),
        ),
        metadata={
            "category": "research",
            "fields": {"department": "AI"},
            "tags": ["paper", "benchmark"],
        },
    )


def _ingestion_request() -> IngestionRequest:
    return IngestionRequest(
        document_id="12345678-1234-5678-1234-567812345678",
        scope_id="user-1",
        source=SourceDocument(
            "pdf",
            "paper.pdf",
            "Paper",
            "paper.pdf",
            "application/pdf",
            b"%PDF",
        ),
        chunking=ChunkingOptions(1000, 1),
    )


class RagExistingAdaptersTest(unittest.TestCase):
    def test_loader_preserves_pdf_structure_and_processing(self):
        asset = PdfAsset(
            "page-0002-image-001.png",
            "image/png",
            b"png",
            2,
            1,
            640,
            480,
        )
        enriched = EnrichedDocument(
            "# Paper",
            (asset,),
            ProcessingSummary(ocr_candidates=1, ocr_succeeded=1),
            (PdfElement(2, "figure", "chart", "results", "Accuracy", 1),),
        )
        source = SourceDocument(
            "pdf",
            "paper.pdf",
            "Paper",
            "paper.pdf",
            "application/pdf",
            b"%PDF",
        )

        with patch(
            "rag_pipeline.adapters.existing.extract_and_enrich_document",
            return_value=enriched,
        ):
            document = ExistingDocumentLoader().load(
                source,
                asset_url_prefix="/rags/documents/doc-1/assets",
            )

        self.assertEqual(document.elements[0].kind, "figure")
        self.assertEqual(document.elements[0].metadata["page"], 2)
        self.assertEqual(document.elements[0].metadata["caption"], "Accuracy")
        self.assertEqual(document.assets[0].metadata["width"], 640)
        processing = document.processing.to_dict()
        self.assertEqual(processing["ocr_succeeded"], 1)
        self.assertEqual(processing["vision_candidates"], 0)
        self.assertEqual(processing["warning_count"], 0)

    def test_chunker_translates_structured_metadata_both_directions(self):
        document = _normalized_pdf_fixture()
        legacy_draft = RagChunkDraft(
            "chart",
            "chart accuracy",
            "figure",
            page=2,
            image_index=1,
            asset_filename="page-0002-image-001.png",
        )

        with patch(
            "rag_pipeline.adapters.existing.build_chunk_drafts",
            return_value=(legacy_draft,),
        ) as build:
            drafts = ExistingDocumentChunker().split(
                document,
                ChunkingOptions(1000, 1),
            )

        legacy_document = build.call_args.args[0]
        self.assertEqual(legacy_document.elements[0].page, 2)
        self.assertEqual(legacy_document.elements[0].caption, "Accuracy")
        self.assertEqual(legacy_document.assets[0].image_index, 1)
        self.assertEqual(drafts[0].metadata["page"], 2)
        self.assertEqual(
            drafts[0].metadata["asset_filename"],
            "page-0002-image-001.png",
        )

    def test_openai_embedder_forwards_embedding_text(self):
        with patch(
            "rag_pipeline.adapters.existing.create_embedding",
            return_value=[0.25, 0.75],
        ) as create:
            result = OpenAIEmbedder().embed("chart accuracy")

        create.assert_called_once_with("chart accuracy")
        self.assertEqual(result, (0.25, 0.75))

    def test_local_asset_repository_preserves_binary_asset(self):
        document = _normalized_pdf_fixture()

        with patch("rag_pipeline.adapters.existing.save_document_assets") as save:
            LocalAssetRepository().save("doc-1", document.assets)

        document_id, assets = save.call_args.args
        self.assertEqual(document_id, "doc-1")
        self.assertIs(assets[0], document.assets[0])

    def test_local_asset_repository_deletes_only_requested_document(self):
        with patch("rag_pipeline.adapters.existing.delete_document_assets") as delete:
            LocalAssetRepository().delete("doc-1")

        delete.assert_called_once_with("doc-1")

    def test_pgvector_repository_maps_core_values_to_current_schema(self):
        request = _ingestion_request()
        document = _normalized_pdf_fixture()
        chunks = (
            EmbeddedChunk(
                ChunkDraft(
                    "chart",
                    "chart accuracy",
                    "figure",
                    {
                        "page": 2,
                        "image_index": 1,
                        "asset_filename": "page-0002-image-001.png",
                        "fields": {"category": "chart"},
                        "tags": ["accuracy", "result"],
                    },
                ),
                (0.25, 0.75),
            ),
        )

        with patch(
            "rag_pipeline.adapters.existing.rag_db.insert_document",
            return_value={"document_id": request.document_id},
        ) as insert:
            result = PgvectorDocumentRepository().insert(request, document, chunks)

        self.assertEqual(result["document_id"], request.document_id)
        self.assertEqual(insert.call_args.kwargs["user_uuid"], "user-1")
        self.assertEqual(insert.call_args.kwargs["converted_markdown"], "# Paper")
        self.assertEqual(insert.call_args.kwargs["chunks"][0]["page"], 2)
        self.assertEqual(
            insert.call_args.kwargs["chunks"][0]["asset_filename"],
            "page-0002-image-001.png",
        )
        self.assertEqual(
            insert.call_args.kwargs["chunks"][0]["embedding"],
            [0.25, 0.75],
        )
        self.assertEqual(
            insert.call_args.kwargs["chunks"][0]["metadata"],
            {
                "page": 2,
                "image_index": 1,
                "asset_filename": "page-0002-image-001.png",
                "fields": {"category": "chart"},
                "tags": ["accuracy", "result"],
            },
        )
        self.assertEqual(insert.call_args.kwargs["source_type"], "pdf")
        self.assertEqual(insert.call_args.kwargs["source_id"], "paper.pdf")
        self.assertEqual(
            insert.call_args.kwargs["metadata"],
            {
                "category": "research",
                "fields": {"department": "AI"},
                "tags": ["paper", "benchmark"],
            },
        )
        self.assertEqual(insert.call_args.kwargs["version"], 1)
        self.assertEqual(insert.call_args.kwargs["status"], "completed")

    def test_asset_repository_accepts_format_neutral_asset_metadata(self):
        asset = BinaryAsset(
            "figure.png",
            "image/png",
            b"png",
        )

        with patch("rag_pipeline.adapters.existing.save_document_assets") as save:
            LocalAssetRepository().save("doc-1", (asset,))

        save.assert_called_once_with("doc-1", (asset,))

    def test_asset_repository_does_not_interpret_format_specific_metadata(self):
        asset = BinaryAsset(
            "figure.png",
            "image/png",
            b"png",
            {"page": True, "image_index": 1, "width": 20, "height": 20},
        )

        with patch("rag_pipeline.adapters.existing.save_document_assets") as save:
            LocalAssetRepository().save("doc-1", (asset,))

        save.assert_called_once_with("doc-1", (asset,))


if __name__ == "__main__":
    unittest.main()
