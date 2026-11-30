import unittest

from rag_pipeline.adapters.existing import (
    ExistingDocumentChunker,
    build_existing_ingestion_pipeline,
)
from rag_pipeline.core.models import (
    BinaryAsset,
    ChunkingOptions,
    DocumentElement,
    NormalizedDocument,
)


class StubLoader:
    def load(self, source, *, asset_url_prefix):
        raise AssertionError("not used")


class KordocPipelineTest(unittest.TestCase):
    def test_pipeline_builder_accepts_injected_loader(self):
        loader = StubLoader()
        pipeline = build_existing_ingestion_pipeline(loader=loader)
        self.assertIs(pipeline._loader, loader)

    def test_kordoc_figure_becomes_chunk_with_asset_filename(self):
        document = NormalizedDocument(
            source_type="document",
            source_id="manual.docx",
            title="Manual",
            content="# Manual",
            elements=(
                DocumentElement(
                    "figure",
                    "architecture diagram",
                    {"page": 1, "image_index": 1, "asset_filename": "figure.png"},
                ),
            ),
            assets=(
                BinaryAsset(
                    "figure.png",
                    "image/png",
                    b"png",
                    {"page": 1, "image_index": 1},
                ),
            ),
        )

        drafts = ExistingDocumentChunker().split(document, ChunkingOptions(1000, 1))

        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].chunk_type, "figure")
        self.assertEqual(drafts[0].metadata["asset_filename"], "figure.png")


if __name__ == "__main__":
    unittest.main()
