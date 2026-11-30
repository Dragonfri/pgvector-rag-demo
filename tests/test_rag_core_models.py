import unittest

from rag_pipeline.core.models import (
    BinaryAsset,
    ChunkDraft,
    ChunkingOptions,
    DocumentElement,
    IngestionRequest,
    NormalizedDocument,
    ProcessingReport,
    SourceDocument,
    metadata_to_jsonable,
)


class RagCoreModelsTest(unittest.TestCase):
    def test_processing_report_returns_detached_api_payload(self):
        report = ProcessingReport(
            counts={"ocr_candidates": 2, "ocr_succeeded": 1},
            warnings=("2페이지 OCR 분석에 실패했습니다.",),
        )

        payload = report.to_dict()
        payload["warnings"].append("mutated")

        self.assertEqual(payload["warning_count"], 1)
        self.assertEqual(
            report.warnings,
            ("2페이지 OCR 분석에 실패했습니다.",),
        )

    def test_chunk_metadata_is_copied_from_mutable_input(self):
        metadata = {"page": 2, "asset_filename": "page-0002-image-001.png"}
        chunk = ChunkDraft("chart", "chart", "figure", metadata)

        metadata["page"] = 9

        self.assertEqual(chunk.metadata["page"], 2)

    def test_nested_metadata_is_frozen_and_converts_to_detached_json(self):
        metadata = {
            "row_number": 2,
            "fields": {"category": "배송", "active": True, "note": None},
            "tags": ["customer", "delivery"],
        }
        source = SourceDocument(
            "faq",
            "faq-1",
            "배송",
            "faq.csv",
            "text/csv",
            b"content",
            metadata,
        )

        metadata["fields"]["category"] = "changed"
        metadata["tags"].append("changed")
        payload = metadata_to_jsonable(source.metadata)
        payload["fields"]["category"] = "payload changed"
        payload["tags"].append("payload changed")

        self.assertEqual(source.metadata["fields"]["category"], "배송")
        self.assertEqual(source.metadata["tags"], ("customer", "delivery"))
        self.assertEqual(
            metadata_to_jsonable(source.metadata),
            {
                "row_number": 2,
                "fields": {"category": "배송", "active": True, "note": None},
                "tags": ["customer", "delivery"],
            },
        )

    def test_ingestion_request_rejects_empty_identity_fields(self):
        source = SourceDocument(
            source_type="pdf",
            source_id="paper.pdf",
            title="Paper",
            filename="paper.pdf",
            content_type="application/pdf",
            content=b"%PDF",
        )

        with self.assertRaisesRegex(ValueError, "scope_id"):
            IngestionRequest(
                document_id="12345678-1234-5678-1234-567812345678",
                scope_id=" ",
                source=source,
                chunking=ChunkingOptions(size=1000, sentence_overlap=1),
            )

    def test_normalized_document_keeps_elements_and_assets(self):
        document = NormalizedDocument(
            source_type="pdf",
            source_id="paper.pdf",
            title="Paper",
            content="# Paper",
            elements=(DocumentElement("text", "body", {"page": 1}),),
            assets=(
                BinaryAsset(
                    "page-0001-image-001.png",
                    "image/png",
                    b"png",
                    {"page": 1, "image_index": 1, "width": 32, "height": 24},
                ),
            ),
        )

        self.assertEqual(document.elements[0].metadata["page"], 1)
        self.assertEqual(document.assets[0].metadata["image_index"], 1)


if __name__ == "__main__":
    unittest.main()
