import unittest

from rag_pipeline.adapters.faq import FaqColumnMapping, FaqCsvFormatError
from rag_pipeline.core.models import ChunkingOptions, IngestionResult, ProcessingReport
from rag_pipeline.importers.faq_csv import (
    FaqCsvImporter,
    FaqCsvNoSuccessfulRowsError,
)


class RecordingPipeline:
    def __init__(self, failing_source_ids=()):
        self.requests = []
        self.failing_source_ids = set(failing_source_ids)

    def ingest(self, request):
        self.requests.append(request)
        if request.source.source_id in self.failing_source_ids:
            raise RuntimeError("secret API key payload")
        return IngestionResult(
            {"document_id": request.document_id},
            ProcessingReport(),
        )


def _import(importer, raw):
    return importer.import_csv(
        scope_id="user-1",
        upload_title="FAQ",
        filename="faq.csv",
        content_type="text/csv",
        raw_bytes=raw,
        mapping=FaqColumnMapping("question", "answer", "faq_id"),
        chunking=ChunkingOptions(1000, 1),
    )


class FaqCsvImporterTest(unittest.TestCase):
    def test_imports_valid_rows_in_order_and_returns_minimal_summaries(self):
        pipeline = RecordingPipeline()
        importer = FaqCsvImporter(
            pipeline=pipeline,
            document_id_factory=iter(("doc-1", "doc-2")).__next__,
        )
        raw = (
            "faq_id,question,answer,category\r\n"
            "f-1,배송?,내일,delivery\r\n"
            "f-bad,,답변,invalid\r\n"
            "f-2,환불?,가능,refund\r\n"
        ).encode("utf-8")

        result = _import(importer, raw)

        self.assertEqual(
            [request.document_id for request in pipeline.requests],
            ["doc-1", "doc-2"],
        )
        first = pipeline.requests[0]
        self.assertEqual(first.scope_id, "user-1")
        self.assertEqual(first.source.source_type, "faq")
        self.assertEqual(first.source.source_id, "f-1")
        self.assertEqual(first.source.content.decode("utf-8"), "Question: 배송?\n\nAnswer: 내일")
        self.assertEqual(first.source.metadata["row_number"], 2)
        self.assertEqual(first.source.metadata["filename"], "faq.csv")
        self.assertEqual(dict(first.source.metadata["fields"]), {"category": "delivery"})
        self.assertEqual(
            result.to_dict(),
            {
                "filename": "faq.csv",
                "total_rows": 3,
                "succeeded": 2,
                "failed": 1,
                "documents": [
                    {"document_id": "doc-1", "source_id": "f-1", "row_number": 2},
                    {"document_id": "doc-2", "source_id": "f-2", "row_number": 4},
                ],
                "failures": [{"row_number": 3, "reason": "question is empty"}],
            },
        )

    def test_ingestion_failure_is_generic_and_later_rows_continue(self):
        pipeline = RecordingPipeline({"f-1"})
        importer = FaqCsvImporter(
            pipeline=pipeline,
            document_id_factory=iter(("doc-1", "doc-2")).__next__,
        )
        raw = (
            "faq_id,question,answer\r\n"
            "f-1,첫 질문,첫 답변\r\n"
            "f-2,둘째 질문,둘째 답변\r\n"
        ).encode("utf-8")

        payload = _import(importer, raw).to_dict()

        self.assertEqual(
            [request.source.source_id for request in pipeline.requests],
            ["f-1", "f-2"],
        )
        self.assertEqual(payload["succeeded"], 1)
        self.assertEqual(
            payload["failures"],
            [{"row_number": 2, "reason": "행 저장에 실패했습니다."}],
        )
        self.assertNotIn("secret", repr(payload))

    def test_middle_storage_failure_does_not_prevent_last_row(self):
        pipeline = RecordingPipeline({"f-2"})
        importer = FaqCsvImporter(
            pipeline=pipeline,
            document_id_factory=iter(("doc-1", "doc-2", "doc-3")).__next__,
        )
        raw = (
            "faq_id,question,answer\r\n"
            "f-1,첫 질문,첫 답변\r\n"
            "f-2,둘째 질문,둘째 답변\r\n"
            "f-3,셋째 질문,셋째 답변\r\n"
        ).encode("utf-8")

        result = _import(importer, raw)

        self.assertEqual(
            [request.source.source_id for request in pipeline.requests],
            ["f-1", "f-2", "f-3"],
        )
        self.assertEqual(
            [document.source_id for document in result.documents],
            ["f-1", "f-3"],
        )

    def test_file_error_and_parse_only_failures_do_not_construct_pipeline(self):
        factory_calls = []

        def pipeline_factory():
            factory_calls.append(True)
            return RecordingPipeline()

        importer = FaqCsvImporter(pipeline_factory=pipeline_factory)
        with self.assertRaises(FaqCsvFormatError):
            _import(importer, b"wrong,headers\r\nvalue,value\r\n")
        with self.assertRaisesRegex(
            FaqCsvNoSuccessfulRowsError,
            "실패 1건, 첫 실패: 2행 question is empty",
        ):
            _import(
                importer,
                "faq_id,question,answer\r\nf-1,,답변\r\n".encode("utf-8"),
            )

        self.assertEqual(factory_calls, [])

    def test_all_ingestion_failures_hide_internal_exception(self):
        pipeline = RecordingPipeline({"f-1", "f-2"})
        importer = FaqCsvImporter(
            pipeline=pipeline,
            document_id_factory=iter(("doc-1", "doc-2")).__next__,
        )
        raw = (
            "faq_id,question,answer\r\n"
            "f-1,첫 질문,첫 답변\r\n"
            "f-2,둘째 질문,둘째 답변\r\n"
        ).encode("utf-8")

        with self.assertRaises(FaqCsvNoSuccessfulRowsError) as raised:
            _import(importer, raw)

        self.assertIn("실패 2건", str(raised.exception))
        self.assertIn("2행 행 저장에 실패했습니다.", str(raised.exception))
        self.assertNotIn("secret", str(raised.exception))

    def test_result_payload_is_detached_from_immutable_result(self):
        importer = FaqCsvImporter(
            pipeline=RecordingPipeline(),
            document_id_factory=lambda: "doc-1",
        )
        result = _import(
            importer,
            "faq_id,question,answer\r\nf-1,질문,답변\r\n".encode("utf-8"),
        )

        payload = result.to_dict()
        payload["documents"][0]["document_id"] = "changed"
        payload["documents"].append({"document_id": "new"})

        self.assertEqual(result.documents[0].document_id, "doc-1")
        self.assertEqual(len(result.documents), 1)


if __name__ == "__main__":
    unittest.main()
