import hashlib
import unittest

from rag_pipeline.adapters.faq import (
    FaqColumnMapping,
    FaqConfigurationError,
    FaqCsvFormatError,
    FaqDocumentChunker,
    FaqDocumentLoader,
    build_faq_ingestion_pipeline,
    parse_faq_csv,
)
from rag_pipeline.adapters.existing import (
    LocalAssetRepository,
    OpenAIEmbedder,
    PgvectorDocumentRepository,
)
from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.models import ChunkDraft, ChunkingOptions, SourceDocument


class FaqColumnMappingTest(unittest.TestCase):
    def test_environment_defaults_to_question_and_answer_columns(self):
        mapping = FaqColumnMapping.from_environment({})

        self.assertEqual(mapping.question, "question")
        self.assertEqual(mapping.answer, "answer")
        self.assertIsNone(mapping.source_id)
        self.assertIsNone(mapping.title)

    def test_environment_trims_configured_column_names(self):
        mapping = FaqColumnMapping.from_environment(
            {
                "RAG_FAQ_ID_COLUMN": " faq_id ",
                "RAG_FAQ_QUESTION_COLUMN": " 질문 ",
                "RAG_FAQ_ANSWER_COLUMN": " 답변 ",
                "RAG_FAQ_TITLE_COLUMN": " 제목 ",
            }
        )

        self.assertEqual(
            mapping,
            FaqColumnMapping("질문", "답변", "faq_id", "제목"),
        )

    def test_environment_rejects_invalid_column_combinations(self):
        invalid_environments = (
            {"RAG_FAQ_QUESTION_COLUMN": " "},
            {"RAG_FAQ_ANSWER_COLUMN": " "},
            {
                "RAG_FAQ_QUESTION_COLUMN": "same",
                "RAG_FAQ_ANSWER_COLUMN": "same",
            },
            {"RAG_FAQ_ID_COLUMN": "question"},
            {"RAG_FAQ_TITLE_COLUMN": "answer"},
        )

        for environment in invalid_environments:
            with self.subTest(environment=environment):
                with self.assertRaises(FaqConfigurationError):
                    FaqColumnMapping.from_environment(environment)


class FaqCsvParserTest(unittest.TestCase):
    def test_parses_quoted_rows_and_records_row_failures(self):
        raw = (
            "\ufefffaq_id, question ,answer,category,active\r\n"
            'f-1,"배송, 언제 오나요?\n지역별로 다른가요?","내일 도착합니다.",배송,true\r\n'
            "f-2,,답변,기타,false\r\n"
            "f-3,정상 질문,정상 답변,일반,true,EXTRA\r\n"
            "f-4,마지막 질문,마지막 답변,일반,true\r\n"
        ).encode("utf-8")
        mapping = FaqColumnMapping("question", "answer", "faq_id")

        result = parse_faq_csv(raw, "faq.csv", "FAQ", mapping)

        self.assertEqual(result.total_rows, 4)
        self.assertEqual([row.row_number for row in result.rows], [2, 6])
        self.assertEqual([row.source_id for row in result.rows], ["f-1", "f-4"])
        self.assertEqual(
            result.rows[0].content,
            "Question: 배송, 언제 오나요?\n지역별로 다른가요?\n\n"
            "Answer: 내일 도착합니다.",
        )
        self.assertEqual(
            dict(result.rows[0].metadata["fields"]),
            {"category": "배송", "active": "true"},
        )
        self.assertEqual(
            [(failure.row_number, failure.reason) for failure in result.failures],
            [
                (4, "question is empty"),
                (5, "row has more values than headers"),
            ],
        )

    def test_rejects_file_level_format_errors(self):
        cases = (
            (b"\xff", FaqColumnMapping("question", "answer")),
            (b"", FaqColumnMapping("question", "answer")),
            (b"question,answer\r\n", FaqColumnMapping("question", "answer")),
            (b"question,,answer\r\nq,x,a\r\n", FaqColumnMapping("question", "answer")),
            (
                b"question, question ,answer\r\nq,q,a\r\n",
                FaqColumnMapping("question", "answer"),
            ),
            (b"question,other\r\nq,a\r\n", FaqColumnMapping("question", "answer")),
            (
                b"question,answer\r\nq,a\r\n",
                FaqColumnMapping("question", "answer", "faq_id"),
            ),
            (
                b"question,answer\r\nq,a\r\n",
                FaqColumnMapping("question", "answer", title="title"),
            ),
            (
                b'question,answer\r\n"unterminated,answer',
                FaqColumnMapping("question", "answer"),
            ),
        )

        for raw, mapping in cases:
            with self.subTest(raw=raw, mapping=mapping):
                with self.assertRaises(FaqCsvFormatError):
                    parse_faq_csv(raw, "faq.csv", "FAQ", mapping)

    def test_short_and_blank_rows_are_failures(self):
        raw = b"question,answer,category\r\nquestion only\r\n,,\r\n"

        result = parse_faq_csv(
            raw,
            "faq.csv",
            "FAQ",
            FaqColumnMapping("question", "answer"),
        )

        self.assertEqual(result.total_rows, 2)
        self.assertEqual(result.rows, ())
        self.assertEqual(
            [(failure.row_number, failure.reason) for failure in result.failures],
            [(2, "answer is empty"), (3, "row is empty")],
        )

    def test_hash_id_normalizes_question_and_answer_whitespace(self):
        raw = (
            "question,answer\r\n"
            '"배송   일정","내일\n도착"\r\n'
            '" 배송 일정 ","내일 도착"\r\n'
        ).encode("utf-8")

        result = parse_faq_csv(
            raw,
            "faq.csv",
            "FAQ",
            FaqColumnMapping("question", "answer"),
        )
        expected = hashlib.sha256("배송 일정\n내일 도착".encode("utf-8")).hexdigest()

        self.assertEqual(len(result.rows), 2)
        self.assertEqual(result.rows[0].source_id, f"faq:{expected}")
        self.assertEqual(result.rows[1].source_id, f"faq:{expected}")

    def test_title_fallback_and_unmapped_empty_fields_are_preserved(self):
        raw = (
            "faq_id,question,answer,title,category\r\n"
            "id-1,질문,답변,행 제목,\r\n"
            ",질문 2,답변 2,  ,general\r\n"
        ).encode("utf-8")
        mapping = FaqColumnMapping("question", "answer", "faq_id", "title")

        result = parse_faq_csv(raw, " faq.csv ", " 업로드 제목 ", mapping)

        self.assertEqual([row.title for row in result.rows], ["행 제목", "업로드 제목"])
        self.assertEqual(
            [dict(row.metadata["fields"]) for row in result.rows],
            [{"category": ""}, {"category": "general"}],
        )
        self.assertEqual(result.rows[0].metadata["filename"], " faq.csv ")


class FaqDocumentAdapterTest(unittest.TestCase):
    def test_loader_preserves_normalized_faq_content_and_metadata(self):
        source = SourceDocument(
            source_type="faq",
            source_id="faq-1",
            title="배송",
            filename="faq.csv",
            content_type="text/csv",
            content="Question: 배송?\n\nAnswer: 내일".encode("utf-8"),
            metadata={"row_number": 2, "fields": {"category": "배송"}},
        )

        document = FaqDocumentLoader().load(source, asset_url_prefix="/unused")

        self.assertEqual(document.source_type, "faq")
        self.assertEqual(document.source_id, "faq-1")
        self.assertEqual(document.title, "배송")
        self.assertEqual(document.content, "Question: 배송?\n\nAnswer: 내일")
        self.assertEqual(document.content_type, "text/csv")
        self.assertEqual(document.metadata, source.metadata)
        self.assertEqual(document.elements, ())
        self.assertEqual(document.assets, ())

    def test_loader_rejects_wrong_source_type_and_invalid_utf8(self):
        with self.assertRaisesRegex(ValueError, "source_type=faq"):
            FaqDocumentLoader().load(
                SourceDocument("text", "x", "x", "x.txt", "text/plain", b"x"),
                asset_url_prefix="/unused",
            )

        with self.assertRaises(UnicodeDecodeError):
            FaqDocumentLoader().load(
                SourceDocument("faq", "x", "x", "x.csv", "text/csv", b"\xff"),
                asset_url_prefix="/unused",
            )

    def test_chunker_returns_one_faq_chunk_with_document_metadata(self):
        source = SourceDocument(
            "faq",
            "faq-1",
            "배송",
            "faq.csv",
            "text/csv",
            "Question: 배송?\n\nAnswer: 내일".encode("utf-8"),
            {"row_number": 2, "fields": {"category": "배송"}},
        )
        document = FaqDocumentLoader().load(source, asset_url_prefix="/unused")

        chunks = FaqDocumentChunker().split(document, ChunkingOptions(1000, 1))

        self.assertEqual(
            chunks,
            (
                ChunkDraft(
                    content=document.content,
                    embedding_text=document.content,
                    chunk_type="faq",
                    metadata=document.metadata,
                ),
            ),
        )

    def test_pipeline_builder_composes_faq_with_shared_infrastructure(self):
        pipeline = build_faq_ingestion_pipeline()

        self.assertIsInstance(pipeline, IngestionPipeline)
        self.assertIsInstance(pipeline._loader, FaqDocumentLoader)
        self.assertIsInstance(pipeline._chunker, FaqDocumentChunker)
        self.assertIsInstance(pipeline._embedder, OpenAIEmbedder)
        self.assertIsInstance(pipeline._assets, LocalAssetRepository)
        self.assertIsInstance(pipeline._documents, PgvectorDocumentRepository)


if __name__ == "__main__":
    unittest.main()
