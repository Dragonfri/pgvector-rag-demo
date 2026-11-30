import unittest
from unittest.mock import patch

from rag_pipeline.adapters.existing import OpenAIEmbedder
from rag_pipeline.adapters.retrieval import (
    ExistingPromptBuilder,
    ExistingResultProcessor,
    LocalRetrievedImageProvider,
    OpenAIAnswerGenerator,
    PgvectorChunkRetriever,
    build_existing_answer_pipeline,
    build_existing_search_pipeline,
)
from rag_pipeline.core import RetrievedImage, SearchPipeline
from util.rag_retrieval import RagImageInput


class RagRetrievalAdaptersTest(unittest.TestCase):
    def test_pgvector_retriever_translates_arguments_and_result(self):
        with patch(
            "rag_pipeline.adapters.retrieval.rag_db.search_chunks",
            return_value=[{"chunk_id": "c-1"}],
        ) as search:
            result = PgvectorChunkRetriever().retrieve(
                "user-1",
                (0.25, 0.75),
                15,
            )

        self.assertEqual(result, ({"chunk_id": "c-1"},))
        search.assert_called_once_with("user-1", [0.25, 0.75], 15)

    def test_result_processor_sanitizes_deduplicates_and_does_not_mutate_input(self):
        secret_content = (
            "![Latency](https://assets.example/chart.png?token=SECRET_TOKEN)\n"
            "Caption: measured latency."
        )
        candidates = [
            {
                "document_id": "doc-1",
                "page": 4,
                "image_index": 2,
                "content": secret_content,
                "embedding_text": secret_content,
            },
            {
                "document_id": "doc-1",
                "page": 4,
                "image_index": 2,
                "content": "duplicate figure",
            },
        ]

        result = ExistingResultProcessor().process(candidates, 2)

        self.assertEqual(len(result), 1)
        self.assertIn("Latency", result[0]["content"])
        self.assertNotIn("assets.example", result[0]["content"])
        self.assertNotIn("SECRET_TOKEN", result[0]["embedding_text"])
        self.assertEqual(candidates[0]["content"], secret_content)
        self.assertEqual(candidates[1]["content"], "duplicate figure")

    def test_image_provider_translates_legacy_image(self):
        legacy = RagImageInput("IMG1", 2, b"private", "image/jpeg")
        with patch(
            "rag_pipeline.adapters.retrieval.load_retrieved_images",
            return_value=(legacy,),
        ) as load:
            result = LocalRetrievedImageProvider().load(
                ({"chunk_id": "c-1"},),
                3,
                2048,
            )

        self.assertEqual(
            result,
            (RetrievedImage("IMG1", 2, b"private", "image/jpeg"),),
        )
        load.assert_called_once_with(
            [{"chunk_id": "c-1"}],
            max_images=3,
            max_side=2048,
        )

    def test_prompt_builder_translates_images_and_preserves_nested_message(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "context"},
                    {"type": "image_url", "image_url": {"url": "data:image/png"}},
                ],
            }
        ]
        with patch(
            "rag_pipeline.adapters.retrieval.build_rag_messages",
            return_value=messages,
        ) as build:
            result = ExistingPromptBuilder().build(
                "question",
                ({"chunk_id": "c-1"},),
                3000,
                (RetrievedImage("IMG1", 1, b"png", "image/png"),),
            )

        self.assertEqual(result, tuple(messages))
        args, kwargs = build.call_args
        self.assertEqual(args[:2], ("question", [{"chunk_id": "c-1"}]))
        self.assertEqual(kwargs["max_context_chars"], 3000)
        self.assertEqual(
            kwargs["images"],
            (RagImageInput("IMG1", 1, b"png", "image/png"),),
        )

    def test_answer_generator_translates_messages_and_returns_answer(self):
        messages = (
            {
                "role": "user",
                "content": [{"type": "text", "text": "question"}],
            },
        )
        with patch(
            "rag_pipeline.adapters.retrieval.create_chat_completion",
            return_value="answer",
        ) as complete:
            result = OpenAIAnswerGenerator().generate(messages)

        self.assertEqual(result, "answer")
        complete.assert_called_once_with(
            [{"role": "user", "content": [{"type": "text", "text": "question"}]}]
        )

    def test_composition_builders_wire_concrete_adapters(self):
        search = build_existing_search_pipeline()
        answer = build_existing_answer_pipeline()

        self.assertIsInstance(search, SearchPipeline)
        self.assertIsInstance(search._embedder, OpenAIEmbedder)
        from rag_pipeline.adapters.opensearch import OpenSearchIndex
        self.assertIsInstance(search._retriever, OpenSearchIndex)
        self.assertIsInstance(search._processor, ExistingResultProcessor)
        self.assertIsInstance(answer._search, SearchPipeline)
        self.assertIsInstance(answer._images, LocalRetrievedImageProvider)
        self.assertIsInstance(answer._prompts, ExistingPromptBuilder)
        self.assertIsInstance(answer._generator, OpenAIAnswerGenerator)


if __name__ == "__main__":
    unittest.main()
