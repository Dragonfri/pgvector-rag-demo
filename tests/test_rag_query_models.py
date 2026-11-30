import unittest

from rag_pipeline.core import (
    AnswerOptions,
    AnswerRequest,
    AnswerResult,
    RetrievedImage,
    SearchRequest,
    SearchResult,
)


class RagQueryModelsTest(unittest.TestCase):
    def test_search_request_rejects_invalid_identity_query_and_limit(self):
        invalid = (
            {"scope_id": " ", "query": "question", "top_k": 1},
            {"scope_id": "user-1", "query": " ", "top_k": 1},
            {"scope_id": "user-1", "query": "question", "top_k": 0},
            {"scope_id": "user-1", "query": "question", "top_k": True},
        )
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                SearchRequest(**values)

    def test_search_result_copies_top_level_sources_and_api_payload(self):
        source = {"chunk_id": "c-1", "content": "original", "metadata": {"kind": "faq"}}
        result = SearchResult((source,))
        source["content"] = "input changed"
        payload = result.to_list()
        payload[0]["content"] = "payload changed"
        payload.append({"chunk_id": "c-2"})

        self.assertEqual(result.sources[0]["content"], "original")
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0]["metadata"], {"kind": "faq"})

    def test_answer_options_preserve_nonpositive_context_behavior(self):
        self.assertEqual(AnswerOptions(0, False, 3, 2048).max_context_chars, 0)
        self.assertEqual(AnswerOptions(-1, False, 3, 2048).max_context_chars, -1)
        for values in ((3000, False, 0, 2048), (3000, False, 3, 0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                AnswerOptions(*values)

    def test_answer_result_and_image_hide_mutable_or_sensitive_values(self):
        image = RetrievedImage("IMG1", 1, b"private", "image/png")
        answer = AnswerResult("answer", ({"chunk_id": "c-1", "content": "source"},))
        payload = answer.to_sources()
        payload[0]["content"] = "changed"

        self.assertNotIn("private", repr(image))
        self.assertEqual(answer.sources[0]["content"], "source")
        self.assertEqual(
            AnswerRequest(
                SearchRequest("user-1", "question", 2),
                AnswerOptions(3000, True, 3, 2048),
            ).search.query,
            "question",
        )


if __name__ == "__main__":
    unittest.main()
