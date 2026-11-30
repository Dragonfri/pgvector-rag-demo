import unittest

from rag_pipeline.core import SearchRequest
from rag_pipeline.core.search import SearchPipeline, candidate_limit


class FakeEmbedder:
    def __init__(self, events, *, error=None):
        self.events = events
        self.error = error

    def embed(self, text):
        self.events.append(f"embed:{text}")
        if self.error is not None:
            raise self.error
        return [0.1, 0.2]


class FakeRetriever:
    def __init__(self, events, candidates):
        self.events = events
        self.candidates = candidates

    def retrieve(self, scope_id, query_embedding, candidate_limit, *, query=""):
        self.query = query
        self.events.append(f"retrieve:{scope_id}:{candidate_limit}")
        return self.candidates


class FakeProcessor:
    def __init__(self, events, sources):
        self.events = events
        self.sources = sources
        self.candidates = None

    def process(self, candidates, limit):
        self.events.append(f"process:{limit}")
        self.candidates = candidates
        return self.sources


class RagCoreSearchTest(unittest.TestCase):
    def test_search_runs_ports_in_order(self):
        events = []
        embedder = FakeEmbedder(events)
        retriever = FakeRetriever(events, ({"chunk_id": "raw"},))
        processor = FakeProcessor(
            events,
            ({"chunk_id": "c-1", "content": "answer"},),
        )

        result = SearchPipeline(embedder, retriever, processor).search(
            SearchRequest("user-1", "question", 2)
        )

        self.assertEqual(retriever.query, "question")
        self.assertEqual(
            events,
            ["embed:question", "retrieve:user-1:15", "process:2"],
        )
        self.assertEqual(
            result.to_list(),
            [{"chunk_id": "c-1", "content": "answer"}],
        )

    def test_candidate_limit_policy(self):
        for top_k, expected in ((1, 15), (5, 15), (20, 50), (100, 50)):
            with self.subTest(top_k=top_k):
                self.assertEqual(candidate_limit(top_k), expected)

    def test_empty_candidates_are_processed_and_return_empty_result(self):
        events = []
        processor = FakeProcessor(events, ())
        result = SearchPipeline(
            FakeEmbedder(events),
            FakeRetriever(events, ()),
            processor,
        ).search(SearchRequest("user-1", "question", 2))

        self.assertEqual(processor.candidates, ())
        self.assertEqual(result.sources, ())

    def test_embedding_failure_stops_remaining_ports(self):
        events = []
        pipeline = SearchPipeline(
            FakeEmbedder(events, error=RuntimeError("embedding failed")),
            FakeRetriever(events, ()),
            FakeProcessor(events, ()),
        )

        with self.assertRaisesRegex(RuntimeError, "embedding failed"):
            pipeline.search(SearchRequest("user-1", "question", 2))

        self.assertEqual(events, ["embed:question"])


if __name__ == "__main__":
    unittest.main()
