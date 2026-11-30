import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from util.rag_embeddings import create_embedding, create_embeddings, validate_embedding_dimensions


class FakeEmbeddings:
    def create(self, model, input):
        self.model = model
        self.input = input
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


class FakeBatchEmbeddings:
    def create(self, model, input):
        self.model = model
        self.input = input
        return SimpleNamespace(data=[
            SimpleNamespace(embedding=[float(index), 0.2, 0.3])
            for index, _ in enumerate(input, start=1)
        ])


class FakeBatchClient:
    def __init__(self):
        self.embeddings = FakeBatchEmbeddings()


class RagEmbeddingsTest(unittest.TestCase):
    def test_validate_embedding_dimensions_accepts_expected_length(self):
        validate_embedding_dimensions([0.1, 0.2, 0.3], expected_dimensions=3)

    def test_validate_embedding_dimensions_rejects_wrong_length(self):
        with self.assertRaises(ValueError) as ctx:
            validate_embedding_dimensions([0.1, 0.2], expected_dimensions=3)
        self.assertIn("임베딩 차원", str(ctx.exception))

    def test_create_embedding_uses_configured_model(self):
        fake_client = FakeClient()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_EMBEDDING_MODEL": "text-embedding-3-small", "OPENAI_EMBEDDING_DIMENSIONS": "3"}):
            embedding = create_embedding("hello", client=fake_client)
        self.assertEqual(embedding, [0.1, 0.2, 0.3])
        self.assertEqual(fake_client.embeddings.model, "text-embedding-3-small")
        self.assertEqual(fake_client.embeddings.input, "hello")

    def test_create_embedding_requires_api_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                create_embedding("hello", client=FakeClient())
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

    def test_create_embeddings_sends_one_ordered_batch(self):
        fake_client = FakeBatchClient()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_EMBEDDING_MODEL": "text-embedding-3-small", "OPENAI_EMBEDDING_DIMENSIONS": "3"}):
            embeddings = create_embeddings(("first", "second"), client=fake_client)
        self.assertEqual(embeddings, [[1.0, 0.2, 0.3], [2.0, 0.2, 0.3]])
        self.assertEqual(fake_client.embeddings.input, ["first", "second"])


if __name__ == "__main__":
    unittest.main()
