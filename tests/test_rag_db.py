import unittest
from unittest.mock import patch

from db.rag import build_search_chunks_query, insert_document, search_chunks, vector_to_pgvector_literal


class RagDbTest(unittest.TestCase):
    def test_vector_to_pgvector_literal(self):
        self.assertEqual(vector_to_pgvector_literal([0.1, -2.0, 3.25]), "[0.1,-2,3.25]")

    def test_vector_to_pgvector_literal_rejects_empty_vector(self):
        with self.assertRaises(ValueError):
            vector_to_pgvector_literal([])

    def test_build_search_chunks_query_uses_cosine_distance(self):
        query = build_search_chunks_query()
        self.assertIn("embedding <=> %s::vector", query)
        self.assertIn("ORDER BY c.embedding <=> %s::vector", query)
        self.assertIn("LIMIT %s", query)

    def test_insert_document_rejects_wrong_embedding_dimension_before_db_connection(self):
        with patch("db.rag.get_rag_db_connection", side_effect=AssertionError("db connection should not be opened")):
            with self.assertRaises(ValueError):
                insert_document(
                    user_uuid="user-1",
                    title="Test",
                    filename=None,
                    content_type=None,
                    chunks=[{"content": "chunk", "embedding": [0.1, 0.2]}],
                )

    def test_search_chunks_rejects_wrong_embedding_dimension_before_db_connection(self):
        with patch("db.rag.get_rag_db_connection", side_effect=AssertionError("db connection should not be opened")):
            with self.assertRaises(ValueError):
                search_chunks("user-1", [0.1, 0.2], 3)


if __name__ == "__main__":
    unittest.main()
