import unittest

from db.rag import build_search_chunks_query, vector_to_pgvector_literal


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


if __name__ == "__main__":
    unittest.main()
