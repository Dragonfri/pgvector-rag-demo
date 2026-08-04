import unittest

from util.rag_retrieval import deduplicate_chunks


class RagRetrievalTest(unittest.TestCase):
    def test_deduplicates_figures_by_structured_identity_and_keeps_rank_order(self):
        chunks = [
            {
                "document_id": "doc-1",
                "page": 4,
                "image_index": 2,
                "content": "Figure 2",
                "similarity": 0.91,
            },
            {
                "document_id": "doc-1",
                "page": 4,
                "image_index": 2,
                "content": "Figure 2 with another caption",
                "similarity": 0.83,
            },
            {
                "document_id": "doc-1",
                "page": 5,
                "image_index": 2,
                "content": "Different figure",
                "similarity": 0.8,
            },
        ]

        result = deduplicate_chunks(chunks, limit=2)

        self.assertEqual(result, [chunks[0], chunks[2]])

    def test_deduplicates_legacy_text_by_normalized_content(self):
        chunks = [
            {"content": "same   text\nwith spaces", "similarity": 0.7},
            {"content": " same text with   spaces ", "similarity": 0.6},
            {"content": "different text", "similarity": 0.5},
        ]

        result = deduplicate_chunks(chunks, limit=3)

        self.assertEqual(result, [chunks[0], chunks[2]])


if __name__ == "__main__":
    unittest.main()
