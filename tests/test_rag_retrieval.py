import unittest
from unittest.mock import patch

from util.rag_retrieval import deduplicate_chunks, load_retrieved_images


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

    def test_load_retrieved_images_keeps_rank_order_and_skips_unusable_assets(self):
        first_content = b"first-image"
        duplicate_content = b"duplicate-image"
        chunks = [
            {
                "chunk_type": "figure",
                "document_id": "12345678-1234-5678-1234-567812345678",
                "page": 2,
                "image_index": 1,
                "asset_filename": "first.png",
            },
            {"chunk_type": "text", "content": "Supporting text"},
            {
                "chunk_type": "figure",
                "document_id": "12345678-1234-5678-1234-567812345678",
                "page": 2,
                "image_index": 1,
                "asset_filename": "first-caption.png",
            },
            {
                "chunk_type": "figure",
                "document_id": "not-a-uuid",
                "page": 3,
                "image_index": 1,
                "asset_filename": "invalid.png",
            },
            {
                "chunk_type": "figure",
                "document_id": "87654321-4321-8765-4321-876543218765",
                "page": 4,
                "image_index": 1,
                "asset_filename": "broken.png",
            },
            {
                "chunk_type": "figure",
                "document_id": "87654321-4321-8765-4321-876543218765",
                "page": 5,
                "image_index": 1,
                "asset_filename": "second.png",
            },
        ]

        with patch("util.rag_retrieval.get_document_asset_path") as get_asset_path, patch(
            "util.rag_retrieval.prepare_image_for_model"
        ) as prepare:
            get_asset_path.side_effect = [
                _AssetPath(first_content),
                _AssetPath(b"not-an-image"),
                _AssetPath(duplicate_content),
            ]
            prepare.side_effect = [
                _prepared_image(first_content),
                OSError("invalid image"),
                _prepared_image(duplicate_content),
            ]

            result = load_retrieved_images(chunks, max_images=2, max_side=1024)

        self.assertEqual(
            [(image.label, image.source_number, image.content_type) for image in result],
            [("IMG1", 1, "image/jpeg"), ("IMG2", 6, "image/jpeg")],
        )
        self.assertEqual([image.content for image in result], [first_content, duplicate_content])
        self.assertNotIn(first_content.decode("ascii"), repr(result))
        self.assertNotIn(duplicate_content.decode("ascii"), repr(result))
        self.assertEqual(get_asset_path.call_count, 3)
        self.assertEqual(prepare.call_count, 3)

    def test_load_retrieved_images_rejects_nonpositive_max_side_before_selection(self):
        cases = (
            ([], 1),
            ([], 0),
        )

        for chunks, max_images in cases:
            with self.subTest(chunks=chunks, max_images=max_images):
                with self.assertRaises(ValueError):
                    load_retrieved_images(chunks, max_images=max_images, max_side=0)


class _AssetPath:
    def __init__(self, content: bytes):
        self._content = content

    def read_bytes(self) -> bytes:
        return self._content


def _prepared_image(content: bytes):
    from util.rag_images import PreparedImage

    return PreparedImage(content=content, content_type="image/jpeg")


if __name__ == "__main__":
    unittest.main()
