import unittest
import os
from unittest.mock import MagicMock, patch

from db.rag import (
    build_document_preview_query,
    build_search_chunks_query,
    insert_document,
    search_chunks,
    vector_to_pgvector_literal,
)


class RagDbTest(unittest.TestCase):
    def test_get_connection_requires_non_empty_database_password(self):
        with (
            patch.dict(os.environ, {"RAG_DB_PASSWORD": ""}, clear=True),
            patch("psycopg2.connect") as connect,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                import db.rag as rag_db

                rag_db.get_rag_db_connection()

        self.assertIn("RAG_DB_PASSWORD", str(ctx.exception))
        connect.assert_not_called()

    def test_get_connection_preserves_nonblank_password_whitespace(self):
        password = "  password with significant spaces  "
        with (
            patch.dict(os.environ, {"RAG_DB_PASSWORD": password}, clear=True),
            patch("psycopg2.connect") as connect,
        ):
            import db.rag as rag_db

            rag_db.get_rag_db_connection()

        self.assertEqual(connect.call_args.kwargs["password"], password)

    def test_get_connection_rejects_whitespace_only_database_password(self):
        with (
            patch.dict(os.environ, {"RAG_DB_PASSWORD": " \t\n "}, clear=True),
            patch("psycopg2.connect") as connect,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                import db.rag as rag_db

                rag_db.get_rag_db_connection()

        self.assertIn("RAG_DB_PASSWORD", str(ctx.exception))
        connect.assert_not_called()

    def test_insert_document_uses_provided_document_id(self):
        document_id = "12345678-1234-5678-1234-567812345678"

        class FakeCursor:
            def __init__(self):
                self.calls = []

            def execute(self, query, params):
                self.calls.append((query, params))

            def close(self):
                pass

        class FakeConnection:
            def __init__(self):
                self.cursor_instance = FakeCursor()

            def cursor(self):
                return self.cursor_instance

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        connection = FakeConnection()
        with patch("db.rag.get_rag_db_connection", return_value=connection):
            result = insert_document(
                user_uuid="user-1",
                title="Test",
                filename="paper.pdf",
                content_type="application/pdf",
                converted_markdown="# paper.pdf",
                chunks=[{"content": "chunk", "embedding": [0.0] * 1536}],
                document_id=document_id,
            )

        self.assertEqual(result["document_id"], document_id)
        self.assertEqual(connection.cursor_instance.calls[0][1][0], document_id)

    def test_insert_document_stores_structured_chunk_fields(self):
        class FakeCursor:
            def __init__(self):
                self.calls = []

            def execute(self, query, params):
                self.calls.append((query, params))

            def close(self):
                pass

        class FakeConnection:
            def __init__(self):
                self.cursor_instance = FakeCursor()

            def cursor(self):
                return self.cursor_instance

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        connection = FakeConnection()
        with patch("db.rag.get_rag_db_connection", return_value=connection):
            insert_document(
                user_uuid="user-1",
                title="Test",
                filename=None,
                content_type=None,
                converted_markdown="chunk",
                chunks=[
                    {
                        "content": "chunk",
                        "embedding_text": "description of image",
                        "chunk_type": "image",
                        "page": 3,
                        "image_index": 2,
                        "asset_filename": "figure-2.png",
                        "embedding": [0.0] * 1536,
                    }
                ],
            )

        chunk_insert_query, chunk_insert_params = connection.cursor_instance.calls[1]
        normalized_query = " ".join(chunk_insert_query.split())
        self.assertIn(
            "content, embedding_text, chunk_type, page, image_index, asset_filename, embedding",
            normalized_query,
        )
        self.assertEqual(
            chunk_insert_params[3:8],
            ("chunk", "description of image", "image", 3, 2),
        )
        self.assertEqual(chunk_insert_params[8], "figure-2.png")

    def test_insert_document_sanitizes_chunk_text_before_persistence(self):
        class FakeCursor:
            def __init__(self):
                self.calls = []

            def execute(self, query, params):
                self.calls.append((query, params))

            def close(self):
                pass

        class FakeConnection:
            def __init__(self):
                self.cursor_instance = FakeCursor()

            def cursor(self):
                return self.cursor_instance

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        leaked = "![Chart](https://assets.example/chart.png?token=SECRET_TOKEN)"
        connection = FakeConnection()
        with patch("db.rag.get_rag_db_connection", return_value=connection):
            insert_document(
                user_uuid="user-1",
                title="Test",
                filename=None,
                content_type=None,
                converted_markdown="preview may retain source conversion output",
                chunks=[
                    {
                        "content": leaked,
                        "embedding_text": leaked,
                        "embedding": [0.0] * 1536,
                    }
                ],
            )

        _, chunk_insert_params = connection.cursor_instance.calls[1]
        self.assertEqual(chunk_insert_params[3], "Chart")
        self.assertEqual(chunk_insert_params[4], "Chart")
        self.assertNotIn("SECRET_TOKEN", repr(chunk_insert_params))

    def test_search_chunks_sanitizes_legacy_stored_text(self):
        columns = (
            "chunk_id",
            "document_id",
            "document_title",
            "chunk_index",
            "content",
            "embedding_text",
            "chunk_type",
            "page",
            "image_index",
            "asset_filename",
            "similarity",
        )
        row = (
            "chunk-1",
            "document-1",
            "Legacy",
            0,
            "![Chart](https://assets.example/chart.png?token=SECRET_TOKEN)",
            "![Chart](https://assets.example/chart.png?token=SECRET_TOKEN)",
            "figure",
            2,
            1,
            "figure.png",
            0.91,
        )
        cursor = MagicMock()
        cursor.description = [(column,) for column in columns]
        cursor.fetchall.return_value = [row]
        connection = MagicMock()
        connection.cursor.return_value = cursor

        with patch("db.rag.get_rag_db_connection", return_value=connection):
            result = search_chunks("user-1", [0.0] * 1536, 1)

        self.assertEqual(result[0]["content"], "Chart")
        self.assertEqual(result[0]["embedding_text"], "Chart")
        self.assertNotIn("SECRET_TOKEN", repr(result))

    def test_insert_document_uses_legacy_defaults_for_missing_structured_chunk_fields(self):
        class FakeCursor:
            def __init__(self):
                self.calls = []

            def execute(self, query, params):
                self.calls.append((query, params))

            def close(self):
                pass

        class FakeConnection:
            def __init__(self):
                self.cursor_instance = FakeCursor()

            def cursor(self):
                return self.cursor_instance

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        connection = FakeConnection()
        with patch("db.rag.get_rag_db_connection", return_value=connection):
            insert_document(
                user_uuid="user-1",
                title="Test",
                filename=None,
                content_type=None,
                converted_markdown="chunk",
                chunks=[{"content": "chunk", "embedding": [0.0] * 1536}],
            )

        _, chunk_insert_params = connection.cursor_instance.calls[1]
        self.assertEqual(chunk_insert_params[3:8], ("chunk", "chunk", "text", None, None))

    def test_build_search_chunks_query_returns_structured_chunk_fields(self):
        query = build_search_chunks_query()

        for column in ("embedding_text", "chunk_type", "page", "image_index", "asset_filename"):
            with self.subTest(column=column):
                self.assertIn(f"c.{column}", query)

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

    def test_build_document_preview_query_returns_converted_markdown(self):
        query = build_document_preview_query()
        self.assertIn("converted_markdown", query)
        self.assertIn("WHERE d.id = %s", query)
        self.assertIn("AND d.user_uuid = %s", query)

    def test_insert_document_rejects_wrong_embedding_dimension_before_db_connection(self):
        with patch("db.rag.get_rag_db_connection", side_effect=AssertionError("db connection should not be opened")):
            with self.assertRaises(ValueError):
                insert_document(
                    user_uuid="user-1",
                    title="Test",
                    filename=None,
                    content_type=None,
                    converted_markdown="chunk",
                    chunks=[{"content": "chunk", "embedding": [0.1, 0.2]}],
                )

    def test_search_chunks_rejects_wrong_embedding_dimension_before_db_connection(self):
        with patch("db.rag.get_rag_db_connection", side_effect=AssertionError("db connection should not be opened")):
            with self.assertRaises(ValueError):
                search_chunks("user-1", [0.1, 0.2], 3)


if __name__ == "__main__":
    unittest.main()
