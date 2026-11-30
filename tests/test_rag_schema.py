import os
from pathlib import Path
import unittest
import uuid

from dotenv import load_dotenv
from psycopg2 import sql

import db.rag as rag_db


load_dotenv()


class RagSchemaIntegrationTest(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("RAG_RUN_SCHEMA_INTEGRATION") == "1",
        "set RAG_RUN_SCHEMA_INTEGRATION=1 to run schema integration tests",
    )
    def test_small_corpus_initialization_does_not_create_ivfflat_index(self):
        initialization_sql = Path("docker/postgres/init/001_rag.sql").read_text(
            encoding="utf-8"
        )
        structured_chunks_sql = Path(
            "docker/postgres/init/002_structured_chunks.sql"
        ).read_text(encoding="utf-8")
        generalized_documents_sql = Path(
            "docker/postgres/init/003_generalized_documents.sql"
        ).read_text(encoding="utf-8")
        schema_name = f"rag_schema_test_{uuid.uuid4().hex}"
        legacy_user = f"legacy-{uuid.uuid4()}"
        document_id = str(uuid.uuid4())
        connection = rag_db.get_rag_db_connection()
        cursor = connection.cursor()
        try:
            cursor.execute(
                sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name))
            )
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}, public").format(
                    sql.Identifier(schema_name)
                )
            )
            cursor.execute(initialization_sql)
            cursor.execute(structured_chunks_sql)
            cursor.execute(
                """
                ALTER TABLE rag_documents
                    DROP COLUMN collection_id CASCADE,
                    DROP COLUMN source_type CASCADE,
                    DROP COLUMN source_id CASCADE,
                    DROP COLUMN metadata CASCADE,
                    DROP COLUMN version CASCADE,
                    DROP COLUMN status CASCADE,
                    DROP COLUMN updated_at CASCADE;
                ALTER TABLE rag_chunks
                    DROP COLUMN metadata CASCADE;
                """
            )
            cursor.execute(
                """
                INSERT INTO rag_documents (id, user_uuid, title, converted_markdown)
                VALUES (%s::uuid, %s, %s, %s)
                """,
                (document_id, legacy_user, "Legacy", "Legacy content"),
            )
            cursor.execute(generalized_documents_sql)
            cursor.execute(generalized_documents_sql)
            cursor.execute(
                """
                SELECT collection_id, source_type, source_id, metadata, version, status
                FROM rag_documents
                WHERE id = %s::uuid
                """,
                (document_id,),
            )
            self.assertEqual(
                cursor.fetchone(),
                (legacy_user, "legacy", document_id, {}, 1, "completed"),
            )
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM pg_indexes
                WHERE schemaname = %s
                  AND indexname = 'idx_rag_chunks_embedding_cosine'
                """,
                (schema_name,),
            )
            self.assertEqual(cursor.fetchone()[0], 0)
        finally:
            connection.rollback()
            cursor.close()
            connection.close()


if __name__ == "__main__":
    unittest.main()
