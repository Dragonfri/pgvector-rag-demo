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
        schema_name = f"rag_schema_test_{uuid.uuid4().hex}"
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
