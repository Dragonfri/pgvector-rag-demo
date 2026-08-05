# Small-Corpus Vector Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Disable the poorly sized IVFFlat index without deleting its reusable definition, then verify exact vector search returns chunks for the current small corpus.

**Architecture:** Keep the existing pgvector cosine-distance SQL and remove only the optional ANN access path. Preserve the IVFFlat DDL as commented documentation for a future large corpus, and apply a one-time `DROP INDEX IF EXISTS` to the current database without changing tables or stored data.

**Tech Stack:** PostgreSQL 16, pgvector, Python 3.12, unittest, FastAPI

## Global Constraints

- Preserve all rows in `rag_documents` and `rag_chunks` and all stored embeddings.
- Keep the IVFFlat DDL in `docker/postgres/init/001_rag.sql` as comments that can be enabled later.
- Do not change caption extraction, chunk construction, or the RAG API contract.
- Limit automated tests to the index configuration and related DB search behavior.

---

### Task 1: Preserve but disable the IVFFlat initialization DDL

**Files:**
- Create: `tests/test_rag_schema.py`
- Modify: `docker/postgres/init/001_rag.sql:36-39`
- Modify: `README.md`

**Interfaces:**
- Consumes: PostgreSQL initialization SQL loaded by Docker Compose for a fresh database.
- Produces: Active schema SQL with no IVFFlat index and a commented, reusable IVFFlat template named `idx_rag_chunks_embedding_cosine`.

- [ ] **Step 1: Write the failing schema test**

```python
import os
import unittest
from pathlib import Path
import uuid

from dotenv import load_dotenv
from psycopg2 import sql

import db.rag as rag_db


load_dotenv()


class RagSchemaTests(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("RAG_RUN_SCHEMA_INTEGRATION") == "1",
        "set RAG_RUN_SCHEMA_INTEGRATION=1 to run schema integration tests",
    )
    def test_ivfflat_definition_is_preserved_but_disabled(self):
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
```

- [ ] **Step 2: Run the test and verify RED**

Run: `$env:RAG_RUN_SCHEMA_INTEGRATION='1'; .\.venv\Scripts\python.exe -m unittest tests.test_rag_schema -v`

Expected: FAIL because executing the current initialization SQL creates `idx_rag_chunks_embedding_cosine` in the isolated schema.

- [ ] **Step 3: Comment out the IVFFlat DDL with an activation note**

```sql
-- The demo uses exact cosine search while the corpus is small. For a sufficiently
-- large corpus, tune lists/probes for its size and uncomment this index definition.
-- CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_cosine
--     ON rag_chunks
--     USING ivfflat (embedding vector_cosine_ops)
--     WITH (lists = 100);
```

Add a README note explaining that small corpora use exact search and that enabling IVFFlat requires data-size tuning and index creation on the live database.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `$env:RAG_RUN_SCHEMA_INTEGRATION='1'; .\.venv\Scripts\python.exe -m unittest tests.test_rag_schema tests.test_rag_db -v`

Expected: PASS with no test failures.

- [ ] **Step 5: Commit the schema configuration change**

```powershell
git add -- tests/test_rag_schema.py docker/postgres/init/001_rag.sql README.md
git commit -m "fix: use exact search for small rag corpora"
```

### Task 2: Apply and verify the current database change

**Files:**
- No repository files changed.

**Interfaces:**
- Consumes: Current `.env` database connection and the existing `idx_rag_chunks_embedding_cosine` index.
- Produces: The same tables and rows with the optional IVFFlat index absent, causing the existing cosine-distance query to use exact search.

- [ ] **Step 1: Record pre-migration data and index state**

Run a read-only query that records document count, chunk count, non-null embedding count, and whether `idx_rag_chunks_embedding_cosine` exists.

Expected: 1 current document, 40 current chunks, 40 embeddings, and the index present.

- [ ] **Step 2: Remove only the current IVFFlat index**

Execute exactly:

```sql
DROP INDEX IF EXISTS idx_rag_chunks_embedding_cosine;
```

- [ ] **Step 3: Verify data preservation and index removal**

Run the same state query from Step 1.

Expected: document, chunk, and embedding counts are unchanged; the index is absent.

- [ ] **Step 4: Verify the original API symptom**

Run:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/rags/search' `
  -Method Post `
  -ContentType 'application/json' `
  -Body '{"user_uuid":"demo-user","query":"Figure 12","top_k":5}'
```

Expected: `chunks` contains five retrieved chunks instead of an empty array.

- [ ] **Step 5: Run the related test set and inspect the final diff**

Run: `$env:RAG_RUN_SCHEMA_INTEGRATION='1'; .\.venv\Scripts\python.exe -m unittest tests.test_rag_schema tests.test_rag_db tests.test_rag_router -v`

Run: `git diff --check`

Expected: all tests pass and the diff check reports no whitespace errors.
