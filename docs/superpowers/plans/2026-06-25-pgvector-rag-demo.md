# pgvector RAG 데모 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 기존 FastAPI 서버에 로컬 pgvector DB, OpenAI `text-embedding-3-small` 임베딩, RAG 채팅 API, 최소 브라우저 UI를 추가한다.

**Architecture:** 기존 `/chat` 흐름은 유지하고 `/rags` 아래에 RAG 전용 API를 완성한다. RAG 데이터는 로컬 Docker PostgreSQL + pgvector에 저장하고, 임베딩은 OpenAI API, 답변 생성은 기존 `CHAT_BASE_URL` LLM 서버를 사용한다.

**Tech Stack:** Python 3.12, FastAPI, OpenAI Python SDK, psycopg2, PostgreSQL pgvector, Docker Compose, 표준 `unittest`, 정적 HTML/CSS/JavaScript.

## Global Constraints

- 기존 원격 DB 설정과 chatbot DB 코드는 RAG 저장소로 사용하지 않는다.
- RAG DB는 `RAG_DB_*` 환경변수만 사용한다.
- OpenAI 임베딩 모델 기본값은 `text-embedding-3-small`이다.
- 임베딩 차원은 `1536`으로 검증하고 DB 컬럼은 `vector(1536)`으로 둔다.
- 첫 데모 문서 형식은 `.txt`, `.md`만 지원한다.
- 기존 `/chat` 엔드포인트는 일반 채팅용으로 유지한다.
- `.env`의 `OPENAI_API_KEY` 값은 비워 둔다. 실제 키는 사용자가 로컬에서 입력한다.
- 프론트엔드 프레임워크는 추가하지 않는다.

---

## File Structure

- Modify: `docker-compose.yml`
  - `rag-postgres` 서비스를 추가하고 FastAPI 컨테이너가 RAG DB 환경변수를 받게 한다.
- Create: `docker/postgres/init/001_rag.sql`
  - `vector` extension, RAG 테이블, 벡터 인덱스를 만든다.
- Modify: `.env`
  - RAG DB와 OpenAI 임베딩 설정 키를 추가하되 `OPENAI_API_KEY=`는 빈 값으로 둔다.
- Create: `util/rag_text.py`
  - 업로드된 `.txt`, `.md` 파일에서 텍스트를 추출하고 청크로 나눈다.
- Create: `util/rag_embeddings.py`
  - OpenAI 임베딩 호출과 차원 검증을 담당한다.
- Create: `util/rag_prompt.py`
  - 검색된 청크와 질문으로 RAG용 chat messages를 만든다.
- Create: `util/rag_llm.py`
  - 기존 OpenAI 호환 LLM 서버에 chat completion을 요청한다.
- Modify: `db/rag.py`
  - RAG 전용 DB 연결, 문서 저장, 문서 목록, 벡터 검색을 구현한다.
- Modify: `entity/rag.py`
  - RAG 검색/채팅 요청 모델을 추가한다.
- Replace: `routers/rags.py`
  - 기존 업로드 골격을 실제 RAG 문서 등록, 검색, 채팅 API로 바꾼다.
- Modify: `server.py`
  - 정적 UI 파일을 서빙하고 `/demo/rag` 라우트를 추가한다.
- Create: `static/rag-demo.html`
  - 문서 업로드, 문서 목록, RAG 채팅, source chunk 확인 UI를 제공한다.
- Create: `tests/test_rag_text.py`
  - 텍스트 추출과 청크 분할을 검증한다.
- Create: `tests/test_rag_embeddings.py`
  - 임베딩 차원 검증과 fake client 기반 호출을 검증한다.
- Create: `tests/test_rag_prompt.py`
  - RAG 프롬프트에 context와 질문이 포함되는지 검증한다.
- Create: `tests/test_rag_db.py`
  - pgvector literal 변환과 검색 SQL parameter 구성을 검증한다.

---

### Task 1: 로컬 pgvector DB와 환경 설정

**Files:**
- Modify: `docker-compose.yml`
- Modify: `.env`
- Create: `docker/postgres/init/001_rag.sql`

**Interfaces:**
- Consumes: 기존 FastAPI 서비스명 `fastapi-app`
- Produces:
  - Docker service `rag-postgres`
  - DB table `rag_documents`
  - DB table `rag_chunks`
  - 환경변수 `RAG_DB_HOST`, `RAG_DB_PORT`, `RAG_DB_NAME`, `RAG_DB_USER`, `RAG_DB_PASSWORD`, `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL`, `OPENAI_EMBEDDING_DIMENSIONS`, `RAG_TOP_K`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`

- [ ] **Step 1: Docker Compose에 pgvector DB를 추가한다**

`docker-compose.yml`을 다음 구조로 수정한다. 기존 `fastapi-app` 설정은 유지하고 `env_file`, RAG DB 환경변수, `depends_on`, `rag-postgres`, `volumes`를 추가한다.

```yaml
services:
  fastapi-app:
    image: oldfoxjh/ai-server:1.0
    container_name: ai_server
    env_file:
      - .env
    environment:
      - PYTHONUNBUFFERED=1
      - RAG_DB_HOST=rag-postgres
      - RAG_DB_PORT=5432
      - RAG_DB_NAME=rag_demo
      - RAG_DB_USER=rag_demo
      - RAG_DB_PASSWORD=rag_demo_password
    ports:
      - "8000:8000"
    volumes:
      - .:/app
    working_dir: /app
    command: uvicorn server:app --host 0.0.0.0 --port 8000 --reload
    depends_on:
      - rag-postgres

  rag-postgres:
    image: pgvector/pgvector:pg16
    container_name: rag_postgres
    environment:
      - POSTGRES_DB=rag_demo
      - POSTGRES_USER=rag_demo
      - POSTGRES_PASSWORD=rag_demo_password
    ports:
      - "5432:5432"
    volumes:
      - rag_postgres_data:/var/lib/postgresql/data
      - ./docker/postgres/init:/docker-entrypoint-initdb.d:ro

volumes:
  rag_postgres_data:
```

- [ ] **Step 2: RAG DB 초기화 SQL을 만든다**

`docker/postgres/init/001_rag.sql`을 생성한다.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_documents (
    id uuid PRIMARY KEY,
    user_uuid text NOT NULL,
    title text NOT NULL,
    filename text,
    content_type text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    content text NOT NULL,
    embedding vector(1536) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_rag_documents_user_uuid_created_at
    ON rag_documents (user_uuid, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_document_id_chunk_index
    ON rag_chunks (document_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_cosine
    ON rag_chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
```

- [ ] **Step 3: `.env`에 RAG 설정을 추가한다**

기존 값은 보존하고 파일 끝에 아래 값을 추가한다. `OPENAI_API_KEY`는 빈 값으로 둔다.

```env

# RAG local database
RAG_DB_HOST=127.0.0.1
RAG_DB_PORT=5432
RAG_DB_NAME=rag_demo
RAG_DB_USER=rag_demo
RAG_DB_PASSWORD=rag_demo_password

# OpenAI embeddings
OPENAI_API_KEY=
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_DIMENSIONS=1536

# RAG retrieval
RAG_TOP_K=5
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
```

- [ ] **Step 4: 설정 파일을 검증한다**

Run: `docker compose config`

Expected: exit code `0`, 출력에 `rag-postgres` 서비스와 `rag_postgres_data` volume이 보인다.

- [ ] **Step 5: 커밋한다**

```bash
git add docker-compose.yml .env docker/postgres/init/001_rag.sql
git commit -m "chore: add local pgvector database"
```

---

### Task 2: 텍스트 처리, 임베딩, 프롬프트 유틸리티

**Files:**
- Create: `util/rag_text.py`
- Create: `util/rag_embeddings.py`
- Create: `util/rag_prompt.py`
- Create: `tests/test_rag_text.py`
- Create: `tests/test_rag_embeddings.py`
- Create: `tests/test_rag_prompt.py`

**Interfaces:**
- Produces:
  - `extract_text(filename: str, content_type: str | None, raw_bytes: bytes) -> str`
  - `split_text(text: str, chunk_size: int, overlap: int) -> list[str]`
  - `create_embedding(text: str, client: object | None = None) -> list[float]`
  - `validate_embedding_dimensions(embedding: list[float], expected_dimensions: int | None = None) -> None`
  - `build_rag_messages(question: str, chunks: list[dict], system_prompt: str | None = None) -> list[dict[str, str]]`

- [ ] **Step 1: 텍스트 유틸리티 실패 테스트를 작성한다**

Create `tests/test_rag_text.py`.

```python
import unittest

from util.rag_text import extract_text, split_text


class RagTextTest(unittest.TestCase):
    def test_extract_text_accepts_txt(self):
        text = extract_text("sample.txt", "text/plain", "hello rag".encode("utf-8"))
        self.assertEqual(text, "hello rag")

    def test_extract_text_rejects_pdf_for_first_demo(self):
        with self.assertRaises(ValueError) as ctx:
            extract_text("sample.pdf", "application/pdf", b"%PDF")
        self.assertIn("지원하지 않는 파일 형식", str(ctx.exception))

    def test_split_text_uses_overlap(self):
        chunks = split_text("abcdefghij", chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["abcd", "defg", "ghij"])

    def test_split_text_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_text("abc", chunk_size=3, overlap=3)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m unittest tests.test_rag_text -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'util.rag_text'`.

- [ ] **Step 3: 텍스트 유틸리티를 구현한다**

Create `util/rag_text.py`.

```python
from pathlib import Path


SUPPORTED_SUFFIXES = {".txt", ".md"}
SUPPORTED_CONTENT_TYPES = {"text/plain", "text/markdown", "text/x-markdown"}


def extract_text(filename: str, content_type: str | None, raw_bytes: bytes) -> str:
    suffix = Path(filename or "").suffix.lower()
    normalized_content_type = (content_type or "").split(";")[0].strip().lower()
    if suffix not in SUPPORTED_SUFFIXES and normalized_content_type not in SUPPORTED_CONTENT_TYPES:
        raise ValueError("지원하지 않는 파일 형식입니다. 첫 데모에서는 .txt, .md 파일만 지원합니다.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("문서를 UTF-8 텍스트로 읽을 수 없습니다.") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("문서 내용이 비어 있습니다.")
    return text


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size는 1 이상이어야 합니다.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap은 0 이상이고 chunk_size보다 작아야 합니다.")

    normalized = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(normalized):
        end = start + chunk_size
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start += step

    return chunks
```

- [ ] **Step 4: 텍스트 테스트 통과를 확인한다**

Run: `python -m unittest tests.test_rag_text -v`

Expected: all tests PASS.

- [ ] **Step 5: 임베딩 유틸리티 실패 테스트를 작성한다**

Create `tests/test_rag_embeddings.py`.

```python
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from util.rag_embeddings import create_embedding, validate_embedding_dimensions


class FakeEmbeddings:
    def create(self, model, input):
        self.model = model
        self.input = input
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 6: 실패를 확인한다**

Run: `python -m unittest tests.test_rag_embeddings -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'util.rag_embeddings'`.

- [ ] **Step 7: 임베딩 유틸리티를 구현한다**

Create `util/rag_embeddings.py`.

```python
import os
from typing import Any

from openai import OpenAI


def get_embedding_model() -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def get_embedding_dimensions() -> int:
    raw_value = os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536")
    try:
        return int(raw_value)
    except ValueError as exc:
        raise RuntimeError("OPENAI_EMBEDDING_DIMENSIONS는 정수여야 합니다.") from exc


def validate_embedding_dimensions(embedding: list[float], expected_dimensions: int | None = None) -> None:
    expected = expected_dimensions if expected_dimensions is not None else get_embedding_dimensions()
    if len(embedding) != expected:
        raise ValueError(f"임베딩 차원이 맞지 않습니다. expected={expected}, actual={len(embedding)}")


def create_embedding(text: str, client: Any | None = None) -> list[float]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    if not text.strip():
        raise ValueError("임베딩할 텍스트가 비어 있습니다.")

    embedding_client = client or OpenAI(api_key=api_key)
    response = embedding_client.embeddings.create(
        model=get_embedding_model(),
        input=text,
    )
    embedding = [float(value) for value in response.data[0].embedding]
    validate_embedding_dimensions(embedding)
    return embedding
```

- [ ] **Step 8: 임베딩 테스트 통과를 확인한다**

Run: `python -m unittest tests.test_rag_embeddings -v`

Expected: all tests PASS.

- [ ] **Step 9: 프롬프트 유틸리티 실패 테스트를 작성한다**

Create `tests/test_rag_prompt.py`.

```python
import unittest

from util.rag_prompt import build_rag_messages


class RagPromptTest(unittest.TestCase):
    def test_build_rag_messages_includes_context_and_question(self):
        chunks = [
            {
                "document_title": "운영 문서",
                "chunk_index": 0,
                "content": "서비스 점검 시간은 매주 수요일 02시입니다.",
                "similarity": 0.91,
            }
        ]
        messages = build_rag_messages("점검 시간이 언제야?", chunks)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("검색된 참고 문맥", messages[1]["content"])
        self.assertIn("서비스 점검 시간", messages[1]["content"])
        self.assertIn("점검 시간이 언제야?", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 10: 실패를 확인한다**

Run: `python -m unittest tests.test_rag_prompt -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'util.rag_prompt'`.

- [ ] **Step 11: 프롬프트 유틸리티를 구현한다**

Create `util/rag_prompt.py`.

```python
DEFAULT_RAG_SYSTEM_PROMPT = (
    "너는 검색된 참고 문맥을 우선 사용해 답하는 RAG assistant다. "
    "참고 문맥에 없는 내용은 추측하지 말고, 문맥에서 확인할 수 없다고 말한다. "
    "답변은 한국어로 간결하게 작성한다."
)


def build_rag_messages(question: str, chunks: list[dict], system_prompt: str | None = None) -> list[dict[str, str]]:
    if not question.strip():
        raise ValueError("질문이 비어 있습니다.")

    context_blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        title = str(chunk.get("document_title") or "제목 없음")
        chunk_index = chunk.get("chunk_index")
        similarity = chunk.get("similarity")
        content = str(chunk.get("content") or "").strip()
        context_blocks.append(
            f"[{index}] title={title}, chunk_index={chunk_index}, similarity={similarity}\n{content}"
        )

    context_text = "\n\n".join(context_blocks) if context_blocks else "검색된 참고 문맥이 없습니다."
    user_content = (
        "검색된 참고 문맥:\n"
        f"{context_text}\n\n"
        "사용자 질문:\n"
        f"{question.strip()}"
    )

    return [
        {"role": "system", "content": system_prompt or DEFAULT_RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
```

- [ ] **Step 12: 유틸리티 전체 테스트를 실행한다**

Run: `python -m unittest tests.test_rag_text tests.test_rag_embeddings tests.test_rag_prompt -v`

Expected: all tests PASS.

- [ ] **Step 13: 커밋한다**

```bash
git add util/rag_text.py util/rag_embeddings.py util/rag_prompt.py tests/test_rag_text.py tests/test_rag_embeddings.py tests/test_rag_prompt.py
git commit -m "feat: add rag text embedding and prompt utilities"
```

---

### Task 3: RAG DB 접근 모듈

**Files:**
- Modify: `db/rag.py`
- Create: `tests/test_rag_db.py`

**Interfaces:**
- Consumes:
  - `RAG_DB_HOST`, `RAG_DB_PORT`, `RAG_DB_NAME`, `RAG_DB_USER`, `RAG_DB_PASSWORD`
  - `embedding vector(1536)` schema from Task 1
- Produces:
  - `vector_to_pgvector_literal(embedding: list[float]) -> str`
  - `get_rag_db_connection()`
  - `insert_document(user_uuid: str, title: str, filename: str | None, content_type: str | None, chunks: list[dict]) -> dict`
  - `list_documents(user_uuid: str | None = None) -> list[dict]`
  - `search_chunks(user_uuid: str, query_embedding: list[float], top_k: int) -> list[dict]`

- [ ] **Step 1: DB 유틸리티 실패 테스트를 작성한다**

Create `tests/test_rag_db.py`.

```python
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
```

- [ ] **Step 2: 실패를 확인한다**

Run: `python -m unittest tests.test_rag_db -v`

Expected: FAIL because `build_search_chunks_query` and `vector_to_pgvector_literal` are not implemented.

- [ ] **Step 3: RAG DB 모듈을 구현한다**

Replace `db/rag.py`.

```python
import os
import uuid
from typing import Any

import psycopg2


def get_rag_db_connection():
    return psycopg2.connect(
        user=os.getenv("RAG_DB_USER", "rag_demo"),
        password=os.getenv("RAG_DB_PASSWORD", "rag_demo_password"),
        host=os.getenv("RAG_DB_HOST", "127.0.0.1"),
        port=os.getenv("RAG_DB_PORT", "5432"),
        database=os.getenv("RAG_DB_NAME", "rag_demo"),
        connect_timeout=5,
    )


def vector_to_pgvector_literal(embedding: list[float]) -> str:
    if not embedding:
        raise ValueError("embedding은 비어 있을 수 없습니다.")
    values = ",".join(format(float(value), ".10g") for value in embedding)
    return f"[{values}]"


def _rows_to_dicts(cursor, rows) -> list[dict[str, Any]]:
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in rows]


def insert_document(
    user_uuid: str,
    title: str,
    filename: str | None,
    content_type: str | None,
    chunks: list[dict],
) -> dict:
    document_id = str(uuid.uuid4())
    conn = None
    cursor = None
    try:
        conn = get_rag_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO rag_documents (id, user_uuid, title, filename, content_type)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (document_id, user_uuid, title, filename, content_type),
        )
        for index, chunk in enumerate(chunks):
            cursor.execute(
                """
                INSERT INTO rag_chunks (id, document_id, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s::vector)
                """,
                (
                    str(uuid.uuid4()),
                    document_id,
                    index,
                    chunk["content"],
                    vector_to_pgvector_literal(chunk["embedding"]),
                ),
            )
        conn.commit()
        return {
            "document_id": document_id,
            "user_uuid": user_uuid,
            "title": title,
            "filename": filename,
            "content_type": content_type,
            "chunk_count": len(chunks),
        }
    except Exception:
        if conn is not None:
            conn.rollback()
        raise
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()


def list_documents(user_uuid: str | None = None) -> list[dict]:
    conn = None
    cursor = None
    try:
        conn = get_rag_db_connection()
        cursor = conn.cursor()
        if user_uuid:
            cursor.execute(
                """
                SELECT d.id::text AS document_id,
                       d.user_uuid,
                       d.title,
                       d.filename,
                       d.content_type,
                       d.created_at,
                       COUNT(c.id)::int AS chunk_count
                FROM rag_documents d
                LEFT JOIN rag_chunks c ON c.document_id = d.id
                WHERE d.user_uuid = %s
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """,
                (user_uuid,),
            )
        else:
            cursor.execute(
                """
                SELECT d.id::text AS document_id,
                       d.user_uuid,
                       d.title,
                       d.filename,
                       d.content_type,
                       d.created_at,
                       COUNT(c.id)::int AS chunk_count
                FROM rag_documents d
                LEFT JOIN rag_chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """
            )
        return _rows_to_dicts(cursor, cursor.fetchall())
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()


def build_search_chunks_query() -> str:
    return """
        SELECT c.id::text AS chunk_id,
               d.id::text AS document_id,
               d.title AS document_title,
               c.chunk_index,
               c.content,
               1 - (c.embedding <=> %s::vector) AS similarity
        FROM rag_chunks c
        JOIN rag_documents d ON d.id = c.document_id
        WHERE d.user_uuid = %s
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """


def search_chunks(user_uuid: str, query_embedding: list[float], top_k: int) -> list[dict]:
    query_vector = vector_to_pgvector_literal(query_embedding)
    conn = None
    cursor = None
    try:
        conn = get_rag_db_connection()
        cursor = conn.cursor()
        cursor.execute(build_search_chunks_query(), (query_vector, user_uuid, query_vector, top_k))
        return _rows_to_dicts(cursor, cursor.fetchall())
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()
```

- [ ] **Step 4: DB 유닛 테스트 통과를 확인한다**

Run: `python -m unittest tests.test_rag_db -v`

Expected: all tests PASS.

- [ ] **Step 5: Python 문법 검사를 실행한다**

Run: `python -m py_compile db/rag.py`

Expected: exit code `0`.

- [ ] **Step 6: 커밋한다**

```bash
git add db/rag.py tests/test_rag_db.py
git commit -m "feat: add rag pgvector repository"
```

---

### Task 4: RAG API와 LLM 연결

**Files:**
- Modify: `entity/rag.py`
- Create: `util/rag_llm.py`
- Replace: `routers/rags.py`

**Interfaces:**
- Consumes:
  - `extract_text`, `split_text`
  - `create_embedding`
  - `build_rag_messages`
  - `insert_document`, `list_documents`, `search_chunks`
- Produces:
  - `GET /rags/documents`
  - `POST /rags/documents`
  - `POST /rags/search`
  - `POST /rags/chat`
  - `create_chat_completion(messages: list[dict[str, str]]) -> str`

- [ ] **Step 1: RAG 요청 모델을 구현한다**

Replace `entity/rag.py`.

```python
from pydantic import BaseModel, Field


class RagRequest(BaseModel):
    user_uuid: str = Field(min_length=1, description="문서를 등록하는 사용자 식별자")
    title: str = Field(min_length=1, description="문서 제목")


class RagSearchRequest(BaseModel):
    user_uuid: str = Field(min_length=1, description="검색 대상 사용자 식별자")
    query: str = Field(min_length=1, description="검색 질문")
    top_k: int | None = Field(default=None, ge=1, le=20, description="반환할 청크 수")


class RagChatRequest(BaseModel):
    user_uuid: str = Field(min_length=1, description="검색 대상 사용자 식별자")
    question: str = Field(min_length=1, description="RAG 채팅 질문")
    top_k: int | None = Field(default=None, ge=1, le=20, description="검색할 청크 수")
```

- [ ] **Step 2: LLM 호출 유틸리티를 만든다**

Create `util/rag_llm.py`.

```python
import os
from typing import Any

from openai import OpenAI


def create_chat_completion(messages: list[dict[str, str]], client: Any | None = None) -> str:
    base_url = os.getenv("CHAT_BASE_URL", "").strip()
    model_name = os.getenv("CHAT_MODEL_NAME", "").strip()
    if not base_url:
        raise RuntimeError("CHAT_BASE_URL이 설정되어 있지 않습니다.")
    if not model_name:
        raise RuntimeError("CHAT_MODEL_NAME이 설정되어 있지 않습니다.")

    llm_client = client or OpenAI(api_key="vllm", base_url=base_url)
    response = llm_client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=int(os.getenv("CHAT_MAX_TOKENS", "2048")),
        temperature=float(os.getenv("CHAT_TEMPERATURE", "0.2")),
    )
    return (response.choices[0].message.content or "").strip()
```

- [ ] **Step 3: RAG 라우터를 구현한다**

Replace `routers/rags.py`.

```python
import os
from typing import Annotated

import psycopg2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

import db.rag as rag_db
from entity.rag import RagChatRequest, RagSearchRequest
from util.rag_embeddings import create_embedding
from util.rag_llm import create_chat_completion
from util.rag_prompt import build_rag_messages
from util.rag_text import extract_text, split_text


router = APIRouter(
    prefix="/rags",
    tags=["rags"],
    responses={404: {"description": "Not found"}},
)


def _get_int_env(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=f"{name}는 정수여야 합니다.") from exc


def _http_error_from_exception(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=500, detail=str(exc))
    if isinstance(exc, psycopg2.Error):
        return HTTPException(status_code=500, detail=f"RAG DB 오류: {str(exc).strip()}")
    return HTTPException(status_code=500, detail=str(exc))


@router.get("/documents")
async def documents(user_uuid: str | None = None):
    try:
        return {"documents": rag_db.list_documents(user_uuid)}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/documents")
async def create_document(
    user_uuid: Annotated[str, Form()],
    title: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
):
    try:
        raw_bytes = await file.read()
        text = extract_text(file.filename or "", file.content_type, raw_bytes)
        chunks = split_text(
            text,
            chunk_size=_get_int_env("RAG_CHUNK_SIZE", 1000),
            overlap=_get_int_env("RAG_CHUNK_OVERLAP", 200),
        )
        if not chunks:
            raise ValueError("저장할 청크가 없습니다.")

        chunk_rows = [{"content": chunk, "embedding": create_embedding(chunk)} for chunk in chunks]
        document = rag_db.insert_document(
            user_uuid=user_uuid,
            title=title,
            filename=file.filename,
            content_type=file.content_type,
            chunks=chunk_rows,
        )
        return {"document": document}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/search")
async def search(request: RagSearchRequest):
    try:
        top_k = request.top_k or _get_int_env("RAG_TOP_K", 5)
        query_embedding = create_embedding(request.query)
        chunks = rag_db.search_chunks(request.user_uuid, query_embedding, top_k)
        return {"chunks": chunks}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc


@router.post("/chat")
async def rag_chat(request: RagChatRequest):
    try:
        top_k = request.top_k or _get_int_env("RAG_TOP_K", 5)
        query_embedding = create_embedding(request.question)
        chunks = rag_db.search_chunks(request.user_uuid, query_embedding, top_k)
        messages = build_rag_messages(request.question, chunks)
        answer = create_chat_completion(messages)
        return {"chat": answer, "sources": chunks}
    except Exception as exc:
        raise _http_error_from_exception(exc) from exc
```

- [ ] **Step 4: 유닛 테스트와 문법 검사를 실행한다**

Run: `python -m unittest discover -s tests -v`

Expected: all tests PASS.

Run: `python -m py_compile entity/rag.py util/rag_llm.py routers/rags.py`

Expected: exit code `0`.

- [ ] **Step 5: 커밋한다**

```bash
git add entity/rag.py util/rag_llm.py routers/rags.py
git commit -m "feat: add rag document search and chat api"
```

---

### Task 5: 최소 RAG 데모 UI와 서버 라우트

**Files:**
- Modify: `server.py`
- Create: `static/rag-demo.html`

**Interfaces:**
- Consumes:
  - `GET /rags/documents`
  - `POST /rags/documents`
  - `POST /rags/chat`
- Produces:
  - `GET /demo/rag`
  - browser UI for upload, document list, chat, source chunks

- [ ] **Step 1: FastAPI에서 UI 파일을 서빙한다**

Modify `server.py`. 기존 router include는 유지하고 import와 route만 추가한다.

```python
from contextlib import asynccontextmanager
from pathlib import Path
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from routers import chat
from routers import chatbots
from routers import rags


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    yield


app = FastAPI(lifespan=lifespan)

app.include_router(chat.router)
app.include_router(chatbots.router)
app.include_router(rags.router)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    return {"chat_url": os.getenv("CHAT_BASE_URL")}


@app.get("/demo/rag")
def rag_demo():
    return FileResponse(static_dir / "rag-demo.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
```

- [ ] **Step 2: 정적 UI를 만든다**

Create `static/rag-demo.html`.

```html
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RAG Demo</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Arial, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
      background: #f6f7f9;
      color: #1f2933;
    }
    body {
      margin: 0;
      padding: 24px;
    }
    main {
      max-width: 1080px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 340px 1fr;
      gap: 20px;
    }
    section {
      background: #ffffff;
      border: 1px solid #d9dee7;
      border-radius: 8px;
      padding: 16px;
    }
    h1 {
      max-width: 1080px;
      margin: 0 auto 18px;
      font-size: 24px;
    }
    h2 {
      margin: 0 0 12px;
      font-size: 16px;
    }
    label {
      display: block;
      margin: 12px 0 6px;
      font-size: 13px;
      font-weight: 700;
    }
    input, textarea, button {
      width: 100%;
      box-sizing: border-box;
      font: inherit;
    }
    input, textarea {
      border: 1px solid #b8c2d1;
      border-radius: 6px;
      padding: 10px;
      background: #ffffff;
    }
    textarea {
      min-height: 110px;
      resize: vertical;
    }
    button {
      margin-top: 12px;
      border: 0;
      border-radius: 6px;
      padding: 10px 12px;
      background: #215a9d;
      color: #ffffff;
      cursor: pointer;
      font-weight: 700;
    }
    button:disabled {
      background: #9aa8ba;
      cursor: wait;
    }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      background: #f1f4f8;
      border: 1px solid #d9dee7;
      border-radius: 6px;
      padding: 12px;
      min-height: 80px;
    }
    .documents, .sources {
      display: grid;
      gap: 8px;
    }
    .item {
      border: 1px solid #d9dee7;
      border-radius: 6px;
      padding: 10px;
      background: #fbfcfe;
      font-size: 13px;
    }
    .muted {
      color: #66788a;
      font-size: 12px;
    }
    @media (max-width: 800px) {
      body {
        padding: 14px;
      }
      main {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <h1>RAG Demo</h1>
  <main>
    <section>
      <h2>문서 등록</h2>
      <form id="uploadForm">
        <label for="userUuid">사용자 ID</label>
        <input id="userUuid" name="user_uuid" value="demo-user" required>
        <label for="title">문서 제목</label>
        <input id="title" name="title" required>
        <label for="file">문서 파일</label>
        <input id="file" name="file" type="file" accept=".txt,.md,text/plain,text/markdown" required>
        <button id="uploadButton" type="submit">업로드</button>
      </form>
      <h2 style="margin-top:20px;">등록 문서</h2>
      <div id="documents" class="documents"></div>
    </section>
    <section>
      <h2>채팅</h2>
      <label for="question">질문</label>
      <textarea id="question" placeholder="등록한 문서 내용에 대해 질문하세요."></textarea>
      <button id="chatButton" type="button">질문 보내기</button>
      <h2 style="margin-top:20px;">답변</h2>
      <pre id="answer"></pre>
      <h2>검색된 참고 문맥</h2>
      <div id="sources" class="sources"></div>
    </section>
  </main>
  <script>
    const userUuid = document.querySelector("#userUuid");
    const uploadForm = document.querySelector("#uploadForm");
    const uploadButton = document.querySelector("#uploadButton");
    const chatButton = document.querySelector("#chatButton");
    const documentsEl = document.querySelector("#documents");
    const answerEl = document.querySelector("#answer");
    const sourcesEl = document.querySelector("#sources");

    function showError(error) {
      answerEl.textContent = typeof error === "string" ? error : JSON.stringify(error, null, 2);
    }

    async function fetchJson(url, options) {
      const response = await fetch(url, options);
      const body = await response.json();
      if (!response.ok) {
        throw body.detail || body;
      }
      return body;
    }

    async function loadDocuments() {
      const body = await fetchJson(`/rags/documents?user_uuid=${encodeURIComponent(userUuid.value)}`);
      documentsEl.innerHTML = "";
      if (body.documents.length === 0) {
        documentsEl.innerHTML = `<div class="muted">등록된 문서가 없습니다.</div>`;
        return;
      }
      for (const doc of body.documents) {
        const item = document.createElement("div");
        item.className = "item";
        item.innerHTML = `<strong>${doc.title}</strong><div class="muted">${doc.filename || ""} · chunks=${doc.chunk_count}</div>`;
        documentsEl.appendChild(item);
      }
    }

    uploadForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      uploadButton.disabled = true;
      answerEl.textContent = "문서를 등록하는 중입니다.";
      try {
        const formData = new FormData(uploadForm);
        const body = await fetchJson("/rags/documents", { method: "POST", body: formData });
        answerEl.textContent = `등록 완료: ${body.document.title}, chunks=${body.document.chunk_count}`;
        await loadDocuments();
      } catch (error) {
        showError(error);
      } finally {
        uploadButton.disabled = false;
      }
    });

    chatButton.addEventListener("click", async () => {
      chatButton.disabled = true;
      answerEl.textContent = "답변을 생성하는 중입니다.";
      sourcesEl.innerHTML = "";
      try {
        const body = await fetchJson("/rags/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_uuid: userUuid.value,
            question: document.querySelector("#question").value
          })
        });
        answerEl.textContent = body.chat;
        for (const source of body.sources) {
          const item = document.createElement("div");
          item.className = "item";
          item.innerHTML = `<strong>${source.document_title}</strong><div class="muted">chunk=${source.chunk_index}, similarity=${Number(source.similarity).toFixed(3)}</div><div>${source.content}</div>`;
          sourcesEl.appendChild(item);
        }
      } catch (error) {
        showError(error);
      } finally {
        chatButton.disabled = false;
      }
    });

    userUuid.addEventListener("change", () => {
      loadDocuments().catch(showError);
    });

    loadDocuments().catch(showError);
  </script>
</body>
</html>
```

- [ ] **Step 3: 서버 문법 검사를 실행한다**

Run: `python -m py_compile server.py`

Expected: exit code `0`.

- [ ] **Step 4: 유닛 테스트 전체를 실행한다**

Run: `python -m unittest discover -s tests -v`

Expected: all tests PASS.

- [ ] **Step 5: 커밋한다**

```bash
git add server.py static/rag-demo.html
git commit -m "feat: add rag demo ui"
```

---

### Task 6: 통합 실행과 수동 검증

**Files:**
- No source file changes expected

**Interfaces:**
- Consumes:
  - `docker-compose.yml`
  - `docker/postgres/init/001_rag.sql`
  - `/demo/rag`
  - `/rags/documents`
  - `/rags/chat`

- [ ] **Step 1: 모든 Python 유닛 테스트를 실행한다**

Run: `python -m unittest discover -s tests -v`

Expected: all tests PASS.

- [ ] **Step 2: 주요 Python 파일 문법 검사를 실행한다**

Run: `python -m py_compile server.py routers/rags.py entity/rag.py util/rag_text.py util/rag_embeddings.py util/rag_prompt.py util/rag_llm.py db/rag.py`

Expected: exit code `0`.

- [ ] **Step 3: Docker Compose 설정을 검증한다**

Run: `docker compose config`

Expected: exit code `0`.

- [ ] **Step 4: 로컬 DB와 FastAPI를 실행한다**

Run: `docker compose up -d rag-postgres fastapi-app`

Expected: `rag_postgres` and `ai_server` containers are running.

- [ ] **Step 5: pgvector extension을 확인한다**

Run: `docker exec rag_postgres psql -U rag_demo -d rag_demo -c "SELECT extname FROM pg_extension WHERE extname = 'vector';"`

Expected: output includes `vector`.

- [ ] **Step 6: 사용자가 OpenAI API key를 입력한다**

Set `.env`:

```env
OPENAI_API_KEY=사용자_키
```

Then restart FastAPI:

Run: `docker compose restart fastapi-app`

Expected: `ai_server` restarts without error.

- [ ] **Step 7: 브라우저에서 수동 검증한다**

Open: `http://127.0.0.1:8000/demo/rag`

Upload a `.txt` file with this content:

```text
RAG 데모의 비밀 코드명은 blue-river-1536입니다.
점검 시간은 매주 수요일 02시입니다.
```

Ask:

```text
RAG 데모의 비밀 코드명이 뭐야?
```

Expected:
- answer includes `blue-river-1536`
- sources area includes the uploaded document chunk

- [ ] **Step 8: 문맥 밖 질문을 검증한다**

Ask:

```text
이 문서에 결제 정책이 있어?
```

Expected:
- answer says the retrieved context does not contain that information, or equivalent Korean wording
- sources still display the closest retrieved chunks

- [ ] **Step 9: 최종 상태를 확인한다**

Run: `git status --short`

Expected:
- only user-owned unrelated files may remain modified
- no implementation files from this plan remain unstaged after the final commit

---

## Self-Review

- Spec coverage:
  - 로컬 pgvector DB: Task 1, Task 6
  - OpenAI `text-embedding-3-small`: Task 1, Task 2
  - `vector(1536)`: Task 1, Task 2
  - 문서 등록: Task 2, Task 3, Task 4
  - 청크 검색: Task 3, Task 4
  - RAG 채팅: Task 2, Task 4
  - 최소 UI: Task 5
  - 오류 처리: Task 2, Task 4
  - 수동 검증: Task 6
- Placeholder scan:
  - 금지된 placeholder 표현, 불완전한 파일 경로, 정의되지 않은 함수 이름을 제거했다.
- Type consistency:
  - `chunks` passed to `insert_document` use `{"content": str, "embedding": list[float]}`.
  - `chunks` returned by `search_chunks` contain keys consumed by `build_rag_messages` and the UI: `document_title`, `chunk_index`, `content`, `similarity`.
  - `RagSearchRequest.query` is used for `/rags/search`, and `RagChatRequest.question` is used for `/rags/chat`.
