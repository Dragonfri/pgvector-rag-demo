import json
import os
import uuid
from typing import Any

from util.rag_chunks import sanitize_rag_text


EMBEDDING_DIMENSION = 1536
DOCUMENT_STATUSES = {
    "pending",
    "processing",
    "completed",
    "partially_completed",
    "failed",
}


def get_rag_db_connection():
    try:
        import psycopg2
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "psycopg2 is required to open the RAG database connection. Install psycopg2 before using db.rag."
        ) from exc
    password = os.getenv("RAG_DB_PASSWORD", "")
    if not password.strip():
        raise RuntimeError("RAG_DB_PASSWORD must be set before connecting to the RAG database.")
    return psycopg2.connect(
        user=os.getenv("RAG_DB_USER", "rag_demo"),
        password=password,
        host=os.getenv("RAG_DB_HOST", "127.0.0.1"),
        port=os.getenv("RAG_DB_PORT", "5432"),
        database=os.getenv("RAG_DB_NAME", "rag_demo"),
        connect_timeout=5,
    )


def vector_to_pgvector_literal(embedding: list[float]) -> str:
    if not embedding:
        raise ValueError("embedding must not be empty.")
    values = ",".join(format(float(value), ".10g") for value in embedding)
    return f"[{values}]"


def _validate_embedding_dimension(
    embedding: list[float],
    *,
    expected_dim: int = EMBEDDING_DIMENSION,
    field_name: str = "embedding",
) -> None:
    if len(embedding) != expected_dim:
        raise ValueError(f"{field_name} must have exactly {expected_dim} values, got {len(embedding)}.")


def _rows_to_dicts(cursor, rows) -> list[dict[str, Any]]:
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in rows]


def _sanitize_chunk_text_fields(chunk: dict[str, Any]) -> dict[str, Any]:
    sanitized = dict(chunk)
    for field_name in ("content", "embedding_text"):
        value = sanitized.get(field_name)
        if isinstance(value, str):
            sanitized[field_name] = sanitize_rag_text(value)
    return sanitized


def insert_document(
    user_uuid: str,
    title: str,
    filename: str | None,
    content_type: str | None,
    converted_markdown: str,
    chunks: list[dict],
    document_id: str | None = None,
    *,
    source_type: str = "legacy",
    source_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    version: int = 1,
    status: str = "completed",
    write_guard=None,
) -> dict:
    document_id = document_id or str(uuid.uuid4())
    if source_id is None:
        source_id = document_id
    if not isinstance(source_type, str) or not source_type.strip():
        raise ValueError("source_type must not be empty.")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("source_id must not be empty.")
    if isinstance(version, bool) or not isinstance(version, int) or version <= 0:
        raise ValueError("version must be a positive integer.")
    if status not in DOCUMENT_STATUSES:
        raise ValueError(f"unsupported document status: {status}")
    document_metadata = json.dumps(
        metadata or {},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    for chunk in chunks:
        _validate_embedding_dimension(chunk["embedding"], field_name="chunk embedding")
    conn = None
    cursor = None
    try:
        conn = get_rag_db_connection()
        cursor = conn.cursor()
        renew_write_lease = write_guard(cursor) if write_guard is not None else None
        cursor.execute(
            """
            INSERT INTO rag_documents (
                id, user_uuid, collection_id, source_type, source_id,
                title, filename, content_type, converted_markdown,
                metadata, version, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
            """,
            (
                document_id,
                user_uuid,
                user_uuid,
                source_type,
                source_id,
                title,
                filename,
                content_type,
                converted_markdown,
                document_metadata,
                version,
                status,
            ),
        )
        for index, chunk in enumerate(chunks):
            content = sanitize_rag_text(str(chunk["content"]))
            embedding_text = chunk.get("embedding_text", content)
            if isinstance(embedding_text, str):
                embedding_text = sanitize_rag_text(embedding_text)
            cursor.execute(
                """
                INSERT INTO rag_chunks (
                    id, document_id, chunk_index, content, embedding_text, chunk_type,
                    page, image_index, asset_filename, metadata, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                """,
                (
                    str(uuid.uuid4()),
                    document_id,
                    index,
                    content,
                    embedding_text,
                    chunk.get("chunk_type", "text"),
                    chunk.get("page"),
                    chunk.get("image_index"),
                    chunk.get("asset_filename"),
                    json.dumps(
                        chunk.get("metadata") or {},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    vector_to_pgvector_literal(chunk["embedding"]),
                ),
            )
        if renew_write_lease is not None:
            renew_write_lease()
        conn.commit()
        return {
            "document_id": document_id,
            "user_uuid": user_uuid,
            "title": title,
            "filename": filename,
            "content_type": content_type,
            "chunk_count": len(chunks),
            "collection_id": user_uuid,
            "source_type": source_type,
            "source_id": source_id,
            "version": version,
            "status": status,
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


def get_index_chunks(document_id: str, scope_id: str) -> list[dict]:
    """Read authoritative stored chunks for retry-safe indexing/backfill."""
    conn = get_rag_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute('''SELECT d.id::text AS document_id,d.collection_id AS scope_id,
                d.title AS document_title,d.source_type,d.source_id,d.metadata AS document_metadata,
                d.version,c.chunk_index,c.content,c.embedding_text,c.chunk_type,c.page,
                c.image_index,c.asset_filename,c.metadata AS chunk_metadata,c.embedding::text AS embedding
                FROM rag_documents d JOIN rag_chunks c ON c.document_id=d.id
                WHERE d.id=%s::uuid AND d.collection_id=%s AND d.status='completed'
                ORDER BY c.chunk_index''', (document_id, scope_id))
            rows = _rows_to_dicts(cursor, cursor.fetchall())
        for row in rows:
            row['embedding'] = json.loads(row['embedding'])
            for field in ('content', 'embedding_text'):
                if isinstance(row.get(field), str):
                    row[field] = sanitize_rag_text(row[field])
        return rows
    finally:
        conn.close()


def index_document_ids(scope_id=None):
    conn = get_rag_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute('''SELECT id::text,collection_id FROM rag_documents
                WHERE status='completed' AND (%s IS NULL OR collection_id=%s)
                ORDER BY created_at''', (scope_id, scope_id))
            return cursor.fetchall()
    finally:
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
                       d.collection_id,
                       d.source_type,
                       d.source_id,
                       d.title,
                       d.filename,
                       d.content_type,
                       d.metadata AS document_metadata,
                       d.version,
                       d.status,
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
                       d.collection_id,
                       d.source_type,
                       d.source_id,
                       d.title,
                       d.filename,
                       d.content_type,
                       d.metadata AS document_metadata,
                       d.version,
                       d.status,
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


def build_document_preview_query() -> str:
    return """
        SELECT d.id::text AS document_id,
               d.user_uuid,
               d.collection_id,
               d.source_type,
               d.source_id,
               d.title,
               d.filename,
               d.content_type,
               d.metadata AS document_metadata,
               d.version,
               d.status,
               d.created_at,
               d.converted_markdown,
               COUNT(c.id)::int AS chunk_count
        FROM rag_documents d
        LEFT JOIN rag_chunks c ON c.document_id = d.id
        WHERE d.id = %s
          AND d.user_uuid = %s
        GROUP BY d.id
    """


def get_document_preview(user_uuid: str, document_id: str) -> dict | None:
    conn = None
    cursor = None
    try:
        conn = get_rag_db_connection()
        cursor = conn.cursor()
        cursor.execute(build_document_preview_query(), (document_id, user_uuid))
        rows = cursor.fetchall()
        if not rows:
            return None
        return _rows_to_dicts(cursor, rows)[0]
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
               d.source_type,
               d.source_id,
               d.metadata AS document_metadata,
               d.version,
               c.chunk_index,
               c.content,
               c.embedding_text,
               c.chunk_type,
               c.page,
               c.image_index,
               c.asset_filename,
               c.metadata AS chunk_metadata,
               1 - (c.embedding <=> %s::vector) AS similarity
        FROM rag_chunks c
        JOIN rag_documents d ON d.id = c.document_id
        WHERE d.collection_id = %s
          AND d.status = 'completed'
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """


def search_chunks(user_uuid: str, query_embedding: list[float], top_k: int) -> list[dict]:
    _validate_embedding_dimension(query_embedding, field_name="query embedding")
    query_vector = vector_to_pgvector_literal(query_embedding)
    conn = None
    cursor = None
    try:
        conn = get_rag_db_connection()
        cursor = conn.cursor()
        cursor.execute(build_search_chunks_query(), (query_vector, user_uuid, query_vector, top_k))
        return [
            _sanitize_chunk_text_fields(chunk)
            for chunk in _rows_to_dicts(cursor, cursor.fetchall())
        ]
    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()
