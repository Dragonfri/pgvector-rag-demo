CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_documents (
    id uuid PRIMARY KEY,
    user_uuid text NOT NULL,
    collection_id text NOT NULL,
    source_type text NOT NULL DEFAULT 'legacy',
    source_id text NOT NULL,
    title text NOT NULL,
    filename text,
    content_type text,
    converted_markdown text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    version integer NOT NULL DEFAULT 1 CHECK (version > 0),
    status text NOT NULL DEFAULT 'completed'
        CHECK (status IN ('pending', 'processing', 'completed', 'partially_completed', 'failed')),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE rag_documents
    ADD COLUMN IF NOT EXISTS converted_markdown text;

CREATE TABLE IF NOT EXISTS rag_chunks (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    content text NOT NULL,
    embedding_text text,
    chunk_type text NOT NULL DEFAULT 'text',
    page integer,
    image_index integer,
    asset_filename text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(1536) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_rag_documents_user_uuid_created_at
    ON rag_documents (user_uuid, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rag_documents_collection_source
    ON rag_documents (collection_id, source_type, source_id, version DESC);

CREATE INDEX IF NOT EXISTS idx_rag_documents_collection_status_created_at
    ON rag_documents (collection_id, status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_document_id_chunk_index
    ON rag_chunks (document_id, chunk_index);

-- The demo uses exact cosine search while the corpus is small. For a sufficiently
-- large corpus, tune lists/probes for its size and uncomment this index definition.
-- CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_cosine
--     ON rag_chunks
--     USING ivfflat (embedding vector_cosine_ops)
--     WITH (lists = 100);
