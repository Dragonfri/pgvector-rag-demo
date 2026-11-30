ALTER TABLE rag_documents
    ADD COLUMN IF NOT EXISTS collection_id text,
    ADD COLUMN IF NOT EXISTS source_type text,
    ADD COLUMN IF NOT EXISTS source_id text,
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS version integer NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'completed',
    ADD COLUMN IF NOT EXISTS updated_at timestamptz;

UPDATE rag_documents
SET collection_id = COALESCE(collection_id, user_uuid),
    source_type = COALESCE(source_type, 'legacy'),
    source_id = COALESCE(source_id, id::text),
    updated_at = COALESCE(updated_at, created_at);

ALTER TABLE rag_documents
    ALTER COLUMN collection_id SET NOT NULL,
    ALTER COLUMN source_type SET NOT NULL,
    ALTER COLUMN source_id SET NOT NULL,
    ALTER COLUMN updated_at SET DEFAULT now(),
    ALTER COLUMN updated_at SET NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'rag_documents_version_positive'
          AND conrelid = 'rag_documents'::regclass
    ) THEN
        ALTER TABLE rag_documents
            ADD CONSTRAINT rag_documents_version_positive CHECK (version > 0);
    END IF;
END
$$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'rag_documents_status_allowed'
          AND conrelid = 'rag_documents'::regclass
    ) THEN
        ALTER TABLE rag_documents
            ADD CONSTRAINT rag_documents_status_allowed
            CHECK (status IN ('pending', 'processing', 'completed', 'partially_completed', 'failed'));
    END IF;
END
$$;

ALTER TABLE rag_chunks
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_rag_documents_collection_source
    ON rag_documents (collection_id, source_type, source_id, version DESC);

CREATE INDEX IF NOT EXISTS idx_rag_documents_collection_status_created_at
    ON rag_documents (collection_id, status, created_at DESC);
