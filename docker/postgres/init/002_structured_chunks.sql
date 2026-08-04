ALTER TABLE rag_chunks
    ADD COLUMN IF NOT EXISTS embedding_text text,
    ADD COLUMN IF NOT EXISTS chunk_type text NOT NULL DEFAULT 'text',
    ADD COLUMN IF NOT EXISTS page integer,
    ADD COLUMN IF NOT EXISTS image_index integer,
    ADD COLUMN IF NOT EXISTS asset_filename text;
