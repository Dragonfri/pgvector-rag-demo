CREATE TABLE IF NOT EXISTS rag_jobs (
    job_id uuid PRIMARY KEY,
    document_id uuid NOT NULL UNIQUE,
    user_uuid text NOT NULL,
    payload jsonb NOT NULL,
    status text NOT NULL DEFAULT 'waiting'
      CHECK (status IN ('waiting','processing','completed','partially_completed','failed')),
    attempts integer NOT NULL DEFAULT 0,
    token uuid,
    worker_id text,
    lease_expires_at timestamptz,
    available_at timestamptz NOT NULL DEFAULT now(),
    result jsonb,
    error_code text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_ready ON rag_jobs (available_at, created_at)
  WHERE status IN ('waiting','processing');
CREATE INDEX IF NOT EXISTS idx_rag_jobs_scope ON rag_jobs (user_uuid, created_at DESC);
