"""Shared upload storage. Paths are generated UUIDs, never user filenames."""
import os
from pathlib import Path
import uuid


class JobFiles:
    def __init__(self, root: Path | None = None):
        self.root = (root or Path(os.getenv('RAG_JOB_DIR', 'data/rag-jobs'))).resolve()

    def path(self, job_id: str) -> Path:
        return self.root / (str(uuid.UUID(job_id)) + '.bin')

    def save(self, job_id: str, content: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path(job_id).open('xb') as stream:
            stream.write(content)

    def read(self, job_id: str) -> bytes:
        return self.path(job_id).read_bytes()

    def delete(self, job_id: str) -> None:
        self.path(job_id).unlink(missing_ok=True)
