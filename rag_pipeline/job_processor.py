"""Connect durable jobs to the existing modular ingestion and search adapters."""
import uuid

from db import rag as rag_db
from rag_pipeline.adapters.existing import (
    ExistingDocumentChunker, LocalAssetRepository, OpenAIEmbedder, PgvectorDocumentRepository,
)
from rag_pipeline.adapters.faq import FaqColumnMapping, FaqDocumentLoader, FaqDocumentChunker, parse_faq_csv
from rag_pipeline.core.ingestion import IngestionPipeline
from rag_pipeline.core.models import (
    ChunkingOptions, IngestionRequest, IngestionResult, ProcessingReport, SourceDocument,
)
from rag_pipeline.jobs import JobFiles
from util.rag_assets import get_rag_asset_root


class FencedAssets(LocalAssetRepository):
    def __init__(self, jobs, job):
        self.jobs, self.job = jobs, job

    def save(self, document_id, assets):
        with self.jobs.guard(self.job):
            # A killed attempt can leave files before its DB transaction commits.
            # The input/document UUID is immutable; only its current lease may replace them.
            if (get_rag_asset_root() / document_id).exists():
                super().delete(document_id)
            super().save(document_id, assets)

    def delete(self, document_id):
        with self.jobs.guard(self.job):
            super().delete(document_id)


class JobProcessor:
    def __init__(self, jobs, loader, index, *, files=None, embedder=None):
        self.jobs, self.loader, self.index = jobs, loader, index
        self.files = files or JobFiles()
        self.embedder = embedder or OpenAIEmbedder()

    def _ingest(self, job, request, *, faq=False):
        with self.jobs.guard(job):
            existing = rag_db.get_document_preview(request.scope_id, request.document_id)
        if existing is not None:
            result = IngestionResult(existing, ProcessingReport())
        else:
            def write_guard(cursor):
                self.jobs.guard_cursor(cursor, job)
                return lambda: self.jobs.renew_locked(cursor, job)

            pipeline = IngestionPipeline(
                FaqDocumentLoader() if faq else self.loader,
                FaqDocumentChunker() if faq else ExistingDocumentChunker(),
                self.embedder, FencedAssets(self.jobs, job),
                PgvectorDocumentRepository(write_guard=write_guard),
            )
            result = pipeline.ingest(request)
        # Fence each bounded bulk separately and renew at its boundary. Holding
        # one row lock across a whole large document would starve heartbeats.
        self.index.index_document(request.document_id, request.scope_id,
                                  guard=lambda: self.jobs.guard(job))
        return result

    def __call__(self, job):
        payload = job['payload']
        raw = self.files.read(job['job_id'])
        options = ChunkingOptions(payload['chunk_size'], payload['sentence_overlap'])
        if payload['kind'] == 'csv':
            return self._csv(job, payload, raw, options)
        source = SourceDocument(payload['source_type'], payload['filename'], payload['title'],
                                payload['filename'], payload['content_type'], raw)
        result = self._ingest(job, IngestionRequest(job['document_id'], job['user_uuid'], source, options))
        return {'document': dict(result.document), 'processing': result.processing.to_dict()}

    def _csv(self, job, payload, raw, options):
        parsed = parse_faq_csv(raw, payload['filename'], payload['title'], FaqColumnMapping(**payload['faq_mapping']))
        failures = [{'row_number': f.row_number, 'reason': f.reason} for f in parsed.failures]
        documents = []
        for row in parsed.rows:
            document_id = str(uuid.uuid5(uuid.UUID(job['document_id']), str(row.row_number)))
            source = SourceDocument('faq', row.source_id, row.title, payload['filename'],
                                    payload['content_type'], row.content.encode(), row.metadata)
            try:
                self._ingest(job, IngestionRequest(document_id, job['user_uuid'], source, options), faq=True)
            except ValueError:
                failures.append({'row_number': row.row_number, 'reason': '행 저장에 실패했습니다.'})
                continue
            documents.append({'document_id': document_id, 'source_id': row.source_id, 'row_number': row.row_number})
        if not documents:
            raise ValueError('No valid FAQ rows')
        return {'import': {'filename': payload['filename'], 'total_rows': parsed.total_rows,
                           'succeeded': len(documents), 'failed': len(failures),
                           'documents': documents, 'failures': sorted(failures, key=lambda f: f['row_number'])}}
