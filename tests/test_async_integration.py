"""Opt-in isolated PostgreSQL/OpenSearch + actual Kordoc integration tests."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path
import tempfile
import time
import unittest
import uuid
from unittest.mock import MagicMock, patch


@unittest.skipUnless(os.getenv('RAG_RUN_ASYNC_INTEGRATION') == '1', 'set explicit isolated async integration settings')
class AsyncIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = {'RAG_DB_PORT': '26432', 'RAG_DB_NAME': 'rag_structured_integration',
                    'RAG_DB_USER': 'rag_structured_integration'}
        if any(os.getenv(key) != value for key, value in required.items()):
            raise RuntimeError('Async integration requires the dedicated test PostgreSQL')
        if os.getenv('RAG_DB_HOST') not in {'127.0.0.1', 'host.docker.internal'}:
            raise RuntimeError('Only the isolated local test host is permitted')
        if not os.getenv('RAG_OPENSEARCH_INDEX', '').startswith('rag-async-test-'):
            raise RuntimeError('Async integration requires a unique rag-async-test-* index')
        if ':29200' not in os.getenv('RAG_OPENSEARCH_URL', ''):
            raise RuntimeError('Async integration requires the dedicated OpenSearch test port')
        from rag_pipeline.adapters.kordoc.runtime import build_kordoc_loader_from_environment
        from rag_pipeline.adapters.opensearch import build_opensearch_index
        cls.index = build_opensearch_index()
        cls.index.ensure_index()
        cls.process, cls.loader = build_kordoc_loader_from_environment()

    @classmethod
    def tearDownClass(cls):
        cls.process.close()
        cls.index.client.request('DELETE', '/' + cls.index.index_name)

    def setUp(self):
        from db.jobs import JobStore
        self.jobs = JobStore()
        self.scope = 'async-test-' + uuid.uuid4().hex
        self.temporary = tempfile.TemporaryDirectory()
        self.environment = patch.dict(os.environ, {'RAG_JOB_DIR': self.temporary.name + '/jobs',
                                                   'RAG_ASSET_DIR': self.temporary.name + '/assets'})
        self.environment.start()

    def tearDown(self):
        from db.jobs import transaction
        with transaction() as cursor:
            cursor.execute('DELETE FROM rag_jobs WHERE user_uuid=%s', (self.scope,))
            cursor.execute('DELETE FROM rag_documents WHERE user_uuid=%s', (self.scope,))
        self.environment.stop()
        self.temporary.cleanup()

    def create(self, payload=None):
        job_id, doc_id = str(uuid.uuid4()), str(uuid.uuid4())
        self.jobs.create(job_id, doc_id, self.scope, payload or {})
        return job_id

    def test_parallel_workers_claim_each_job_once(self):
        ids = {self.create() for _ in range(12)}
        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(lambda i: self.jobs.claim(str(i), 120), range(12)))
        self.assertEqual({job['job_id'] for job in results}, ids)
        self.assertEqual(len(results), len(ids))
        self.assertIsNone(self.jobs.claim('idle', 120))

    def test_expired_lease_is_recovered_and_old_owner_cannot_write(self):
        from db.jobs import LostLease
        job_id = self.create()
        old = self.jobs.claim('old', 0.05)
        time.sleep(0.1)
        current = self.jobs.claim('new', 120)
        self.assertEqual(current['job_id'], job_id)
        self.assertNotEqual(old['token'], current['token'])
        self.assertFalse(self.jobs.renew(old, 120))
        with self.assertRaises(LostLease):
            self.jobs.finish(old, {'document': {}})
        self.jobs.finish(current, {'document': {'document_id': current['document_id']}})
        self.assertEqual(self.jobs.get(job_id, self.scope)['status'], 'completed')
        self.assertIsNone(self.jobs.get(job_id, 'other-user'))

    def test_expired_final_attempt_becomes_failed_instead_of_infinite_reclaim(self):
        job_id = self.create()
        self.jobs.claim('dead', 0.05, max_attempts=1)
        time.sleep(0.1)
        self.assertIsNone(self.jobs.claim('new', 120, max_attempts=1))
        self.assertEqual(self.jobs.get(job_id, self.scope)['error_code'], 'RETRY_EXHAUSTED')

    def test_long_fenced_publication_renews_lease_before_releasing_lock(self):
        self.create()
        job = self.jobs.claim('publisher', 0.05)
        with self.jobs.guard(job):
            time.sleep(0.1)
        # A slow bulk/asset operation may exceed the old lease while retaining
        # its fencing lock. Publishing must extend from fresh wall-clock time.
        self.jobs.finish(job, {'document': {'document_id': job['document_id']}})
        self.assertEqual(self.jobs.get(job['job_id'], self.scope)['status'], 'completed')

    def test_locked_expired_final_attempt_does_not_block_unrelated_claim(self):
        from db.jobs import transaction
        self.create()
        locked = self.jobs.claim('slow-final', 0.05, max_attempts=1)
        ready = self.create()
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            with transaction() as cursor:
                cursor.execute('SELECT job_id FROM rag_jobs WHERE job_id=%s FOR UPDATE',(locked['job_id'],))
                time.sleep(0.1)
                future = executor.submit(self.jobs.claim,'other-worker',120,1)
                claimed = future.result(timeout=1)
                self.assertEqual(claimed['job_id'],ready)
        finally:
            executor.shutdown(wait=True)

    def pdf(self):
        import fitz
        from PIL import Image
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(40,40,560,400),
            ('Orbital maintenance document. Worker and OpenSearch preserve this evidence.\n') * 12)
        image = BytesIO()
        Image.new('RGB',(90,90),'blue').save(image,format='PNG')
        page.insert_image(fitz.Rect(50,450,200,600),stream=image.getvalue())
        content=pdf.tobytes()
        pdf.close()
        return content

    def test_api_worker_kordoc_index_search_preview_and_assets(self):
        from fastapi.testclient import TestClient
        from server import app
        from rag_pipeline.job_processor import JobProcessor
        from rag_pipeline.worker import Worker
        vector=[1.0]+[0.0]*1535
        embedder=MagicMock()
        embedder.embed.return_value=vector
        processor=JobProcessor(self.jobs,self.loader,self.index,embedder=embedder)
        with patch('server.load_dotenv'), TestClient(app) as client:
            accepted=client.post('/rags/documents',data={'user_uuid':self.scope,'title':'Orbital manual'},
                files={'file':('manual.pdf',self.pdf(),'application/pdf')})
            self.assertEqual(accepted.status_code,202,accepted.text)
            job_id=accepted.json()['job']['job_id']
            self.assertEqual(self.jobs.get(job_id,self.scope)['status'],'waiting')
            self.assertTrue(Worker(self.jobs,processor).run_once())
            job=client.get(f'/rags/jobs/{job_id}',params={'user_uuid':self.scope}).json()['job']
            self.assertEqual(job['status'],'completed',job)
            document_id=job['result']['document']['document_id']
            with patch('rag_pipeline.adapters.existing.create_embedding',return_value=vector):
                response=client.post('/rags/search',json={'user_uuid':self.scope,'query':'Orbital maintenance','top_k':5})
            self.assertEqual(response.status_code,200,response.text)
            hits=response.json()['chunks']
            self.assertTrue(hits)
            self.assertTrue(all(hit['document_id']==document_id for hit in hits))
            self.assertEqual(self.index.retrieve('other-scope',vector,5,query='Orbital'),())
            preview=client.get(f'/rags/documents/{document_id}/preview',params={'user_uuid':self.scope})
            self.assertIn('Orbital',preview.json()['document']['converted_markdown'])
            figures=[hit for hit in hits if hit['chunk_type']=='figure']
            self.assertTrue(figures,hits)
            asset=client.get(f"/rags/documents/{document_id}/assets/{figures[0]['asset_filename']}")
            self.assertEqual(asset.status_code,200)
            self.assertEqual(client.get(f'/rags/jobs/{job_id}',params={'user_uuid':'other'}).status_code,404)

    def test_index_failure_retry_reuses_db_without_reembedding(self):
        from routers.rags import _enqueue_document
        from rag_pipeline.job_processor import JobProcessor
        from rag_pipeline.worker import Worker
        from rag_pipeline.adapters.opensearch import SearchUnavailable
        from db.jobs import transaction
        accepted=_enqueue_document(self.scope,'Retry PDF','retry.pdf','application/pdf',self.pdf(),1000,1)
        loader=MagicMock(wraps=self.loader)
        embedder=MagicMock()
        embedder.embed.return_value=[1.0]+[0.0]*1535
        index=MagicMock(wraps=self.index)
        index.index_document.side_effect=SearchUnavailable('unavailable')
        worker=Worker(self.jobs,JobProcessor(self.jobs,loader,index,embedder=embedder))
        worker.run_once()
        first_calls=embedder.embed.call_count
        self.assertGreater(first_calls,0)
        self.assertEqual(self.jobs.get(accepted['job_id'],self.scope)['status'],'waiting')
        with transaction() as cursor:
            cursor.execute('UPDATE rag_jobs SET available_at=now() WHERE job_id=%s',(accepted['job_id'],))
        index.index_document.side_effect=None
        worker.run_once()
        self.assertEqual(self.jobs.get(accepted['job_id'],self.scope)['status'],'completed')
        self.assertEqual(embedder.embed.call_count,first_calls)
        loader.load.assert_called_once()

    def test_csv_partial_success_has_stable_ids_and_searchable_rows(self):
        from routers.rags import _enqueue_document
        from rag_pipeline.job_processor import JobProcessor
        from rag_pipeline.worker import Worker
        vector=[1.0]+[0.0]*1535
        embedder=MagicMock()
        embedder.embed.return_value=vector
        accepted=_enqueue_document(self.scope,'FAQ','faq.csv','text/csv',b'question,answer\nWhere is Orion?,In the sky\nbad,\n',1000,1)
        worker=Worker(self.jobs,JobProcessor(self.jobs,self.loader,self.index,embedder=embedder))
        worker.run_once()
        job=self.jobs.get(accepted['job_id'],self.scope)
        self.assertEqual(job['status'],'partially_completed',job)
        summary=job['result']['import']
        self.assertEqual((summary['succeeded'],summary['failed']),(1,1))
        expected=str(uuid.uuid5(uuid.UUID(accepted['document_id']),'2'))
        self.assertEqual(summary['documents'][0]['document_id'],expected)
        hits=self.index.retrieve(self.scope,vector,5,query='Orion')
        self.assertEqual(hits[0]['document_id'],expected)
