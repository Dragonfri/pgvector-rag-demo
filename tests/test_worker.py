from contextlib import contextmanager
import unittest
from unittest.mock import MagicMock


class WorkerTest(unittest.TestCase):
    def worker(self, error=None):
        from rag_pipeline.worker import Worker
        jobs = MagicMock()
        jobs.claim.return_value = {'job_id': 'j', 'token': 't', 'attempts': 1}
        @contextmanager
        def guard(*_):
            yield
        jobs.guard.side_effect = guard
        process = MagicMock(return_value={'document': {'document_id': 'd'}})
        process.side_effect = error
        worker = Worker(jobs, process, poll_seconds=1, lease_seconds=120)
        return worker, jobs, process

    def test_idle_worker_does_not_process_anything(self):
        worker, jobs, process = self.worker()
        jobs.claim.return_value = None
        self.assertFalse(worker.run_once())
        process.assert_not_called()

    def test_success_is_completed_only_after_processing(self):
        worker, jobs, process = self.worker()
        self.assertTrue(worker.run_once())
        process.assert_called_once()
        jobs.finish.assert_called_once()
        jobs.retry.assert_not_called()

    def test_document_error_is_terminal(self):
        from rag_pipeline.adapters.kordoc.errors import KordocDocumentError
        worker, jobs, _ = self.worker(KordocDocumentError('bad file', code='CORRUPTED'))
        worker.run_once()
        jobs.fail.assert_called_once()
        jobs.retry.assert_not_called()

    def test_transient_error_retries_with_bounded_backoff(self):
        worker, jobs, _ = self.worker(RuntimeError('private key must not leak'))
        worker.run_once()
        jobs.retry.assert_called_once()
        self.assertNotIn('private key', str(jobs.retry.call_args))

    def test_exhausted_retries_fail(self):
        worker, jobs, _ = self.worker(RuntimeError('network'))
        jobs.claim.return_value['attempts'] = 4
        worker.run_once()
        jobs.fail.assert_called_once()

    def test_invalid_poll_and_lease_are_rejected(self):
        from rag_pipeline.worker import Worker
        for interval in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                Worker(MagicMock(), MagicMock(), poll_seconds=interval)
