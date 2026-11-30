"""One document job at a time per process; idle polling and renewable leases."""
import logging
import math
import os
import signal
import threading
import uuid

from db.jobs import JobStore, LostLease
from rag_pipeline.adapters.kordoc.errors import KordocDocumentError

log = logging.getLogger(__name__)


class Worker:
    def __init__(self, jobs, process, *, worker_id=None, poll_seconds=1,
                 lease_seconds=120, max_retries=3):
        if any(not math.isfinite(v) or v <= 0 for v in (poll_seconds, lease_seconds)):
            raise ValueError('Polling and lease intervals must be finite and positive')
        if max_retries < 0:
            raise ValueError('max_retries must be nonnegative')
        self.jobs, self.process = jobs, process
        self.worker_id = worker_id or f'worker-{uuid.uuid4()}'
        self.poll_seconds, self.lease_seconds = poll_seconds, lease_seconds
        self.max_retries = max_retries
        self.stop_event = threading.Event()

    def _heartbeat(self, job, stop):
        while not stop.wait(max(0.01, self.lease_seconds / 3)):
            try:
                if not self.jobs.renew(job, self.lease_seconds):
                    return
            except Exception as exc:
                log.warning('Lease renewal failed: %s', type(exc).__name__)

    def run_once(self):
        job = self.jobs.claim(self.worker_id, self.lease_seconds, self.max_retries + 1)
        if job is None:
            return False
        stop = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(job, stop), daemon=True)
        heartbeat.start()
        try:
            result = self.process(job)
            self.jobs.finish(job, result)
        except LostLease:
            log.warning('Job ownership lost; old worker will not publish completion')
        except (KordocDocumentError, ValueError) as exc:
            self._fail_if_owned(job, getattr(exc, 'code', 'INVALID_DOCUMENT'))
        except Exception as exc:
            log.warning('Job processing failed: %s', type(exc).__name__)
            try:
                if job['attempts'] <= self.max_retries:
                    self.jobs.retry(job, min(60, 2 ** min(job['attempts'], 6)))
                else:
                    self.jobs.fail(job, 'PROCESSING_FAILED')
            except LostLease:
                pass
        finally:
            stop.set()
            heartbeat.join(timeout=2)
        return True

    def _fail_if_owned(self, job, code):
        try:
            self.jobs.fail(job, code)
        except LostLease:
            pass

    def run_forever(self):
        while not self.stop_event.is_set():
            try:
                handled = self.run_once()
            except Exception as exc:
                log.warning('Job queue unavailable: %s', type(exc).__name__)
                handled = False
            if not handled:
                self.stop_event.wait(self.poll_seconds)

    def stop(self, *_):
        self.stop_event.set()


def main():
    from dotenv import load_dotenv
    from rag_pipeline.job_processor import JobProcessor
    from rag_pipeline.adapters.kordoc.runtime import build_kordoc_loader_from_environment
    from rag_pipeline.adapters.opensearch import build_opensearch_index
    load_dotenv()
    index = build_opensearch_index()
    index.ensure_index()
    process, loader = build_kordoc_loader_from_environment()
    jobs = JobStore()
    try:
        worker = Worker(jobs, JobProcessor(jobs, loader, index),
                        poll_seconds=float(os.getenv('RAG_WORKER_POLL_SECONDS', '1')),
                        lease_seconds=float(os.getenv('RAG_LEASE_SECONDS', '120')),
                        max_retries=int(os.getenv('RAG_JOB_MAX_RETRIES', '3')))
        signal.signal(signal.SIGINT, worker.stop)
        signal.signal(signal.SIGTERM, worker.stop)
        worker.run_forever()
    finally:
        process.close()


if __name__ == '__main__':
    main()
