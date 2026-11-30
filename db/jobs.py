"""PostgreSQL queue with atomic claims and fencing for durable side effects."""
from contextlib import contextmanager
import json
import uuid

from db.rag import get_rag_db_connection, _rows_to_dicts


class LostLease(RuntimeError):
    pass


@contextmanager
def transaction():
    connection = get_rag_db_connection()
    try:
        with connection:
            with connection.cursor() as cursor:
                yield cursor
    finally:
        connection.close()


class JobStore:
    def create(self, job_id, document_id, user_uuid, payload):
        with transaction() as cursor:
            cursor.execute('''INSERT INTO rag_jobs (job_id,document_id,user_uuid,payload)
                              VALUES (%s,%s,%s,%s::jsonb)''',
                           (job_id, document_id, user_uuid, json.dumps(payload)))

    def get(self, job_id, user_uuid):
        with transaction() as cursor:
            cursor.execute('''SELECT job_id::text,document_id::text,user_uuid,status,attempts,
                result,error_code,created_at,updated_at FROM rag_jobs
                WHERE job_id=%s::uuid AND user_uuid=%s''', (job_id, user_uuid))
            rows = cursor.fetchall()
            return _rows_to_dicts(cursor, rows)[0] if rows else None

    def list(self, user_uuid):
        with transaction() as cursor:
            cursor.execute('''SELECT job_id::text,document_id::text,status,attempts,
                payload->>'title' AS title,error_code,created_at,updated_at
                FROM rag_jobs WHERE user_uuid=%s ORDER BY created_at DESC LIMIT 100''', (user_uuid,))
            return _rows_to_dicts(cursor, cursor.fetchall())

    def claim(self, worker_id, lease_seconds, max_attempts=4):
        token = str(uuid.uuid4())
        with transaction() as cursor:
            cursor.execute('''WITH exhausted AS (
                SELECT job_id FROM rag_jobs WHERE attempts >= %s AND
                  ((status='processing' AND lease_expires_at<now()) OR
                   (status='waiting' AND available_at<=now()))
                ORDER BY available_at,created_at FOR UPDATE SKIP LOCKED LIMIT 200
            ) UPDATE rag_jobs j SET status='failed',error_code='RETRY_EXHAUSTED',
                token=NULL,worker_id=NULL,lease_expires_at=NULL,updated_at=now()
                FROM exhausted e WHERE j.job_id=e.job_id''', (max_attempts,))
            cursor.execute('''WITH candidate AS (
                SELECT job_id FROM rag_jobs WHERE attempts < %s AND
                  ((status='waiting' AND available_at<=now()) OR
                   (status='processing' AND lease_expires_at<now()))
                ORDER BY available_at,created_at FOR UPDATE SKIP LOCKED LIMIT 1
            ) UPDATE rag_jobs j SET status='processing',attempts=attempts+1,token=%s,
                worker_id=%s,lease_expires_at=clock_timestamp()+(%s*interval '1 second'),updated_at=now()
              FROM candidate c WHERE j.job_id=c.job_id
              RETURNING j.job_id::text,j.document_id::text,j.user_uuid,j.payload,
                        j.attempts,j.token::text''',
                           (max_attempts, token, worker_id, lease_seconds))
            rows = cursor.fetchall()
            if not rows:
                return None
            job = _rows_to_dicts(cursor, rows)[0]
            job['lease_seconds'] = lease_seconds
            return job

    def guard_cursor(self, cursor, job):
        cursor.execute('''SELECT job_id FROM rag_jobs WHERE job_id=%s AND token=%s
            AND status='processing' AND lease_expires_at>clock_timestamp() FOR UPDATE''',
                       (job['job_id'], job['token']))
        if cursor.fetchone() is None:
            raise LostLease('Job lease is no longer owned by this worker')

    @contextmanager
    def guard(self, job):
        with transaction() as cursor:
            self.guard_cursor(cursor, job)
            yield cursor
            # We retained the fencing row lock throughout the critical section.
            # Refresh from wall-clock time before releasing it, even if the old
            # deadline elapsed while heartbeat renewal waited on that lock.
            self.renew_locked(cursor, job)

    def renew_locked(self, cursor, job):
        cursor.execute('''UPDATE rag_jobs SET lease_expires_at=clock_timestamp()+(%s*interval '1 second')
            WHERE job_id=%s AND token=%s AND status='processing' ''',
                       (job.get('lease_seconds', 120), job['job_id'], job['token']))

    def renew(self, job, lease_seconds):
        with transaction() as cursor:
            cursor.execute('''UPDATE rag_jobs SET lease_expires_at=clock_timestamp()+(%s*interval '1 second'),
                updated_at=now() WHERE job_id=%s AND token=%s AND status='processing'
                AND lease_expires_at>clock_timestamp()''', (lease_seconds, job['job_id'], job['token']))
            return cursor.rowcount == 1

    def finish(self, job, result):
        status = 'partially_completed' if result.get('import', {}).get('failed') else 'completed'
        with self.guard(job) as cursor:
            cursor.execute('''UPDATE rag_jobs SET status=%s,result=%s::jsonb,error_code=NULL,
                token=NULL,worker_id=NULL,lease_expires_at=NULL,updated_at=now() WHERE job_id=%s''',
                           (status, json.dumps(result, default=str), job['job_id']))

    def fail(self, job, code):
        with self.guard(job) as cursor:
            cursor.execute('''UPDATE rag_jobs SET status='failed',error_code=%s,
                token=NULL,worker_id=NULL,lease_expires_at=NULL,updated_at=now() WHERE job_id=%s''',
                           (code, job['job_id']))

    def retry(self, job, delay):
        with self.guard(job) as cursor:
            cursor.execute('''UPDATE rag_jobs SET status='waiting',error_code='PROCESSING_RETRY',
                token=NULL,worker_id=NULL,lease_expires_at=NULL,
                available_at=now()+(%s*interval '1 second'),updated_at=now() WHERE job_id=%s''',
                           (delay, job['job_id']))
