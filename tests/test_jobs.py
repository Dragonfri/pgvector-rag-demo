from pathlib import Path
import tempfile
import unittest
import uuid


class JobFilesTest(unittest.TestCase):
    def test_round_trip_and_cleanup_use_generated_id(self):
        from rag_pipeline.jobs import JobFiles
        with tempfile.TemporaryDirectory() as folder:
            files = JobFiles(Path(folder))
            job_id = str(uuid.uuid4())
            files.save(job_id, b'original')
            self.assertEqual(files.read(job_id), b'original')
            files.delete(job_id)
            self.assertFalse((Path(folder) / (job_id + '.bin')).exists())

    def test_path_traversal_is_rejected(self):
        from rag_pipeline.jobs import JobFiles
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                JobFiles(Path(folder)).read('../secret')

    def test_existing_input_is_never_overwritten(self):
        from rag_pipeline.jobs import JobFiles
        with tempfile.TemporaryDirectory() as folder:
            files = JobFiles(Path(folder))
            job_id = str(uuid.uuid4())
            files.save(job_id, b'first')
            with self.assertRaises(FileExistsError):
                files.save(job_id, b'second')
            self.assertEqual(files.read(job_id), b'first')
