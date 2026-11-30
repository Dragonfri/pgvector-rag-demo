import sys
import threading
import unittest
from pathlib import Path

from rag_pipeline.adapters.kordoc.errors import KordocProcessError
from rag_pipeline.adapters.kordoc.process import KordocProcess


FAKE_WORKER = Path(__file__).parent / "fixtures" / "fake_kordoc_worker.py"


class KordocProcessTest(unittest.TestCase):
    def make_process(self, mode="success", timeout=1.0):
        return KordocProcess(
            [sys.executable, str(FAKE_WORKER), mode],
            expected_version="4.21.23",
            timeout_seconds=timeout,
        )

    def test_request_correlates_response_and_close_is_idempotent(self):
        process = self.make_process()
        try:
            response = process.request({"cmd": "parse", "file": "C:/input.pdf"})
            self.assertEqual(response["result"]["markdown"], "# parsed")
        finally:
            process.close()
            process.close()

    def test_startup_rejects_incompatible_handshake(self):
        for mode in ("wrong-version", "wrong-protocol", "missing-capability"):
            with self.subTest(mode=mode):
                with self.assertRaises(KordocProcessError) as caught:
                    self.make_process(mode)
                self.assertEqual(str(caught.exception), "Kordoc handshake is incompatible")

    def test_protocol_failures_are_sanitized(self):
        for mode in ("malformed", "wrong-id", "eof", "timeout"):
            with self.subTest(mode=mode):
                process = self.make_process(mode, timeout=0.05)
                try:
                    with self.assertRaisesRegex(
                        KordocProcessError,
                        "Kordoc process did not return a valid response",
                    ):
                        process.request({"cmd": "parse", "file": "C:/secret/input.pdf"})
                finally:
                    process.close()

    def test_short_request_timeout_does_not_shorten_startup_handshake(self):
        process = self.make_process("success", timeout=0.001)
        process.close()

    def test_externally_killed_process_is_discarded_and_next_request_restarts(self):
        process = self.make_process()
        try:
            first_child = process._process
            self.assertIsNotNone(first_child)
            first_child.kill()
            first_child.wait(timeout=1)

            with self.assertRaises(KordocProcessError):
                process.request({"cmd": "parse", "file": "C:/input.pdf"})

            response = process.request({"cmd": "parse", "file": "C:/input.pdf"})

            self.assertEqual(response["result"]["markdown"], "# parsed")
            self.assertIsNot(process._process, first_child)
        finally:
            process.close()

    def test_concurrent_requests_are_serialized_with_distinct_ids(self):
        process = self.make_process()
        responses = []

        def request():
            responses.append(process.request({"cmd": "parse", "file": "C:/input.pdf"}))

        try:
            threads = [threading.Thread(target=request) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)

            self.assertEqual(len(responses), 4)
            self.assertEqual(process._next_id, 5)
        finally:
            process.close()


if __name__ == "__main__":
    unittest.main()
