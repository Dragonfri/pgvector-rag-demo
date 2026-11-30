import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag_pipeline.adapters.kordoc.runtime import build_kordoc_loader_from_environment


class KordocRuntimeTest(unittest.TestCase):
    def test_missing_runtime_reports_install_command_before_starting_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing=Path(temporary)/"missing-cli.js"
            with patch.dict(os.environ,{"RAG_KORDOC_SCRIPT":str(missing)},clear=False):
                with self.assertRaisesRegex(RuntimeError,"npm ci"):
                    build_kordoc_loader_from_environment()


if __name__=="__main__":
    unittest.main()
