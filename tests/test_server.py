import asyncio
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI

from server import app, lifespan, main


class ServerTest(unittest.TestCase):
    def test_server_registers_only_rag_application_routes(self):
        paths = {route.path for route in app.routes}

        self.assertIn("/", paths)
        self.assertIn("/demo/rag", paths)
        self.assertIn("/rags/documents", paths)
        self.assertIn("/rags/search", paths)
        self.assertIn("/rags/chat", paths)

    def test_server_does_not_register_legacy_chat_routes(self):
        paths = {route.path for route in app.routes}

        self.assertNotIn("/chat", paths)
        self.assertNotIn("/chatbots", paths)

    def test_main_starts_uvicorn_on_loopback(self):
        with patch("uvicorn.run") as run:
            main()

        run.assert_called_once_with(app, host="127.0.0.1", port=8000)

    def test_lifespan_builds_one_shared_pipeline_and_closes_worker(self):
        test_app = FastAPI()
        process = MagicMock()
        pipeline = MagicMock()

        async def exercise():
            with (
                patch(
                    "server.build_kordoc_loader_from_environment",
                    return_value=(process, MagicMock()),
                ) as build_loader,
                patch(
                    "server.build_existing_ingestion_pipeline",
                    return_value=pipeline,
                ) as build,
                patch.dict(
                    "os.environ",
                    {
                        "RAG_KORDOC_NODE": "node-test",
                        "RAG_KORDOC_SCRIPT": "worker.js",
                    },
                    clear=True,
                ),
            ):
                async with lifespan(test_app):
                    self.assertIs(test_app.state.ingestion_pipeline, pipeline)
                    self.assertIs(test_app.state.kordoc_process, process)
                build_loader.assert_called_once_with()
                build.assert_called_once()

        asyncio.run(exercise())
        process.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
