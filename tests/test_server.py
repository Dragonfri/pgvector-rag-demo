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

    def test_api_lifespan_does_not_start_kordoc(self):
        async def exercise():
            with patch("rag_pipeline.adapters.kordoc.runtime.build_kordoc_loader_from_environment") as build:
                async with lifespan(FastAPI()):
                    pass
                build.assert_not_called()
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
