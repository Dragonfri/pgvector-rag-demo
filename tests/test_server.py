import unittest

from server import app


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


if __name__ == "__main__":
    unittest.main()
