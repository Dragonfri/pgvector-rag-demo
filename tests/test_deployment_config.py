from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DeploymentConfigTest(unittest.TestCase):
    def test_compose_binds_services_to_loopback_and_requires_database_password(self):
        compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

        self.assertIn('"127.0.0.1:8000:8000"', compose)
        self.assertIn('"127.0.0.1:${RAG_DB_PORT:-15432}:5432"', compose)
        required_password = "${RAG_DB_PASSWORD:?RAG_DB_PASSWORD must be set and non-empty}"
        self.assertEqual(compose.count(required_password), 2)
        self.assertNotIn("rag_demo_password", compose)

    def test_example_and_docs_require_a_local_password_and_state_local_only_scope(self):
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        spec = (PROJECT_ROOT / "docs" / "rag-demo-spec.md").read_text(encoding="utf-8")

        self.assertIn("RAG_DB_PASSWORD=", env_example)
        self.assertNotIn("RAG_DB_PASSWORD=change-me", env_example)
        self.assertIn("강력한 로컬 DB 비밀번호", readme)
        self.assertIn("공개 네트워크에 노출", readme)
        self.assertIn("강력한 로컬 DB 비밀번호", spec)
        self.assertIn("공개 네트워크에 노출", spec)
        self.assertIn("첫 실행 전에", readme)
        self.assertIn("첫 실행 전에", spec)

    def test_docs_include_the_opt_in_postgresql_integration_test_command(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        spec = (PROJECT_ROOT / "docs" / "rag-demo-spec.md").read_text(encoding="utf-8")

        command = "RAG_RUN_INTEGRATION=1"
        self.assertIn(command, readme)
        self.assertIn(command, spec)


if __name__ == "__main__":
    unittest.main()
