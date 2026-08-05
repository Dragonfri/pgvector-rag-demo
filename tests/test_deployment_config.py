from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DeploymentConfigTest(unittest.TestCase):
    def test_rag_chunk_schema_defines_structured_metadata_columns(self):
        expected_columns = (
            "embedding_text text",
            "chunk_type text NOT NULL DEFAULT 'text'",
            "page integer",
            "image_index integer",
            "asset_filename text",
        )

        for sql_filename in ("001_rag.sql", "002_structured_chunks.sql"):
            with self.subTest(sql_filename=sql_filename):
                schema = (
                    PROJECT_ROOT / "docker" / "postgres" / "init" / sql_filename
                ).read_text(encoding="utf-8")
                for column in expected_columns:
                    self.assertIn(column, schema)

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

        for document in (readme, spec):
            for required_setting in (
                '$env:COMPOSE_DISABLE_ENV_FILE = "true"',
                '$env:RAG_INTEGRATION_PROJECT = "rag-structured-integration"',
                '$env:RAG_DB_HOST = "127.0.0.1"',
                '$env:RAG_DB_PORT = "26432"',
                '$env:RAG_DB_USER = "rag_structured_integration"',
                '$env:RAG_DB_NAME = "rag_structured_integration"',
                '$env:RAG_RUN_INTEGRATION = "1"',
            ):
                self.assertIn(required_setting, document)
            self.assertIn(
                "docker compose -p $env:RAG_INTEGRATION_PROJECT up -d --wait rag-postgres",
                document,
            )
            self.assertIn("15432", document)
            self.assertIn("실패", document)

    def test_docs_describe_structured_multimodal_retrieval_and_existing_db_migration(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        spec = (PROJECT_ROOT / "docs" / "rag-demo-spec.md").read_text(encoding="utf-8")

        migration_command = (
            "docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo "
            "-f /docker-entrypoint-initdb.d/002_structured_chunks.sql"
        )
        external_transmission_notice = {
            "README": "선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있습니다.",
            "spec": "선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있다.",
        }
        for document_name, document in (("README", readme), ("spec", spec)):
            with self.subTest(document=document_name):
                for text in (
                    "chunk_type",
                    "embedding_text",
                    "RAG_CHAT_ATTACH_IMAGES",
                    "RAG_CHAT_MAX_IMAGES",
                    "RAG_CHAT_MAX_IMAGE_SIDE",
                    "RAG_CHAT_ALLOW_CUSTOM_VISION",
                    migration_command,
                    "기존 문서는 다시 업로드",
                    "선택된 검색 그림만 LLM",
                    external_transmission_notice[document_name],
                ):
                    self.assertIn(text, document)

        self.assertIn("문장 단위 overlap", readme)
        self.assertIn("RAG_CHUNK_OVERLAP_SENTENCES", readme)
        self.assertIn("RAG_CHUNK_OVERLAP_SENTENCES", spec)
        self.assertNotIn("| `RAG_CHUNK_OVERLAP` |", spec)
        self.assertIn("이미지 URL이나 접근 토큰", readme)
        self.assertIn("sources", spec)
        self.assertIn("페이지와 이미지 메타데이터", spec)

    def test_example_includes_pdf_ocr_and_vision_defaults(self):
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

        expected_lines = {
            "RAG_OCR_ENABLED=true",
            "RAG_VISION_ENABLED=true",
            "RAG_VISION_MODEL=gpt-5.4-mini",
            "RAG_OCR_MIN_TEXT_CHARS=80",
            "RAG_OCR_RENDER_DPI=150",
            "RAG_OCR_MAX_PAGES=30",
            "RAG_VISION_MIN_IMAGE_SIDE=100",
            "RAG_VISION_MIN_IMAGE_AREA=40000",
            "RAG_VISION_MAX_IMAGE_SIDE=2048",
            "RAG_VISION_MAX_IMAGES=40",
            "RAG_VISION_MAX_TOKENS=1200",
        }

        self.assertTrue(expected_lines.issubset(set(env_example.splitlines())))

    def test_readme_documents_pdf_enrichment_controls_and_operational_cost(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        expected_text = (
            "80자 미만",
            "작은 이미지와 중복 이미지",
            "부분 성공",
            "RAG_OCR_ENABLED=false",
            "RAG_VISION_ENABLED=false",
            "비용",
            "지연",
            "RAG_RUN_VISION_INTEGRATION=1",
            "OCR 또는 Vision API를 호출하지 않습니다",
            "선별된 이미지가 없",
        )
        for text in expected_text:
            with self.subTest(text=text):
                self.assertIn(text, readme)

    def test_spec_documents_exact_pdf_enrichment_contract(self):
        spec = (PROJECT_ROOT / "docs" / "rag-demo-spec.md").read_text(encoding="utf-8")

        expected_text = (
            "크기 필터 → SHA-256 중복 제거 → 문서당 개수 제한",
            "OCR 후보를 모두 처리한 뒤 Vision 이미지를 처리",
            "<!-- source_type=ocr; page=3 -->",
            "<!-- source_type=vision; page=3; image_index=2; kind=chart -->",
            '"ocr_candidates"',
            '"ocr_succeeded"',
            '"vision_candidates"',
            '"vision_succeeded"',
            '"skipped_small_images"',
            '"skipped_duplicate_images"',
            '"skipped_by_limit"',
            '"warning_count"',
            '"warnings"',
            "부분 성공",
            "fatal",
            "RAG_OCR_ENABLED=false",
            "RAG_VISION_ENABLED=false",
            "RAG_RUN_VISION_INTEGRATION=1",
            "OCR 또는 Vision API 호출은 0회",
        )
        for text in expected_text:
            with self.subTest(text=text):
                self.assertIn(text, spec)


if __name__ == "__main__":
    unittest.main()
