from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DeploymentConfigTest(unittest.TestCase):
    def test_example_and_readme_document_answer_model_reasoning(self):
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        for line in (
            "LLM_REASONING_EFFORT=none",
        ):
            self.assertIn(line, env_example.splitlines())
        for text in (
            "gpt-6-luna",
            "gpt-5.4",
            "LLM_REASONING_EFFORT",
            "temperature",
        ):
            self.assertIn(text, readme)


    def test_api_image_contains_exact_kordoc_runtime_and_preloaded_ocr_models(self):
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        package = (PROJECT_ROOT / "runtime" / "kordoc" / "package.json").read_text(
            encoding="utf-8"
        )

        self.assertIn('"kordoc": "4.21.23"', package)
        self.assertIn("FROM node:20", dockerfile)
        self.assertIn("COPY --from=node-runtime /usr/local/ /usr/local/", dockerfile)
        self.assertIn("npm ci --omit=dev", dockerfile)
        self.assertIn("check-ocr-models", dockerfile)
        self.assertIn("KORDOC_OFFLINE=1", dockerfile)
        self.assertIn("KORDOC_MODEL_CACHE", dockerfile)

    def test_compose_runs_a_separate_worker_and_opensearch(self):
        compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("rag-worker:", compose)
        self.assertIn("rag_pipeline.worker", compose)
        self.assertIn("opensearchproject/opensearch:3.8.0", compose)
        self.assertIn('profiles: ["monitoring"]', compose)
        self.assertIn("RAG_KORDOC_SCRIPT:", compose)

    def test_local_only_material_is_excluded_from_container_context(self):
        dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

        self.assertIn("docs/", dockerignore.splitlines())
        self.assertIn("**/src/test/", dockerignore.splitlines())
        self.assertIn("extracted-images/", dockerignore.splitlines())

    def test_faq_csv_column_mapping_defaults_are_documented(self):
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        expected_lines = {
            "RAG_FAQ_ID_COLUMN=",
            "RAG_FAQ_QUESTION_COLUMN=question",
            "RAG_FAQ_ANSWER_COLUMN=answer",
            "RAG_FAQ_TITLE_COLUMN=",
        }
        self.assertTrue(expected_lines.issubset(set(env_example.splitlines())))
        for setting in (
            "RAG_FAQ_ID_COLUMN",
            "RAG_FAQ_QUESTION_COLUMN",
            "RAG_FAQ_ANSWER_COLUMN",
            "RAG_FAQ_TITLE_COLUMN",
        ):
            self.assertIn(setting, readme)
        for text in (
            "UTF-8 BOM",
            "환경변수로 고정",
            "부분 실패",
            "ID와 제목 열은 빈 값",
        ):
            self.assertIn(text, readme)

    def test_generalized_document_schema_exists_for_fresh_and_existing_databases(self):
        expected_document_fragments = (
            "collection_id text",
            "source_type text",
            "source_id text",
            "metadata jsonb",
            "version integer",
            "status text",
            "updated_at timestamptz",
        )
        initial = (
            PROJECT_ROOT / "docker" / "postgres" / "init" / "001_rag.sql"
        ).read_text(encoding="utf-8")
        migration = (
            PROJECT_ROOT
            / "docker"
            / "postgres"
            / "init"
            / "003_generalized_documents.sql"
        ).read_text(encoding="utf-8")

        for fragment in expected_document_fragments:
            self.assertIn(fragment, initial)
            self.assertIn(fragment, migration)
        self.assertIn("metadata jsonb", initial)
        self.assertIn("metadata jsonb", migration)
        self.assertIn("idx_rag_documents_collection_source", initial)
        self.assertIn("idx_rag_documents_collection_source", migration)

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

        self.assertIn("RAG_DB_PASSWORD=", env_example)
        self.assertNotIn("RAG_DB_PASSWORD=change-me", env_example)
        self.assertIn("강력한 로컬 DB 비밀번호", readme)
        self.assertIn("공개 네트워크에 노출", readme)
        self.assertIn("첫 실행 전에", readme)

    def test_docs_include_the_opt_in_postgresql_integration_test_command(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        for document in (readme,):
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

        migration_command = (
            "docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo "
            "-f /docker-entrypoint-initdb.d/002_structured_chunks.sql"
        )
        generalized_migration_command = (
            "docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo "
            "-f /docker-entrypoint-initdb.d/003_generalized_documents.sql"
        )
        external_transmission_notice = {
            "README": "선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있습니다.",
            "spec": "선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있다.",
        }
        for document_name, document in (("README", readme),):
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
                    generalized_migration_command,
                    "collection_id",
                    "source_type",
                    "source_id",
                    "metadata",
                    "version",
                    "status",
                ):
                    self.assertIn(text, document)

        self.assertIn("문장 단위 overlap", readme)
        self.assertIn("RAG_CHUNK_OVERLAP_SENTENCES", readme)
        self.assertIn("이미지 URL이나 접근 토큰", readme)

    def test_example_includes_kordoc_runtime_and_limit_defaults(self):
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

        expected_lines = {
            "RAG_KORDOC_NODE=node",
            "RAG_KORDOC_SCRIPT=runtime/kordoc/node_modules/kordoc/dist/cli.js",
            "RAG_KORDOC_VERSION=4.21.23",
            "RAG_KORDOC_TIMEOUT_SECONDS=300",
            "RAG_KORDOC_STARTUP_TIMEOUT_SECONDS=30",
            "RAG_KORDOC_MAX_PAGES=500",
            "RAG_KORDOC_MAX_MARKDOWN_MIB=20",
            "RAG_KORDOC_MAX_ASSETS=200",
            "RAG_KORDOC_MAX_ASSET_MIB=20",
            "RAG_KORDOC_MAX_TOTAL_ASSET_MIB=200",
        }

        self.assertTrue(expected_lines.issubset(set(env_example.splitlines())))

    def test_readme_documents_kordoc_ocr_and_supported_formats(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        expected_text = (
            "Kordoc 4.21.23",
            "protocol 2",
            "반복 머리글·바닥글",
            "한 번 재시도",
            "PNG/JPEG/WebP",
            "RAG_KORDOC_*",
            "Node.js 20 이상",
        )
        for text in expected_text:
            with self.subTest(text=text):
                self.assertIn(text, readme)



if __name__ == "__main__":
    unittest.main()
