from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RagArchitectureTest(unittest.TestCase):
    def test_core_does_not_import_pdf_web_framework_or_infrastructure_modules(self):
        forbidden = (
            "util.",
            "fastapi",
            "psycopg2",
            "openai",
            "db.rag",
        )

        for path in (PROJECT_ROOT / "rag_pipeline" / "core").glob("*.py"):
            source = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                for module in forbidden:
                    self.assertNotIn(module, source)

    def test_router_upload_path_uses_pipeline_composition_boundary(self):
        source = (PROJECT_ROOT / "routers" / "rags.py").read_text(encoding="utf-8")
        server_source = (PROJECT_ROOT / "server.py").read_text(encoding="utf-8")

        self.assertIn("build_existing_ingestion_pipeline", server_source)
        self.assertIn("request.app.state.ingestion_pipeline", source)
        self.assertNotIn("build_existing_ingestion_pipeline", source)
        self.assertIn("build_existing_search_pipeline", source)
        self.assertIn("build_existing_answer_pipeline", source)
        self.assertNotIn("extract_and_enrich_document(", source)
        self.assertNotIn("build_chunk_drafts(", source)
        for direct_call in (
            "create_embedding(",
            "search_chunks(",
            "deduplicate_chunks(",
            "load_retrieved_images(",
            "build_rag_messages(",
            "create_chat_completion(",
        ):
            with self.subTest(direct_call=direct_call):
                self.assertNotIn(direct_call, source)


if __name__ == "__main__":
    unittest.main()
