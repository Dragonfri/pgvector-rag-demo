import unittest

from util.rag_prompt import (
    DEFAULT_RAG_SYSTEM_PROMPT,
    build_rag_messages,
    require_retrieved_chunks,
)
from util.rag_retrieval import RagImageInput


class RagPromptTest(unittest.TestCase):
    def test_require_retrieved_chunks_rejects_empty_results(self):
        with self.assertRaises(ValueError) as ctx:
            require_retrieved_chunks([])
        self.assertEqual(str(ctx.exception), "질문과 관련된 문서 청크를 찾지 못했습니다.")

    def test_build_rag_messages_includes_context_and_question(self):
        chunks = [
            {
                "document_title": "운영 문서",
                "chunk_index": 0,
                "content": "서비스 점검 시간은 매주 수요일 02시입니다.",
                "similarity": 0.91,
            }
        ]
        messages = build_rag_messages("점검 시간이 언제야?", chunks)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIsInstance(messages[1]["content"], str)
        self.assertIn("검색된 참고 문맥", messages[1]["content"])
        self.assertIn("서비스 점검 시간", messages[1]["content"])
        self.assertIn("점검 시간이 언제야?", messages[1]["content"])

    def test_default_system_prompt_forbids_guessing_unreadable_chart_details(self):
        self.assertIn("읽을 수 없는 차트의 축", DEFAULT_RAG_SYSTEM_PROMPT)
        self.assertIn("레이블", DEFAULT_RAG_SYSTEM_PROMPT)
        self.assertIn("값", DEFAULT_RAG_SYSTEM_PROMPT)
        self.assertIn("추측하지", DEFAULT_RAG_SYSTEM_PROMPT)

    def test_default_prompt_prioritizes_document_caption_over_ai_image_analysis(self):
        messages = build_rag_messages(
            "무엇을 보여줘?",
            [{"content": "Caption: 원문 설명\nAI 분석: 보조 설명"}],
        )

        self.assertIn("CAPTION", messages[0]["content"])
        self.assertIn("AI 이미지 분석보다 우선", messages[0]["content"])

    def test_custom_prompt_still_replaces_caption_priority_default(self):
        custom_prompt = "문서 문맥만 사용한다."

        messages = build_rag_messages(
            "무엇을 보여줘?",
            [{"content": "Caption: 원문 설명"}],
            system_prompt=custom_prompt,
        )

        self.assertEqual(messages[0]["content"], custom_prompt)

    def test_build_rag_messages_sanitizes_legacy_image_metadata_at_request_boundary(self):
        chunks = [
            {
                "document_title": "Legacy report",
                "chunk_type": "figure",
                "page": 2,
                "image_index": 1,
                "content": (
                    "![Latency chart]"
                    "(https://assets.example/chart_(final).png?token=SECRET_TOKEN)\n"
                    "<!-- source_type=vision; page=2; image_index=1; kind=chart -->\n"
                    "Caption: measured latency."
                ),
                "similarity": 0.92,
            }
        ]

        messages = build_rag_messages("What does it show?", chunks)

        request_text = messages[1]["content"]
        self.assertIsInstance(request_text, str)
        self.assertIn("Latency chart", request_text)
        self.assertIn("Caption: measured latency.", request_text)
        self.assertNotIn("assets.example", request_text)
        self.assertNotIn("SECRET_TOKEN", request_text)
        self.assertNotIn("source_type", request_text)

    def test_build_rag_messages_limits_context_length(self):
        chunks = [
            {
                "document_title": "긴 문서",
                "chunk_index": index,
                "content": f"{index}" * 500,
                "similarity": 0.9,
            }
            for index in range(5)
        ]

        messages = build_rag_messages("짧은 질문", chunks, max_context_chars=180)

        user_content = messages[1]["content"]
        context = user_content.split("\n\n사용자 질문:\n", maxsplit=1)[0]
        self.assertLessEqual(len(context), len("검색된 참고 문맥:\n") + 180)
        self.assertIn("[S1] 문서=긴 문서", context)
        self.assertIn("짧은 질문", user_content)


    def test_build_rag_messages_adds_labeled_image_parts_after_text_context(self):
        chunks = [
            {
                "document_title": "Research Report",
                "chunk_type": "figure",
                "page": 2,
                "image_index": 1,
                "content": "Latency comparison chart",
                "similarity": 0.92,
            }
        ]
        images = (
            RagImageInput(
                label="IMG1",
                source_number=1,
                content=b"png",
                content_type="image/png",
            ),
        )

        messages = build_rag_messages("Which series is fastest?", chunks, images=images)

        user_content = messages[1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[0]["type"], "text")
        self.assertIn("[S1]", user_content[0]["text"])
        self.assertIn("[IMG1]은 [S1]의 원본 이미지", user_content[0]["text"])
        self.assertLess(
            user_content[0]["text"].index("[S1]"),
            user_content[0]["text"].index("[IMG1]"),
        )
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertEqual(user_content[1]["image_url"]["detail"], "high")
        self.assertTrue(
            user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )
        self.assertNotIn("cG5n", repr(images))
        self.assertNotIn("data:image", repr(chunks))


if __name__ == "__main__":
    unittest.main()
