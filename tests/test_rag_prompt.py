import unittest

from util.rag_prompt import build_rag_messages, require_retrieved_chunks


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
        self.assertIn("검색된 참고 문맥", messages[1]["content"])
        self.assertIn("서비스 점검 시간", messages[1]["content"])
        self.assertIn("점검 시간이 언제야?", messages[1]["content"])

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
        self.assertIn("[1] title=긴 문서", context)
        self.assertIn("짧은 질문", user_content)


if __name__ == "__main__":
    unittest.main()
