import os
import unittest
from typing import get_type_hints
from unittest.mock import patch

from util import rag_llm
from util.rag_llm import _is_openai_base_url, create_chat_completion


class _FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs

        class _Message:
            content = "ok"

        class _Choice:
            message = _Message()

        class _Response:
            choices = [_Choice()]

        return _Response()


class _FakeClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": _FakeCompletions()})()


class RagLlmTest(unittest.TestCase):
    def test_create_chat_completion_accepts_multimodal_message_content(self):
        annotations = get_type_hints(create_chat_completion)

        self.assertEqual(annotations["messages"], list[dict[str, object]])

    def test_openai_url_detection_requires_https_and_exact_hostname(self):
        self.assertTrue(_is_openai_base_url("https://api.openai.com/v1"))

        for base_url in (
            "http://api.openai.com/v1",
            "https://api.openai.com.attacker.example/v1",
            "https://attacker.example/api.openai.com/v1",
        ):
            with self.subTest(base_url=base_url):
                self.assertFalse(_is_openai_base_url(base_url))

    def test_build_llm_client_does_not_send_openai_key_to_lookalike_host(self):
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com.attacker.example/v1",
                "OPENAI_API_KEY": "embedding-key",
            },
            clear=True,
        ):
            with patch.object(rag_llm, "OpenAI") as openai_class:
                rag_llm.build_llm_client()

        openai_class.assert_called_once_with(
            api_key="vllm",
            base_url="https://api.openai.com.attacker.example/v1",
        )

    def test_build_llm_client_does_not_send_openai_key_to_http_openai_url(self):
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "http://api.openai.com/v1",
                "OPENAI_API_KEY": "embedding-key",
            },
            clear=True,
        ):
            with patch.object(rag_llm, "OpenAI") as openai_class:
                rag_llm.build_llm_client()

        openai_class.assert_called_once_with(
            api_key="vllm",
            base_url="http://api.openai.com/v1",
        )

    def test_create_chat_completion_uses_max_tokens_for_non_openai_lookalike_url(self):
        client = _FakeClient()

        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://attacker.example/api.openai.com/v1",
                "LLM_MODEL_NAME": "demo-model",
                "OPENAI_API_KEY": "embedding-key",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        self.assertNotIn("max_completion_tokens", client.chat.completions.kwargs)
        self.assertEqual(client.chat.completions.kwargs.get("max_tokens"), 768)

    def test_create_chat_completion_uses_small_default_output_budget(self):
        client = _FakeClient()

        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "http://llm.local/v1",
                "LLM_MODEL_NAME": "demo-model",
            },
            clear=True,
        ):
            answer = create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        self.assertEqual(answer, "ok")
        self.assertEqual(client.chat.completions.kwargs["max_tokens"], 768)

    def test_create_chat_completion_allows_max_tokens_override(self):
        client = _FakeClient()

        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "http://llm.local/v1",
                "LLM_MODEL_NAME": "demo-model",
                "LLM_MAX_TOKENS": "256",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        self.assertEqual(client.chat.completions.kwargs["max_tokens"], 256)

    def test_create_chat_completion_uses_max_completion_tokens_for_openai_models(self):
        client = _FakeClient()

        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-5.4-mini",
                "LLM_MAX_TOKENS": "256",
                "OPENAI_API_KEY": "test-openai-key",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        self.assertNotIn("max_tokens", client.chat.completions.kwargs)
        self.assertEqual(client.chat.completions.kwargs["max_completion_tokens"], 256)

    def test_build_llm_client_prefers_llm_api_key(self):
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_API_KEY": "dedicated-llm-key",
                "OPENAI_API_KEY": "embedding-key",
            },
            clear=True,
        ):
            with patch.object(rag_llm, "OpenAI") as openai_class:
                rag_llm.build_llm_client()

        openai_class.assert_called_once_with(
            api_key="dedicated-llm-key",
            base_url="https://api.openai.com/v1",
        )

    def test_build_llm_client_falls_back_to_openai_api_key(self):
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "OPENAI_API_KEY": "embedding-key",
            },
            clear=True,
        ):
            with patch.object(rag_llm, "OpenAI") as openai_class:
                rag_llm.build_llm_client()

        openai_class.assert_called_once_with(
            api_key="embedding-key",
            base_url="https://api.openai.com/v1",
        )

    def test_build_llm_client_requires_openai_api_key_for_openai_base_url(self):
        with patch.dict(
            os.environ,
            {"LLM_BASE_URL": "https://api.openai.com/v1"},
            clear=True,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                rag_llm.build_llm_client()

        self.assertIn("LLM_API_KEY", str(ctx.exception))

    def test_build_llm_client_uses_vllm_key_for_custom_base_url(self):
        with patch.dict(
            os.environ,
            {"LLM_BASE_URL": "http://llm.local/v1"},
            clear=True,
        ):
            with patch.object(rag_llm, "OpenAI") as openai_class:
                rag_llm.build_llm_client()

        openai_class.assert_called_once_with(api_key="vllm", base_url="http://llm.local/v1")


if __name__ == "__main__":
    unittest.main()
