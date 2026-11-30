import os
import unittest
from typing import get_type_hints
from unittest.mock import patch

from util import rag_llm
from util.rag_prompt import build_rag_messages
from util.rag_llm import _is_openai_base_url, create_chat_completion
from util.rag_retrieval import RagImageInput


class _FakeCompletions:
    def __init__(self, error: Exception | None = None):
        self.kwargs = None
        self.error = error

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error

        class _Message:
            content = "ok"

        class _Choice:
            message = _Message()

        class _Response:
            choices = [_Choice()]

        return _Response()


class _FakeClient:
    def __init__(self, error: Exception | None = None):
        self.chat = type("Chat", (), {"completions": _FakeCompletions(error)})()


class RagLlmTest(unittest.TestCase):
    def test_gpt_6_luna_defaults_to_medium_reasoning_without_temperature(self):
        client = _FakeClient()
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-6-luna",
                "LLM_TEMPERATURE": "0.2",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        kwargs = client.chat.completions.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "medium")
        self.assertNotIn("temperature", kwargs)

    def test_gpt_6_luna_none_reasoning_keeps_temperature(self):
        client = _FakeClient()
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-6-luna",
                "LLM_REASONING_EFFORT": "none",
                "LLM_TEMPERATURE": "0.2",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        kwargs = client.chat.completions.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "none")
        self.assertEqual(kwargs["temperature"], 0.2)

    def test_gpt_5_4_defaults_to_none_reasoning_with_temperature(self):
        client = _FakeClient()
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-5.4",
                "LLM_TEMPERATURE": "0.3",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        kwargs = client.chat.completions.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "none")
        self.assertEqual(kwargs["temperature"], 0.3)

    def test_non_none_reasoning_omits_temperature_for_gpt_5_4(self):
        client = _FakeClient()
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-5.4",
                "LLM_REASONING_EFFORT": "high",
                "LLM_TEMPERATURE": "0.2",
            },
            clear=True,
        ):
            create_chat_completion([{"role": "user", "content": "hi"}], client=client)

        kwargs = client.chat.completions.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "high")
        self.assertNotIn("temperature", kwargs)

    def test_per_call_model_and_reasoning_overrides_are_applied(self):
        client = _FakeClient()
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-6-luna",
                "LLM_REASONING_EFFORT": "medium",
            },
            clear=True,
        ):
            create_chat_completion(
                [{"role": "user", "content": "hi"}],
                client=client,
                model_name="gpt-5.4-mini",
                reasoning_effort="none",
                temperature=0.0,
            )

        kwargs = client.chat.completions.kwargs
        self.assertEqual(kwargs["model"], "gpt-5.4-mini")
        self.assertEqual(kwargs["reasoning_effort"], "none")
        self.assertEqual(kwargs["temperature"], 0.0)

    def test_create_chat_completion_hides_sdk_exception_payload(self):
        messages = build_rag_messages(
            "question",
            [{"content": "matching evidence"}],
            images=(
                RagImageInput(
                    label="IMG1",
                    source_number=1,
                    content=b"private image bytes",
                    content_type="image/png",
                ),
            ),
        )
        reflected_payload = messages[1]["content"][1]["image_url"]["url"]
        client = _FakeClient(RuntimeError(f"request rejected: {reflected_payload}"))

        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-5.4-mini",
            },
            clear=True,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                create_chat_completion(messages, client=client)

        self.assertEqual(str(ctx.exception), "LLM chat completion failed.")
        self.assertNotIn(reflected_payload, str(ctx.exception))

    def test_create_chat_completion_keeps_missing_configuration_message(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                create_chat_completion([{"role": "user", "content": "question"}])

        self.assertIn("LLM_BASE_URL", str(ctx.exception))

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

    def test_create_chat_completion_accepts_per_call_output_budget(self):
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
            create_chat_completion(
                [{"role": "user", "content": "hi"}],
                client=client,
                max_tokens=4096,
            )
        self.assertEqual(client.chat.completions.kwargs["max_tokens"], 4096)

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
