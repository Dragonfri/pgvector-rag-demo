import json
import os
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

from util import rag_vision
from util.rag_vision import OpenAIVisionAnalyzer, VisionError, VisionResult


VALID_RESULT = {
    "kind": "chart",
    "ocr_text": "Accuracy Latency",
    "description": "A chart compares model accuracy and latency.",
    "table_markdown": "",
    "formulas_latex": [],
    "warnings": [],
}


class _FakeCompletions:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error

        class _Message:
            content = self.content

        class _Choice:
            message = _Message()

        class _Response:
            choices = [_Choice()]

        return _Response()


class _FakeVisionClient:
    def __init__(self, content=None, error=None):
        completions = _FakeCompletions(content=content, error=error)
        self.chat = type("Chat", (), {"completions": completions})()


class _AuthenticationFailure(Exception):
    pass


class _PermissionFailure(Exception):
    pass


class RagVisionTest(unittest.TestCase):
    def setUp(self):
        self.environment = {
            "RAG_VISION_MODEL": "gpt-5.4-mini",
            "RAG_VISION_MAX_TOKENS": "1200",
        }

    def test_analyze_figure_sends_high_detail_image_and_returns_validated_result(self):
        client = _FakeVisionClient(json.dumps(VALID_RESULT))
        analyzer = OpenAIVisionAnalyzer(client=client)

        with patch.dict(os.environ, self.environment, clear=True):
            result = analyzer.analyze_figure(
                b"\x89PNG\r\n\x1a\ncontent",
                "image/png",
                page=2,
                image_index=1,
            )

        self.assertEqual(result.kind, "chart")
        request = client.chat.completions.kwargs
        image_part = request["messages"][1]["content"][1]
        self.assertEqual(image_part["type"], "image_url")
        self.assertEqual(image_part["image_url"]["detail"], "high")
        self.assertTrue(image_part["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(request["model"], "gpt-5.4-mini")
        self.assertIn("json_schema", request["response_format"])
        self.assertEqual(request["max_completion_tokens"], 1200)

    def test_analyze_ocr_page_requests_reading_order_for_the_page(self):
        client = _FakeVisionClient(json.dumps({**VALID_RESULT, "kind": "scanned_page"}))
        analyzer = OpenAIVisionAnalyzer(client=client)

        with patch.dict(os.environ, self.environment, clear=True):
            analyzer.analyze_ocr_page(b"page", page=3)

        prompt = client.chat.completions.kwargs["messages"][1]["content"][0]["text"]
        self.assertIn("page 3", prompt.lower())
        self.assertIn("reading order", prompt.lower())

    def test_analyze_figure_requests_objective_multimodal_details(self):
        client = _FakeVisionClient(json.dumps(VALID_RESULT))
        analyzer = OpenAIVisionAnalyzer(client=client)

        with patch.dict(os.environ, self.environment, clear=True):
            analyzer.analyze_figure(b"figure", "image/jpeg", page=7, image_index=4)

        prompt = client.chat.completions.kwargs["messages"][1]["content"][0]["text"].lower()
        for expected in ("page 7", "image 4", "objective", "visible text", "markdown table", "latex"):
            with self.subTest(expected=expected):
                self.assertIn(expected, prompt)

    def test_result_contract_strips_surrounding_whitespace(self):
        result = VisionResult.from_json(
            json.dumps(
                {
                    **VALID_RESULT,
                    "kind": " chart ",
                    "ocr_text": "  text  ",
                    "formulas_latex": ["  x = y  "],
                    "warnings": ["  unreadable label  "],
                }
            )
        )

        self.assertEqual(result.kind, "chart")
        self.assertEqual(result.ocr_text, "text")
        self.assertEqual(result.formulas_latex, ("x = y",))
        self.assertEqual(result.warnings, ("unreadable label",))

    def test_analyze_figure_rejects_invalid_json_as_nonfatal_error(self):
        analyzer = OpenAIVisionAnalyzer(client=_FakeVisionClient("not json"))

        with patch.dict(os.environ, self.environment, clear=True):
            with self.assertRaises(VisionError) as ctx:
                analyzer.analyze_figure(b"figure", "image/png", page=1, image_index=1)

        self.assertFalse(ctx.exception.fatal)

    def test_analyze_figure_rejects_unknown_kind_as_nonfatal_error(self):
        analyzer = OpenAIVisionAnalyzer(
            client=_FakeVisionClient(json.dumps({**VALID_RESULT, "kind": "unknown"}))
        )

        with patch.dict(os.environ, self.environment, clear=True):
            with self.assertRaises(VisionError) as ctx:
                analyzer.analyze_figure(b"figure", "image/png", page=1, image_index=1)

        self.assertFalse(ctx.exception.fatal)

    def test_analyze_figure_rejects_non_list_arrays_as_nonfatal_error(self):
        for field in ("formulas_latex", "warnings"):
            with self.subTest(field=field):
                analyzer = OpenAIVisionAnalyzer(
                    client=_FakeVisionClient(json.dumps({**VALID_RESULT, field: "not a list"}))
                )

                with patch.dict(os.environ, self.environment, clear=True):
                    with self.assertRaises(VisionError) as ctx:
                        analyzer.analyze_figure(b"figure", "image/png", page=1, image_index=1)

                self.assertFalse(ctx.exception.fatal)

    def test_analyze_figure_rejects_missing_response_content_as_nonfatal_error(self):
        analyzer = OpenAIVisionAnalyzer(client=_FakeVisionClient(None))

        with patch.dict(os.environ, self.environment, clear=True):
            with self.assertRaises(VisionError) as ctx:
                analyzer.analyze_figure(b"figure", "image/png", page=1, image_index=1)

        self.assertFalse(ctx.exception.fatal)

    def test_authentication_and_permission_errors_are_fatal(self):
        for error_type in (_AuthenticationFailure, _PermissionFailure):
            with self.subTest(error_type=error_type.__name__):
                analyzer = OpenAIVisionAnalyzer(client=_FakeVisionClient(error=error_type("denied")))
                with patch.object(rag_vision, "AuthenticationError", _AuthenticationFailure), patch.object(
                    rag_vision, "PermissionDeniedError", _PermissionFailure
                ), patch.dict(os.environ, self.environment, clear=True):
                    with self.assertRaises(VisionError) as ctx:
                        analyzer.analyze_figure(b"figure", "image/png", page=1, image_index=1)

                self.assertTrue(ctx.exception.fatal)

    def test_ordinary_errors_are_nonfatal_and_never_include_base64_data(self):
        analyzer = OpenAIVisionAnalyzer(client=_FakeVisionClient(error=RuntimeError("network unavailable")))
        image = b"private image bytes"

        with patch.dict(os.environ, self.environment, clear=True):
            with self.assertRaises(VisionError) as ctx:
                analyzer.analyze_figure(image, "image/png", page=1, image_index=1)

        self.assertFalse(ctx.exception.fatal)
        self.assertNotIn("cHJpdmF0ZSBpbWFnZSBieXRlcw==", str(ctx.exception))

    def test_missing_llm_client_configuration_is_fatal(self):
        analyzer = OpenAIVisionAnalyzer()

        with patch.object(rag_vision, "build_llm_client", side_effect=RuntimeError("missing config")):
            with self.assertRaises(VisionError) as ctx:
                analyzer.analyze_ocr_page(b"page", page=1)

        self.assertTrue(ctx.exception.fatal)

    def test_module_import_succeeds_when_openai_package_is_unavailable(self):
        script = textwrap.dedent(
            """
            import builtins

            real_import = builtins.__import__

            def import_without_openai(name, *args, **kwargs):
                if name == "openai" or name.startswith("openai."):
                    raise ModuleNotFoundError("openai is unavailable")
                return real_import(name, *args, **kwargs)

            builtins.__import__ = import_without_openai
            import util.rag_vision
            """
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_openai_package_is_a_fatal_client_creation_error(self):
        script = textwrap.dedent(
            """
            import builtins

            real_import = builtins.__import__

            def import_without_openai(name, *args, **kwargs):
                if name == "openai" or name.startswith("openai."):
                    raise ModuleNotFoundError("openai is unavailable")
                return real_import(name, *args, **kwargs)

            builtins.__import__ = import_without_openai

            from util.rag_vision import OpenAIVisionAnalyzer, VisionError

            try:
                OpenAIVisionAnalyzer().analyze_ocr_page(b"page", page=1)
            except VisionError as exc:
                if not exc.fatal:
                    raise AssertionError("client creation failure must be fatal")
            else:
                raise AssertionError("client creation failure must raise VisionError")
            """
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
