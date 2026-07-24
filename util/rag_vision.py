import base64
import json
import os
from dataclasses import dataclass
from typing import Any

try:
    from openai import AuthenticationError, PermissionDeniedError
except ModuleNotFoundError:
    class AuthenticationError(Exception):
        pass

    class PermissionDeniedError(Exception):
        pass

from util.rag_llm import build_llm_client


ALLOWED_KINDS = {
    "scanned_page",
    "figure",
    "chart",
    "diagram",
    "table",
    "formula",
    "photo",
    "other",
}

_RESULT_FIELDS = {
    "kind",
    "ocr_text",
    "description",
    "table_markdown",
    "formulas_latex",
    "warnings",
}

RESULT_SCHEMA = {
    "name": "rag_vision_result",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(_RESULT_FIELDS),
        "properties": {
            "kind": {"type": "string", "enum": sorted(ALLOWED_KINDS)},
            "ocr_text": {"type": "string"},
            "description": {"type": "string"},
            "table_markdown": {"type": "string"},
            "formulas_latex": {"type": "array", "items": {"type": "string"}},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
    },
}

SYSTEM_PROMPT = (
    "Analyze only what is visibly present in the supplied academic-document image. "
    "Do not infer unreadable content. Return only the requested JSON object."
)


class VisionError(RuntimeError):
    def __init__(self, message: str, *, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


@dataclass(frozen=True)
class VisionResult:
    kind: str
    ocr_text: str = ""
    description: str = ""
    table_markdown: str = ""
    formulas_latex: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, raw_content: str) -> "VisionResult":
        try:
            payload = json.loads(raw_content)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Vision response must be valid JSON.") from exc

        if not isinstance(payload, dict) or set(payload) != _RESULT_FIELDS:
            raise ValueError("Vision response must contain exactly the required fields.")

        text_values: dict[str, str] = {}
        for field in ("kind", "ocr_text", "description", "table_markdown"):
            value = payload[field]
            if not isinstance(value, str):
                raise ValueError(f"Vision response field '{field}' must be a string.")
            text_values[field] = value.strip()

        if text_values["kind"] not in ALLOWED_KINDS:
            raise ValueError("Vision response contains an unsupported kind.")

        array_values: dict[str, tuple[str, ...]] = {}
        for field in ("formulas_latex", "warnings"):
            value = payload[field]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"Vision response field '{field}' must be a list of strings.")
            array_values[field] = tuple(item.strip() for item in value)

        return cls(
            kind=text_values["kind"],
            ocr_text=text_values["ocr_text"],
            description=text_values["description"],
            table_markdown=text_values["table_markdown"],
            formulas_latex=array_values["formulas_latex"],
            warnings=array_values["warnings"],
        )


class OpenAIVisionAnalyzer:
    def __init__(self, client: Any | None = None):
        self.client = client

    def analyze_ocr_page(self, image_png: bytes, page: int) -> VisionResult:
        return self._analyze(
            image_png,
            "image/png",
            (
                f"Read scanned page {page} in natural reading order. Extract visible text into "
                "ocr_text, preserving paragraphs, tables, and formulas when legible."
            ),
        )

    def analyze_figure(
        self,
        image_bytes: bytes,
        content_type: str,
        page: int,
        image_index: int,
    ) -> VisionResult:
        return self._analyze(
            image_bytes,
            content_type,
            (
                f"Analyze image {image_index} on page {page}. Provide an objective description, "
                "all visible text, any markdown table that preserves rows and columns, and LaTeX "
                "for legible formulas. Do not guess unreadable details."
            ),
        )

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client
        try:
            return build_llm_client()
        except RuntimeError as exc:
            raise VisionError("Vision client configuration failed.", fatal=True) from None

    def _analyze(self, image_bytes: bytes, content_type: str, task_prompt: str) -> VisionResult:
        data_url = self._build_data_url(image_bytes, content_type)
        try:
            completion = self._get_client().chat.completions.create(
                model=os.getenv("RAG_VISION_MODEL", "gpt-5.4-mini").strip() or "gpt-5.4-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": task_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url, "detail": "high"},
                            },
                        ],
                    },
                ],
                response_format={"type": "json_schema", "json_schema": RESULT_SCHEMA},
                max_completion_tokens=int(os.getenv("RAG_VISION_MAX_TOKENS", "1200")),
            )
            content = completion.choices[0].message.content
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Vision response did not contain JSON content.")
            return VisionResult.from_json(content)
        except VisionError:
            raise
        except (AuthenticationError, PermissionDeniedError):
            raise VisionError("Vision authentication or permission failed.", fatal=True) from None
        except Exception:
            raise VisionError("Vision analysis failed.", fatal=False) from None

    @staticmethod
    def _build_data_url(image_bytes: bytes, content_type: str) -> str:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        return f"data:{content_type};base64,{encoded}"
