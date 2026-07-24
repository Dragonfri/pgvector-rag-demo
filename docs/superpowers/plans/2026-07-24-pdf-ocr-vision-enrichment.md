# PDF OCR and Vision Enrichment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatically OCR scanned PDF pages and describe meaningful PDF images with `gpt-5.4-mini`, merge successful results into Markdown, and expose a concise partial-success summary in the upload UI.

**Architecture:** Keep PyMuPDF and pdfplumber as the primary deterministic extractors. Add immutable OCR candidate data to the PDF conversion result, isolate multimodal OpenAI calls in `util/rag_vision.py`, and coordinate selection, deduplication, limits, partial failures, and Markdown merging in `util/rag_ingestion.py`. The router remains a thin threadpool boundary and the existing chunking, embedding, database, search, and chat pipeline consumes the enriched Markdown unchanged.

**Tech Stack:** Python 3.12, FastAPI, OpenAI Python SDK 2.41.1, PyMuPDF 1.26.7, pdfplumber 0.11.9, Pillow 12.3.0, PostgreSQL 16 + pgvector, `unittest`, vanilla HTML/CSS/JavaScript.

## Global Constraints

- Use `gpt-5.4-mini` as the default OCR and Vision model.
- Do not send pages with at least 80 normalized text characters to OCR by default.
- Render OCR candidates at 150 DPI by default.
- Process at most 30 OCR pages and 40 images per document by default.
- Exclude images whose short side is below 100 pixels or area is below 40,000 pixels squared.
- Deduplicate image candidates by SHA-256 and resize the long side to at most 2048 pixels.
- Preserve successfully extracted local text; OCR and Vision only add content.
- A single OCR or Vision failure must not fail the document upload.
- Stop remaining multimodal calls after a fatal authentication or permission error.
- Do not persist the processing summary in a new DB column.
- Do not log API keys, raw image bytes, or Base64 image data.
- Run all blocking extraction, image processing, OpenAI, embedding, and DB work inside the existing route threadpool boundary.
- Do not run the live OpenAI test without explicit user approval.

---

## File Structure

- Create `util/rag_vision.py`: multimodal OpenAI request, JSON schema, validation, and fatal/nonfatal Vision errors.
- Create `util/rag_ingestion.py`: environment configuration, candidate filtering, image preparation, orchestration, partial failure, Markdown merge, and processing summary.
- Modify `util/rag_pdf.py`: expose ordered PDF elements and rendered OCR candidates without calling OpenAI.
- Modify `util/rag_text.py`: preserve PDF conversion metadata for the ingestion orchestrator.
- Modify `routers/rags.py`: use enriched extraction and return `processing` with upload responses.
- Modify `static/rag-demo.html`: display a one-line processing summary after upload.
- Modify `requirements.txt`: explicitly pin Pillow 12.3.0.
- Modify `.env.example`, `README.md`, and `docs/rag-demo-spec.md`: document controls, behavior, cost, and partial success.
- Create `tests/test_rag_vision.py`: Vision request and response contract tests.
- Create `tests/test_rag_ingestion.py`: selection, deduplication, limits, merge, and partial failure tests.
- Create `tests/test_rag_ui.py`: static UI summary contract tests.
- Create `tests/test_rag_vision_live.py`: explicit opt-in real OpenAI smoke test.
- Modify existing PDF, text, router, and PostgreSQL integration tests for the new interfaces.

---

### Task 1: Expose OCR Candidates from Local PDF Extraction

**Files:**
- Modify: `util/rag_pdf.py`
- Modify: `util/rag_text.py`
- Modify: `tests/test_rag_pdf.py`
- Modify: `tests/test_rag_text.py`

**Interfaces:**
- Produces: `PdfOcrCandidate(page: int, image_png: bytes, text_char_count: int)`.
- Produces: `PdfConversion(filename, markdown, assets, elements, ocr_candidates)`.
- Produces: `ExtractedDocument(text, assets, pdf_conversion)`.
- `extract_pdf(..., collect_ocr_candidates: bool = True, ocr_min_text_chars: int = 80, ocr_render_dpi: int = 150) -> PdfConversion`.
- `extract_document(..., pdf_collect_ocr_candidates: bool = True, pdf_ocr_min_text_chars: int = 80, pdf_ocr_render_dpi: int = 150) -> ExtractedDocument`.

- [ ] **Step 1: Add failing tests for OCR candidate selection**

Add a helper that creates a two-page PDF: page 1 contains only a rasterized text image and page 2 contains at least 80 characters in the PDF text layer. Assert that only page 1 becomes an OCR candidate.

```python
def test_extract_pdf_renders_only_low_text_pages_as_ocr_candidates(self):
    raw_bytes = _pdf_with_scanned_and_text_pages()

    conversion = extract_pdf(
        "paper.pdf",
        raw_bytes,
        collect_ocr_candidates=True,
        ocr_min_text_chars=80,
        ocr_render_dpi=150,
    )

    self.assertEqual([candidate.page for candidate in conversion.ocr_candidates], [1])
    self.assertTrue(conversion.ocr_candidates[0].image_png.startswith(b"\x89PNG"))
    self.assertEqual(conversion.ocr_candidates[0].text_char_count, 0)
    self.assertTrue(any(element.page == 2 and element.source_type == "text" for element in conversion.elements))
```

Add a compatibility assertion in `test_rag_text.py`:

```python
self.assertIs(extracted.pdf_conversion, conversion)
self.assertEqual(extracted.text, conversion.markdown)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```powershell
python -m unittest tests.test_rag_pdf tests.test_rag_text -v
```

Expected: failure because `PdfOcrCandidate`, `elements`, `ocr_candidates`, and the new keyword arguments do not exist.

- [ ] **Step 3: Add immutable PDF analysis data**

Add these dataclasses and preserve defaults for existing fixture construction:

```python
@dataclass(frozen=True)
class PdfOcrCandidate:
    page: int
    image_png: bytes
    text_char_count: int


@dataclass(frozen=True)
class PdfConversion:
    filename: str
    markdown: str
    assets: tuple[PdfAsset, ...]
    elements: tuple[PdfElement, ...] = ()
    ocr_candidates: tuple[PdfOcrCandidate, ...] = ()
```

While the `fitz.Document` is open, calculate `len(normalize_pdf_text(page.get_text("text")))`. Only when `collect_ocr_candidates` is true, render values below `ocr_min_text_chars` with:

```python
scale = ocr_render_dpi / 72
pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
candidate = PdfOcrCandidate(
    page=page_index,
    image_png=pixmap.tobytes("png"),
    text_char_count=len(text),
)
```

Reject nonpositive `ocr_min_text_chars` or `ocr_render_dpi` with `ValueError`. Store the final sorted elements in the conversion and use the same tuple to render Markdown.

Add a test calling `extract_pdf(..., collect_ocr_candidates=False)` and assert `ocr_candidates == ()` even for a scanned page. This prevents disabled OCR from spending CPU and memory on page rasterization.

Update `ExtractedDocument`:

```python
@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    assets: tuple[PdfAsset, ...]
    pdf_conversion: PdfConversion | None = None
```

TXT and Markdown return `pdf_conversion=None`. PDF passes through the new extraction arguments and stores the conversion.

- [ ] **Step 4: Run focused and regression tests**

Run:

```powershell
python -m unittest tests.test_rag_pdf tests.test_rag_text tests.test_rag_router -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit Task 1**

```powershell
git add util/rag_pdf.py util/rag_text.py tests/test_rag_pdf.py tests/test_rag_text.py
git commit -m "feat: expose PDF OCR candidates"
```

---

### Task 2: Add the Multimodal OpenAI Client

**Files:**
- Create: `util/rag_vision.py`
- Create: `tests/test_rag_vision.py`

**Interfaces:**
- Produces: `VisionResult(kind, ocr_text, description, table_markdown, formulas_latex, warnings)`.
- Produces: `VisionError(message: str, fatal: bool = False)`.
- Produces: `OpenAIVisionAnalyzer.analyze_ocr_page(image_png: bytes, page: int) -> VisionResult`.
- Produces: `OpenAIVisionAnalyzer.analyze_figure(image_bytes: bytes, content_type: str, page: int, image_index: int) -> VisionResult`.
- Consumes: `build_llm_client()` and exact OpenAI URL/key protections from `util/rag_llm.py`.

- [ ] **Step 1: Add failing response validation tests**

Use a fake `client.chat.completions.create` response containing JSON:

```python
VALID_RESULT = {
    "kind": "chart",
    "ocr_text": "Accuracy Latency",
    "description": "두 모델의 정확도와 지연 시간을 비교한 그래프다.",
    "table_markdown": "",
    "formulas_latex": [],
    "warnings": [],
}


def test_analyze_figure_sends_high_detail_image_and_returns_validated_result(self):
    client = _FakeVisionClient(json.dumps(VALID_RESULT))
    analyzer = OpenAIVisionAnalyzer(client=client)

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
```

Add tests for:

- missing or invalid JSON;
- unknown `kind`;
- non-list `formulas_latex` or `warnings`;
- missing response content;
- authentication and permission errors mapped to `VisionError(fatal=True)`;
- ordinary network/response errors mapped to `VisionError(fatal=False)`;
- no Base64 data included in exception text.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
python -m unittest tests.test_rag_vision -v
```

Expected: import failure because `util.rag_vision` does not exist.

- [ ] **Step 3: Implement the strict result contract**

Create immutable data:

```python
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
        ...
```

Reject extra keys, invalid kinds, non-string text fields, and non-list string arrays. Strip surrounding whitespace from every string without changing internal content.

Define:

```python
class VisionError(RuntimeError):
    def __init__(self, message: str, *, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal
```

- [ ] **Step 4: Implement Chat Completions image requests**

Use `RAG_VISION_MODEL` default `gpt-5.4-mini` and `RAG_VISION_MAX_TOKENS` default `1200`. Build a data URL with `base64.b64encode`; never include it in raised messages.

The request must include:

```python
completion = self.client.chat.completions.create(
    model=model,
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
    max_completion_tokens=max_tokens,
)
```

The OCR prompt identifies the page number and prioritizes reading order. The figure prompt identifies page and image index and requests objective description, visible text, Markdown tables, and LaTeX formulas.

Catch `openai.AuthenticationError` and `openai.PermissionDeniedError` as fatal. Missing required configuration from `build_llm_client()` is fatal. Other OpenAI and validation failures are nonfatal.

- [ ] **Step 5: Run tests and commit Task 2**

Run:

```powershell
python -m unittest tests.test_rag_vision tests.test_rag_llm -v
```

Expected: all tests pass.

Commit:

```powershell
git add util/rag_vision.py tests/test_rag_vision.py
git commit -m "feat: add OpenAI Vision analyzer"
```

---

### Task 3: Orchestrate Filtering, Partial Success, and Markdown Merge

**Files:**
- Create: `util/rag_ingestion.py`
- Create: `tests/test_rag_ingestion.py`
- Modify: `util/rag_pdf.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: `ExtractedDocument.pdf_conversion`, `OpenAIVisionAnalyzer`, `VisionResult`, and `VisionError`.
- Produces: `IngestionConfig.from_env()`.
- Produces: `ProcessingSummary.to_dict() -> dict[str, object]`.
- Produces: `EnrichedDocument(text, assets, processing)`.
- Produces: `extract_and_enrich_document(filename, content_type, raw_bytes, asset_url_prefix, analyzer=None) -> EnrichedDocument`.

- [ ] **Step 1: Add failing configuration and selection tests**

Test exact defaults and strict parsing:

```python
def test_ingestion_config_uses_documented_defaults(self):
    with patch.dict(os.environ, {}, clear=True):
        config = IngestionConfig.from_env()

    self.assertTrue(config.ocr_enabled)
    self.assertTrue(config.vision_enabled)
    self.assertEqual(config.ocr_min_text_chars, 80)
    self.assertEqual(config.ocr_render_dpi, 150)
    self.assertEqual(config.ocr_max_pages, 30)
    self.assertEqual(config.vision_min_image_side, 100)
    self.assertEqual(config.vision_min_image_area, 40000)
    self.assertEqual(config.vision_max_image_side, 2048)
    self.assertEqual(config.vision_max_images, 40)
```

Reject booleans other than `true` or `false`, nonintegers, zero, and negative values with an error naming the environment variable.

Create assets representing:

- one valid image;
- one image below minimum side;
- one image below minimum area;
- a duplicate of the valid image;
- more valid images than the configured maximum.

Assert summary counts and that the fake analyzer sees only selected candidates.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```powershell
python -m unittest tests.test_rag_ingestion -v
```

Expected: import failure because `util.rag_ingestion` does not exist.

- [ ] **Step 3: Implement configuration and summary data**

Define:

```python
@dataclass(frozen=True)
class IngestionConfig:
    ocr_enabled: bool
    vision_enabled: bool
    ocr_min_text_chars: int
    ocr_render_dpi: int
    ocr_max_pages: int
    vision_min_image_side: int
    vision_min_image_area: int
    vision_max_image_side: int
    vision_max_images: int


@dataclass
class ProcessingSummary:
    ocr_candidates: int = 0
    ocr_succeeded: int = 0
    vision_candidates: int = 0
    vision_succeeded: int = 0
    skipped_small_images: int = 0
    skipped_duplicate_images: int = 0
    skipped_by_limit: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            ...,
            "warning_count": len(self.warnings),
            "warnings": list(self.warnings),
        }
```

`EnrichedDocument` contains `text`, `assets`, and `processing`.

- [ ] **Step 4: Add failing Markdown merge tests**

Use a fake PDF conversion with:

- short local text on page 1;
- one OCR candidate on page 1;
- one figure element and asset on page 2;
- OCR result with body text;
- figure result with description, visible text, a table, and a formula.

Assert:

```python
self.assertIn("<!-- source_type=ocr; page=1 -->", result.text)
self.assertIn("스캔 본문", result.text)
self.assertIn("<!-- source_type=vision; page=2; image_index=1; kind=chart -->", result.text)
self.assertIn("| Model | Accuracy |", result.text)
self.assertIn("$E = mc^2$", result.text)
self.assertLess(result.text.index("![Figure"), result.text.index("### Figure 1 분석"))
```

Also assert empty result fields do not create empty bullets or headings.

- [ ] **Step 5: Implement filtering and image preparation**

Filter in this order:

1. size and area;
2. SHA-256 duplicate;
3. document count limit.

Use Pillow to decode selected images, convert unsupported modes to RGB or RGBA, and downscale with `Image.Resampling.LANCZOS` only when the long side exceeds the maximum. Encode transparent images as PNG and opaque images as JPEG quality 90. Return the resulting bytes and MIME type.

Add `Pillow==12.3.0` to `requirements.txt`.

- [ ] **Step 6: Implement sequential partial-success orchestration**

`extract_and_enrich_document` must:

1. load config;
2. call `extract_document` with `pdf_collect_ocr_candidates=config.ocr_enabled` and the PDF OCR thresholds;
3. return an empty summary immediately for TXT/Markdown;
4. construct the analyzer only if at least one selected OCR or Vision target exists;
5. process OCR candidates first, then figures;
6. append successful elements;
7. collect nonfatal errors and continue;
8. on `VisionError(fatal=True)`, record one warning, count remaining selected work as skipped, and stop calls;
9. call `render_pdf_markdown` once with original plus successful enrichment elements;
10. return original assets unchanged.

Create OCR elements with `source_type="ocr"` and Vision elements with `source_type="vision"`. Extend `_ELEMENT_ORDER` to:

```python
{"text": 0, "ocr": 1, "table": 2, "figure": 3, "vision": 4}
```

Use Korean user-facing warnings containing page and image numbers, but never exception payloads that may contain request data.

- [ ] **Step 7: Run focused/full tests and commit Task 3**

Run:

```powershell
python -m unittest tests.test_rag_ingestion tests.test_rag_pdf tests.test_rag_text -v
python -m unittest discover -s tests -v
```

Expected: all existing tests pass; the live Vision test does not exist yet and no external request occurs.

Commit:

```powershell
git add util/rag_ingestion.py util/rag_pdf.py requirements.txt tests/test_rag_ingestion.py
git commit -m "feat: enrich PDF Markdown with OCR and Vision"
```

---

### Task 4: Return Processing Summary from the Upload API

**Files:**
- Modify: `routers/rags.py`
- Modify: `tests/test_rag_router.py`

**Interfaces:**
- Consumes: `extract_and_enrich_document`.
- Changes: `_create_document(...) -> tuple[dict, dict[str, object]]`.
- Changes: `POST /rags/documents` response to `{"document": ..., "processing": ...}`.

- [ ] **Step 1: Add failing router response tests**

Replace the extraction patch with a deterministic `EnrichedDocument`:

```python
processing = ProcessingSummary(ocr_candidates=1, ocr_succeeded=1)
enriched = EnrichedDocument(
    text="# paper.pdf\n\nOCR 본문",
    assets=(asset,),
    processing=processing,
)
```

Assert:

```python
self.assertEqual(response["document"], db_result)
self.assertEqual(
    response["processing"],
    {
        "ocr_candidates": 1,
        "ocr_succeeded": 1,
        "vision_candidates": 0,
        "vision_succeeded": 0,
        "skipped_small_images": 0,
        "skipped_duplicate_images": 0,
        "skipped_by_limit": 0,
        "warning_count": 0,
        "warnings": [],
    },
)
```

Assert the helper still runs inside `run_in_threadpool` and DB failure still deletes saved assets.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```powershell
python -m unittest tests.test_rag_router -v
```

Expected: failure because the router still calls `extract_document` and omits `processing`.

- [ ] **Step 3: Integrate enriched extraction**

Replace the router import with:

```python
from util.rag_ingestion import extract_and_enrich_document
```

Inside `_create_document`, call the orchestrator, use `enriched.text` for chunking and DB Markdown, and `enriched.assets` for asset saving. Return:

```python
return document, enriched.processing.to_dict()
```

The route returns:

```python
document, processing = await run_in_threadpool(...)
return {"document": document, "processing": processing}
```

Keep extraction, Vision, embedding, assets, and DB operations inside the single threadpool helper.

- [ ] **Step 4: Run tests and commit Task 4**

Run:

```powershell
python -m unittest tests.test_rag_router tests.test_server -v
python -m unittest discover -s tests -v
```

Expected: all tests pass.

Commit:

```powershell
git add routers/rags.py tests/test_rag_router.py
git commit -m "feat: return PDF processing summary"
```

---

### Task 5: Display the Processing Summary in the Demo UI

**Files:**
- Modify: `static/rag-demo.html`
- Create: `tests/test_rag_ui.py`

**Interfaces:**
- Consumes: upload response `processing`.
- Produces: `formatProcessingSummary(processing)` and visible `#processingSummary`.

- [ ] **Step 1: Add a failing static UI contract test**

Read the HTML as UTF-8 and assert:

```python
class RagUiTest(unittest.TestCase):
    def test_upload_ui_formats_processing_summary_without_rendering_warning_details(self):
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertIn('id="processingSummary"', html)
        self.assertIn("function formatProcessingSummary(processing)", html)
        self.assertIn("body.processing", html)
        self.assertIn("OCR ${processing.ocr_succeeded}/${processing.ocr_candidates}페이지", html)
        self.assertIn("이미지 분석 ${processing.vision_succeeded}/${processing.vision_candidates}개", html)
        self.assertIn("경고 ${processing.warning_count}개", html)
        self.assertNotIn("processing.warnings.join", html)
```

- [ ] **Step 2: Run the UI test and verify RED**

Run:

```powershell
python -m unittest tests.test_rag_ui -v
```

Expected: failure because the summary element and formatter do not exist.

- [ ] **Step 3: Add the summary element and formatter**

Place below the upload form:

```html
<p id="processingSummary" class="muted" aria-live="polite"></p>
```

Add:

```javascript
const processingSummaryEl = document.querySelector("#processingSummary");

function formatProcessingSummary(processing) {
  if (!processing) {
    return "";
  }
  return [
    `OCR ${processing.ocr_succeeded}/${processing.ocr_candidates}페이지`,
    `이미지 분석 ${processing.vision_succeeded}/${processing.vision_candidates}개`,
    `작은 이미지 제외 ${processing.skipped_small_images}개`,
    `중복 이미지 제외 ${processing.skipped_duplicate_images}개`,
    `한도 제외 ${processing.skipped_by_limit}개`,
    `경고 ${processing.warning_count}개`,
  ].join(" · ");
}
```

At upload start, clear the summary. On success:

```javascript
processingSummaryEl.textContent = formatProcessingSummary(body.processing);
```

Use `textContent`; do not render warning strings or API error details as HTML.

- [ ] **Step 4: Run tests and commit Task 5**

Run:

```powershell
python -m unittest tests.test_rag_ui -v
python -m unittest discover -s tests -v
```

Expected: all tests pass.

Commit:

```powershell
git add static/rag-demo.html tests/test_rag_ui.py
git commit -m "feat: show OCR and Vision upload summary"
```

---

### Task 6: Document and Configure OCR/Vision

**Files:**
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `docs/rag-demo-spec.md`
- Modify: `tests/test_deployment_config.py`

**Interfaces:**
- Produces: documented environment contract matching `IngestionConfig.from_env()`.

- [ ] **Step 1: Add failing documentation/config tests**

Assert every key and default appears in `.env.example`:

```python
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
```

Assert README and spec contain:

- automatic low-text-page selection;
- small and duplicate image exclusion;
- partial success;
- how to disable OCR or Vision;
- cost/latency warning;
- `RAG_RUN_VISION_INTEGRATION=1`.

- [ ] **Step 2: Run config tests and verify RED**

Run:

```powershell
python -m unittest tests.test_deployment_config -v
```

Expected: failure because the new keys and documentation do not exist.

- [ ] **Step 3: Update environment and Korean documentation**

Append the exact defaults from Step 1 to `.env.example`. Explain in README that:

- text-only PDFs with sufficient extracted text and no selected images incur no OCR or Vision call;
- scanned candidates and selected images incur API usage;
- `RAG_OCR_ENABLED=false` and `RAG_VISION_ENABLED=false` independently disable features;
- partial failures appear in the UI summary;
- the live test costs a small amount and requires explicit execution.

Update `docs/rag-demo-spec.md` with the selection order, Markdown metadata, processing response, limits, and failure policy from the approved design.

- [ ] **Step 4: Run tests and commit Task 6**

Run:

```powershell
python -m unittest tests.test_deployment_config -v
python -m unittest discover -s tests -v
```

Expected: all tests pass.

Commit:

```powershell
git add .env.example README.md docs/rag-demo-spec.md tests/test_deployment_config.py
git commit -m "docs: document PDF OCR and Vision controls"
```

---

### Task 7: Add PostgreSQL and Optional Live Vision Verification

**Files:**
- Modify: `tests/test_rag_integration.py`
- Create: `tests/test_rag_vision_live.py`

**Interfaces:**
- Consumes: upload API, real PostgreSQL, fake `OpenAIVisionAnalyzer`, and optional real OpenAI credentials.
- Produces: deterministic end-to-end enrichment evidence without external calls by default.

- [ ] **Step 1: Extend the PostgreSQL integration fixture**

Build a PDF with:

- page 1: a full-page raster image containing visible text but no PDF text layer;
- page 2: at least 80 characters of PDF text;
- page 2: one meaningful image over the size threshold.

Provide a fake analyzer:

```python
class _FakeVisionAnalyzer:
    def analyze_ocr_page(self, image_png: bytes, page: int) -> VisionResult:
        return VisionResult(kind="scanned_page", ocr_text="Scanned integration evidence.")

    def analyze_figure(self, image_bytes: bytes, content_type: str, page: int, image_index: int) -> VisionResult:
        return VisionResult(
            kind="chart",
            ocr_text="Accuracy 91.2%",
            description="통합 테스트용 정확도 그래프다.",
        )
```

Patch analyzer construction, upload through `TestClient`, and assert:

- processing reports one OCR success and at least one Vision success;
- preview Markdown contains OCR and Vision source metadata;
- vector search finds text introduced by OCR or Vision;
- chat returns the controlled fake answer;
- cleanup still removes DB rows and assets.

- [ ] **Step 2: Run integration test against temporary PostgreSQL**

Use a temporary Compose project and free port:

```powershell
$env:RAG_DB_PORT = "26432"
$env:RAG_DB_PASSWORD = "rag-vision-integration-password"
$env:RAG_RUN_INTEGRATION = "1"
docker compose -p rag-vision-integration up -d rag-postgres
python -m unittest tests.test_rag_integration.RagPostgresqlIntegrationTest -v
docker compose -p rag-vision-integration down -v --remove-orphans
Remove-Item Env:RAG_RUN_INTEGRATION
```

Expected: PASS and all temporary containers, networks, and volumes removed.

- [ ] **Step 3: Add the skipped live OpenAI test**

Create a small PNG with a deterministic text label and call the real analyzer only when explicitly enabled:

```python
@unittest.skipUnless(
    os.getenv("RAG_RUN_VISION_INTEGRATION") == "1",
    "set RAG_RUN_VISION_INTEGRATION=1 to run the live OpenAI Vision test",
)
class RagVisionLiveTest(unittest.TestCase):
    def test_gpt_5_4_mini_reads_a_small_test_image(self):
        result = OpenAIVisionAnalyzer().analyze_ocr_page(_test_image_png(), page=1)

        self.assertEqual(result.kind, "scanned_page")
        self.assertTrue(result.ocr_text.strip())
```

Do not assert an exact natural-language sentence. The normal test suite must report this test as skipped.

- [ ] **Step 4: Run the complete non-live suite**

Run:

```powershell
python -m unittest discover -s tests -v
```

Expected: all tests pass with the PostgreSQL and live OpenAI tests skipped unless their opt-in variables are set.

- [ ] **Step 5: Build and smoke the complete Compose stack**

Use a temporary project and password override. Verify:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/rags/documents
Invoke-WebRequest http://127.0.0.1:8000/demo/rag -UseBasicParsing
```

Expected: root and documents return JSON, demo returns HTTP 200, and both ports bind only to `127.0.0.1`. If port 8000 is occupied by the user's existing server, use a temporary Compose override that publishes the test API on 18000; do not terminate the user's server.

- [ ] **Step 6: Commit Task 7**

```powershell
git add tests/test_rag_integration.py tests/test_rag_vision_live.py
git commit -m "test: cover PDF OCR and Vision integration"
```

---

### Task 8: Final Review and Release Verification

**Files:**
- Verify: all changed files
- Preserve: `.env`, local PostgreSQL data, and the running user server

**Interfaces:**
- Consumes: completed feature branch.
- Produces: evidence suitable for push.

- [ ] **Step 1: Run full tests**

```powershell
python -m unittest discover -s tests -v
```

Expected: all non-opt-in tests pass.

- [ ] **Step 2: Run static and secret checks**

```powershell
git diff --check
rg -n "sk-[A-Za-z0-9_-]{16,}|data:image/.+;base64,[A-Za-z0-9+/]{100,}" --glob "*.py" --glob "*.md" --glob "*.html" --glob "*.example"
git status --short
```

Expected: no credential or large embedded Base64 match, and only intentional tracked changes before the final commit.

- [ ] **Step 3: Confirm no external Vision call occurred**

Check the test output: `tests.test_rag_vision_live` must be skipped unless the user separately approved and enabled it.

- [ ] **Step 4: Request final code review**

Review the complete range from the design commit `534cb25b0fb8166e49f3dfe5c56c9e9e16249e8b` to final HEAD. Resolve all Critical and Important findings and rerun affected tests.

- [ ] **Step 5: Record final state**

```powershell
git log --oneline --decorate --max-count=12
git status --short --branch
git remote -v
```

Expected: clean feature branch with `origin` still pointing to `https://github.com/Dragonfri/pgvector-rag-demo.git`. Push only after final review is clean.
