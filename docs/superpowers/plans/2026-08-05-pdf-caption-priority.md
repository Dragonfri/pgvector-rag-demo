# PDF CAPTION 우선 처리 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PDF 이미지·표의 실제 CAPTION을 태그 우선·좌표 fallback으로 추출하고, 구조화 청크와 기본 RAG 답변에서 AI Vision 설명보다 우선한다.

**Architecture:** `util/rag_captions.py`가 PDF 라이브러리와 독립적인 bbox 기반 보수적 매칭을 담당하고, `util/rag_pdf.py`가 PyMuPDF/pdfplumber의 레이아웃과 구조 태그를 이 공통 모델로 변환한다. 기존 `PdfElement.caption`을 통해 `util/rag_chunks.py`가 CAPTION 우선 청크를 만들며 DB 스키마는 바꾸지 않는다.

**Tech Stack:** Python 3.12, PyMuPDF 1.27.2.2, pdfplumber 0.11.9, `unittest`

## Global Constraints

- Tagged PDF의 직접 연결된 `Caption`을 좌표 후보보다 우선한다.
- 좌표 fallback은 이미지와 표의 위·아래를 동일하게 허용한다.
- `Figure`, `Fig.`, `그림`, `도`, `Table`, `표`, 번호 표현은 필수가 아니라 가산점이다.
- 같은 페이지의 번호 CAPTION과 객체 수가 같고 모든 순서쌍이 신뢰 기준을 통과하면 위→아래 순서로 일대일 연결한다.
- 번호 CAPTION에는 짧은 블록 가산점을 적용하지 않는다.
- 최고 후보의 신뢰도가 낮거나 후보가 모호하면 연결하지 않는다.
- 실제 CAPTION은 `content`와 `embedding_text`의 맨 앞에 둔다.
- 분할된 모든 표 청크에 같은 CAPTION을 반복한다.
- CAPTION이 없으면 기존 페이지·순번 fallback을 유지한다.
- CAPTION은 원래 페이지 본문에서 제거하지 않는다.
- DB migration과 기존 문서 자동 재처리는 하지 않는다.
- 기존 문서는 다시 업로드해야 새 동작이 적용된다.
- 외부 AI 및 네트워크 호출 없이 관련 테스트만 실행한다.
- 사용자 소유의 추적되지 않은 발표 문서, PDF, SVG는 수정하거나 커밋하지 않는다.

---

## 파일 구조

- Create `util/rag_captions.py`: bbox 모델, Tagged CAPTION 우선 연결, 보수적 좌표 매칭
- Create `tests/test_rag_captions.py`: 번호 없는 위·아래 후보, 태그 우선, 모호성·중복 거부 계약
- Modify `util/rag_pdf.py`: 이미지/표 bbox와 텍스트 후보 추출, PDF 구조 트리 CAPTION 변환
- Modify `tests/test_rag_pdf.py`: 실제 생성 PDF에서 이미지·표 CAPTION 및 fallback 확인
- Modify `util/rag_chunks.py`: 이미지·표 `content`/`embedding_text` CAPTION 우선 조립
- Modify `tests/test_rag_chunks.py`: CAPTION 선두 배치, 표 분할 반복, 길이 제한, fallback 확인
- Modify `util/rag_prompt.py`: CAPTION과 Vision이 충돌할 때 CAPTION 우선 규칙 추가
- Modify `tests/test_rag_prompt.py`: 기본 프롬프트의 소비자-visible 우선순위 계약
- Modify `README.md`, `docs/rag-demo-spec.md`: 새 업로드부터 적용되는 CAPTION 추출·우선순위 설명

---

### Task 1: 보수적 CAPTION 매처

**Files:**
- Create: `util/rag_captions.py`
- Create: `tests/test_rag_captions.py`

**Interfaces:**
- Produces: `BBox = tuple[float, float, float, float]`
- Produces: `CaptionTarget(key: tuple[str, int], kind: str, bbox: BBox)`
- Produces: `CaptionCandidate(key: int, text: str, bbox: BBox)`
- Produces: `TaggedCaption(kind: str, text: str, parent_bbox: BBox)`
- Produces: `match_captions(targets, candidates, tagged=()) -> dict[tuple[str, int], str]`

- [ ] **Step 1: 실패를 잡는 매칭 RED 테스트 작성**

`tests/test_rag_captions.py`에서 실제 dataclass 입력과 손으로 계산한 literal 결과를 사용한다. 다음 테스트가 각각 잘못된 방향 제한, 태그 무시, 모호한 본문 오인, 후보 중복 할당을 잡아야 한다.

```python
def test_matches_unlabeled_caption_above_or_below_for_both_kinds(self):
    targets = (
        CaptionTarget(("figure", 1), "figure", (50, 100, 250, 220)),
        CaptionTarget(("table", 1), "table", (300, 300, 550, 430)),
    )
    candidates = (
        CaptionCandidate(1, "실험 조건별 정확도 비교", (60, 225, 240, 239)),
        CaptionCandidate(2, "모델별 처리 시간 요약", (310, 280, 540, 294)),
    )
    self.assertEqual(
        match_captions(targets, candidates),
        {
            ("figure", 1): "실험 조건별 정확도 비교",
            ("table", 1): "모델별 처리 시간 요약",
        },
    )

def test_tagged_caption_wins_over_closer_geometric_candidate(self):
    target = CaptionTarget(("figure", 1), "figure", (50, 100, 250, 220))
    tagged = TaggedCaption("figure", "작성자가 지정한 설명", (45, 90, 255, 245))
    nearby = CaptionCandidate(1, "가까운 일반 문장", (60, 224, 240, 238))
    self.assertEqual(
        match_captions((target,), (nearby,), (tagged,)),
        {("figure", 1): "작성자가 지정한 설명"},
    )
```

모호성 테스트는 같은 target에 점수가 거의 같은 두 후보를 두고 빈 dict를 기대한다. 중복 테스트는 하나의 후보가 두 target에 적격이어도 더 높은 점수의 target 하나에만 할당되는지 확인한다.

- [ ] **Step 2: RED 확인**

Run:

```powershell
python -m unittest tests.test_rag_captions -v
```

Expected: `ModuleNotFoundError: No module named 'util.rag_captions'`.

- [ ] **Step 3: 최소 bbox 매처 구현**

`util/rag_captions.py`에 frozen dataclass와 다음 제한을 구현한다.

```python
MAX_VERTICAL_GAP = 48.0
MIN_HORIZONTAL_OVERLAP = 0.5
MAX_CAPTION_CHARS = 500
MIN_CAPTION_SCORE = 70.0
AMBIGUITY_MARGIN = 10.0
```

좌표는 `(x0, top, x1, bottom)`이다. 대상과 후보가 수직으로 분리되어 있고 gap이 48pt 이하이며, 작은 bbox 폭을 기준으로 가로 겹침이 0.5 이상일 때만 점수화한다. 점수는 `overlap * 50 + (1 - gap / 48) * 40`, label 없는 240자 이하 독립 블록에 `+10`, 대상 유형에 맞는 label/번호 패턴에 `+20`을 사용한다. 500자를 넘는 후보는 거부한다. 같은 유형의 번호 CAPTION 수와 대상 수가 같고 모든 순서쌍이 최소 점수를 넘으면 입력 배열 순서가 아니라 bbox의 위→아래 순서로 일대일 연결한 뒤 일반 모호성 판정을 적용한다.

Tagged CAPTION은 같은 kind이고 parent bbox가 target 면적의 50% 이상을 포함하는 대상이 정확히 하나일 때 먼저 예약한다. 좌표 후보는 남은 대상에만 적용한다. 대상별 1·2위 차이가 10 미만이면 거부하고, 하나의 후보를 여러 대상이 선택하면 더 높은 점수 하나만 유지하며 동점은 모두 거부한다.

- [ ] **Step 4: GREEN 확인 및 작은 리팩터링**

```powershell
python -m unittest tests.test_rag_captions -v
```

Expected: PASS. 점수 계산, bbox 교차, 텍스트 정규화는 이름 있는 private helper로 분리하되 새 동작은 추가하지 않는다.

- [ ] **Step 5: 커밋**

```powershell
git add util/rag_captions.py tests/test_rag_captions.py
git commit -m "feat: match PDF captions conservatively"
```

---

### Task 2: PDF 구조 태그와 위치 정보 연결

**Files:**
- Modify: `util/rag_pdf.py`
- Modify: `tests/test_rag_pdf.py`

**Interfaces:**
- Consumes: Task 1의 `CaptionTarget`, `CaptionCandidate`, `TaggedCaption`, `match_captions`
- Changes: `_extract_table_elements(raw_bytes) -> list[PdfElement]`가 `page.find_tables()`의 bbox와 `Table.extract()`을 사용
- Produces: 실제 CAPTION이 있으면 해당 `PdfElement.caption`, 없으면 기존 `Figure/Table N on page P`

- [ ] **Step 1: 생성 PDF 기반 RED 테스트 작성**

`tests/test_rag_pdf.py`에 PyMuPDF로 한 페이지짜리 fixture를 만든다. 이미지 바로 아래에는 label 없는 `실험 조건별 정확도 비교`, 선으로 그린 2x2 표 바로 아래에는 `모델별 처리 시간 요약`을 삽입한다. `extract_pdf()` 결과에서 다음 literal을 확인한다.

```python
figure = next(e for e in conversion.elements if e.source_type == "figure")
table = next(e for e in conversion.elements if e.source_type == "table")
self.assertEqual(figure.caption, "실험 조건별 정확도 비교")
self.assertEqual(table.caption, "모델별 처리 시간 요약")
self.assertIn("Caption: 실험 조건별 정확도 비교", conversion.markdown)
self.assertIn("Caption: 모델별 처리 시간 요약", conversion.markdown)
```

기존 무캡션 이미지 fixture에는 `Figure 1 on page 1`이 남는 assertion을 추가하고, 무캡션 표 fixture에는 `Table 1 on page 1`이 남는 assertion을 추가한다.

- [ ] **Step 2: RED 확인**

```powershell
python -m unittest tests.test_rag_pdf.RagPdfTest.test_extract_pdf_matches_unlabeled_image_and_table_captions tests.test_rag_pdf.RagPdfTest.test_extract_pdf_keeps_generated_caption_fallbacks -v
```

Expected: 실제 CAPTION 대신 생성 fallback이 반환되어 FAIL.

- [ ] **Step 3: Tagged CAPTION 추출 helper 구현**

pdfplumber `PDFStructTree(pdf, page)`를 순회해 `Figure`/`Table`의 직접 자식 `Caption`만 수집한다. CAPTION 텍스트는 `actual_text`, CAPTION의 MCID에 속한 `page.chars`를 `pdfplumber.utils.extract_text()`로 조립한 값, `stree.element_bbox(caption)` 영역 텍스트 순으로 사용한다. parent bbox와 함께 `TaggedCaption`으로 변환한다.

구조 트리 누락, 잘못된 MCID, bbox 계산 실패, 손상 태그 예외는 해당 페이지에서 빈 tuple을 반환한다. 이 optional enrichment 오류로 업로드를 실패시키지 않는다.

- [ ] **Step 4: 이미지 CAPTION 연결 구현**

PyMuPDF의 `page.get_image_rects(xref)`가 정확히 한 rect를 반환하는 이미지에 `CaptionTarget(("figure", image_index), "figure", bbox)`를 만든다. 같은 페이지 `page.get_text("blocks")`의 text block을 `CaptionCandidate`로 변환한다. 여러 rect에 반복 배치된 한 xref는 현재 asset 모델로 occurrence를 구별할 수 없으므로 좌표 target을 만들지 않고 fallback을 유지한다.

Task 1 매처 결과가 있으면 `PdfElement.caption`에 실제 CAPTION을 넣고, 없으면 정확히 `Figure {image_index} on page {page_index}`를 넣는다.

- [ ] **Step 5: 표 CAPTION 연결 구현**

기존 `page.extract_tables()` 대신 `page.find_tables()`를 사용한다. 각 `Table.bbox`로 target을 만들고 `Table.extract()` 결과를 기존 `_table_to_markdown()`에 전달한다. `page.extract_text_lines(return_chars=False)` 중 표 bbox 내부와 겹치는 줄은 후보에서 제외하고 나머지를 `CaptionCandidate`로 변환한다.

위·아래 후보를 같은 매처에 전달한다. 결과가 없으면 정확히 `Table {table_index} on page {page_index}`를 사용한다. 표 추출 라이브러리가 없을 때 빈 목록을 반환하는 기존 동작은 유지한다.

- [ ] **Step 6: GREEN 확인**

```powershell
python -m unittest tests.test_rag_captions tests.test_rag_pdf -v
```

Expected: PASS.

- [ ] **Step 7: 커밋**

```powershell
git add util/rag_pdf.py tests/test_rag_pdf.py
git commit -m "feat: extract PDF figure and table captions"
```

---

### Task 3: CAPTION 우선 이미지·표 청크

**Files:**
- Modify: `util/rag_chunks.py`
- Modify: `tests/test_rag_chunks.py`

**Interfaces:**
- Consumes: `PdfElement.caption`
- Preserves: `build_chunk_drafts(document: EnrichedDocument, chunk_size: int, sentence_overlap: int = 1) -> tuple[RagChunkDraft, ...]`
- Changes: figure/table `content`와 `embedding_text`의 첫 줄이 실제 CAPTION 또는 생성 fallback

- [ ] **Step 1: 이미지 우선순위 RED 테스트 작성**

실제 CAPTION, Markdown 이미지, Vision 분석, 페이지 본문을 가진 figure를 만들고 다음을 확인한다.

```python
self.assertTrue(figure.content.startswith("Caption: 문서 작성자의 성능 비교"))
self.assertTrue(figure.embedding_text.startswith("Caption: 문서 작성자의 성능 비교"))
self.assertLess(figure.embedding_text.index("문서 작성자의 성능 비교"), figure.embedding_text.index("AI 분석"))
```

CAPTION이 generic `Figure 2 on page 6`인 fixture는 해당 fallback이 첫 줄에 한 번만 나타나고 `chunk_size` 이하인지 확인한다.

- [ ] **Step 2: 분할 표 CAPTION RED 테스트 작성**

여러 행 표와 실제 CAPTION을 작은 `chunk_size`로 분할하고 모든 table draft에 대해 다음을 확인한다.

```python
self.assertGreater(len(table_drafts), 1)
self.assertTrue(all(d.content.startswith("Caption: 모델별 처리 시간") for d in table_drafts))
self.assertTrue(all(d.embedding_text.startswith("Caption: 모델별 처리 시간") for d in table_drafts))
self.assertTrue(all(len(d.content) <= chunk_size for d in table_drafts))
self.assertTrue(all(len(d.embedding_text) <= chunk_size for d in table_drafts))
```

기존 표 assertion은 첫 CAPTION/fallback 줄 다음에 동일한 Markdown header와 모든 원본 행이 순서대로 보존되는지 확인하도록 수정한다.

- [ ] **Step 3: RED 확인**

```powershell
python -m unittest tests.test_rag_chunks -v
```

Expected: CAPTION이 figure 뒤쪽 또는 embedding에만 있고 table에서 무시되어 FAIL.

- [ ] **Step 4: 이미지 조립 순서 구현**

`_GENERIC_FIGURE_CAPTION`과 새 `_GENERIC_TABLE_CAPTION`으로 실제 CAPTION과 fallback을 구분한다. figure는 CAPTION/fallback, 정제된 이미지 alt, Vision, 주변 본문 순으로 `content`와 `embedding_text`를 만든다. generic alt와 fallback이 같으면 한 번만 넣는다. `_bounded_text()`는 선두 CAPTION을 유지한다.

- [ ] **Step 5: 표 조립·분할 예산 구현**

`_build_table_drafts()`에서 caption line과 Markdown header를 고정 prefix로 사용한다. 실제 CAPTION은 `Caption: <text>`, generic fallback은 원문 그대로 쓴다. 각 row를 추가할 때 다음 두 길이를 모두 계산해 넘기 직전에 청크를 확정한다.

```python
content_candidate = "\n".join((*content_prefix, *current_rows, row))
embedding_candidate = "\n".join((caption_line, _table_embedding_text(header[0], [*current_rows, row])))
```

CAPTION line이 header와 함께 제한을 넘으면 CAPTION을 안전한 공백 경계에서 줄이되 첫 줄은 유지한다. 한 행이 긴 경우 기존 cell 분할 helper에 caption prefix 길이를 예산으로 전달한다.

- [ ] **Step 6: GREEN 확인**

```powershell
python -m unittest tests.test_rag_chunks -v
```

Expected: PASS.

- [ ] **Step 7: 커밋**

```powershell
git add util/rag_chunks.py tests/test_rag_chunks.py
git commit -m "feat: prioritize captions in multimodal chunks"
```

---

### Task 4: RAG 우선순위 규칙과 관련 검증

**Files:**
- Modify: `util/rag_prompt.py`
- Modify: `tests/test_rag_prompt.py`
- Modify: `README.md`
- Modify: `docs/rag-demo-spec.md`

**Interfaces:**
- Changes: `DEFAULT_RAG_SYSTEM_PROMPT`
- Preserves: custom `system_prompt`가 전달되면 그대로 사용하는 기존 계약

- [ ] **Step 1: 프롬프트 RED 테스트 작성**

문자열 상수 자체가 아니라 기본 프롬프트를 실제 `build_rag_messages()` 소비 경계로 전달해 우선순위 지시가 있는지 확인한다.

```python
messages = build_rag_messages("무엇을 보여줘?", [{"content": "Caption: 원문\nAI 분석: 보조 설명"}])
self.assertIn("CAPTION", messages[0]["content"])
self.assertIn("AI 이미지 분석보다 우선", messages[0]["content"])
```

custom prompt fixture는 `messages[0]["content"] == custom_prompt`를 계속 기대한다.

- [ ] **Step 2: RED 확인**

```powershell
python -m unittest tests.test_rag_prompt -v
```

Expected: 기본 시스템 프롬프트에 CAPTION 우선 지시가 없어 FAIL.

- [ ] **Step 3: 최소 프롬프트·문서 구현**

기본 프롬프트에 `문서 작성자가 제공한 CAPTION과 AI 이미지 분석이 충돌하면 CAPTION을 AI 이미지 분석보다 우선한다.`를 추가한다. README와 사양서에는 태그 우선·보수적 좌표 fallback, 분할된 표 청크의 CAPTION 반복, 기존 문서 재업로드 필요성을 간결하게 기록한다.

- [ ] **Step 4: 관련 검증 실행**

사용자와 합의한 범위만 fresh run한다.

```powershell
python -m unittest tests.test_rag_captions tests.test_rag_pdf tests.test_rag_chunks tests.test_rag_prompt -v
```

Expected: 모든 관련 테스트 PASS, 외부 AI/네트워크 호출 0회.

- [ ] **Step 5: 범위·diff 검토**

```powershell
git status --short
git diff --check
git diff -- util/rag_captions.py util/rag_pdf.py util/rag_chunks.py util/rag_prompt.py tests/test_rag_captions.py tests/test_rag_pdf.py tests/test_rag_chunks.py tests/test_rag_prompt.py README.md docs/rag-demo-spec.md
```

설계 범위 밖의 표 전체 집계, multi-page table grouping, DB schema, 사용자 소유 untracked 문서 변경이 없어야 한다.

- [ ] **Step 6: 커밋**

```powershell
git add util/rag_prompt.py tests/test_rag_prompt.py README.md docs/rag-demo-spec.md
git commit -m "docs: explain PDF caption priority"
```
