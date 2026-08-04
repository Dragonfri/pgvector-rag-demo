# 구조 인식 청킹과 멀티모달 검색 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PDF 구조를 보존한 깨끗한 청크를 저장하고, 검색된 그림 원본만 답변 LLM에 선택적으로 재첨부한다.

**Architecture:** OCR/Vision까지 완료된 `EnrichedDocument`의 PDF 요소를 `RagChunkDraft`로 변환하는 독립 청크 생성기를 추가한다. DB에는 검색용 텍스트와 구조 메타데이터를 additive migration으로 저장하고, 채팅에서는 검색 결과를 중복 제거한 뒤 그림 자산 최대 3개를 안전하게 로드해 텍스트 문맥과 함께 멀티모달 메시지로 전달한다.

**Tech Stack:** Python 3.12, FastAPI, OpenAI Python SDK 2.41.1, Pillow 12.3.0, PostgreSQL 16 + pgvector, PyMuPDF 1.26.7, `unittest`, Docker Compose

## Global Constraints

- HTML 주석, Markdown 이미지 URL, 내부 API 경로를 `embedding_text`에 넣지 않는다.
- 본문은 문장 경계로 나누고 직전 청크의 마지막 완전한 문장 1개만 overlap한다.
- 표는 행 경계로만 나누고 분할된 모든 청크에 헤더를 반복한다.
- 실제 이미지 하나는 정확히 하나의 `figure` 청크로 만든다.
- 검색된 고유 그림만 기본 최대 3개까지 답변 LLM에 첨부한다.
- 이미지 누락이나 변환 실패는 해당 이미지만 건너뛰고 텍스트 답변을 계속한다.
- 이미지 원본, Base64 데이터, API 키를 DB, 로그, API `sources`에 넣지 않는다.
- 기존 `rag_chunks` 행은 `chunk_type='text'`로 계속 검색 가능해야 한다.
- 기존 문서는 자동 재처리하지 않는다. 새 청킹은 재업로드한 문서부터 적용한다.
- 실제 OpenAI 호출은 명시적 승인 없이 테스트하지 않는다.
- 사용자 소유의 추적되지 않은 `docs/*.pdf`, `docs/*.svg`, 발표 문서는 수정하거나 커밋하지 않는다.

---

## 파일 구조

- Create `util/rag_chunks.py`: 구조형 청크 모델, 본문·표·OCR·그림 청크 생성
- Create `util/rag_images.py`: LLM 전송용 이미지 디코딩, 축소, MIME 변환
- Create `util/rag_retrieval.py`: 검색 결과 중복 제거와 그림 자산 선택·로드
- Create `docker/postgres/init/002_structured_chunks.sql`: 기존 DB용 additive migration
- Create `tests/test_rag_chunks.py`: 구조형 청킹 계약
- Create `tests/test_rag_images.py`: 이미지 준비 계약
- Create `tests/test_rag_retrieval.py`: 검색 중복 제거와 안전한 이미지 로드
- Modify `util/rag_ingestion.py`: 최종 PDF 요소를 `EnrichedDocument`에 보존하고 공용 이미지 준비 함수 사용
- Modify `db/rag.py`: 구조 메타데이터 저장 및 검색 반환
- Modify `docker/postgres/init/001_rag.sql`: 새 DB의 최종 스키마
- Modify `routers/rags.py`: 구조형 임베딩 저장과 멀티모달 채팅 연결
- Modify `util/rag_prompt.py`: 구조 출처와 이미지 대응 관계를 가진 메시지 구성
- Modify `util/rag_llm.py`: 멀티모달 message content 타입 허용
- Modify `.env.example`, `README.md`, `docs/rag-demo-spec.md`: 설정, migration, 재업로드 규칙
- Modify existing unit and PostgreSQL integration tests

---

### Task 1: 구조형 청크 생성기

**Files:**
- Create: `util/rag_chunks.py`
- Create: `tests/test_rag_chunks.py`
- Modify: `util/rag_ingestion.py`
- Modify: `tests/test_rag_ingestion.py`

**Interfaces:**
- Produces: `RagChunkDraft(content, embedding_text, chunk_type, page=None, image_index=None, asset_filename=None)`
- Produces: `build_chunk_drafts(document: EnrichedDocument, chunk_size: int, sentence_overlap: int = 1) -> tuple[RagChunkDraft, ...]`
- Changes: `EnrichedDocument(text, assets, processing, elements: tuple[PdfElement, ...] = ())`

- [ ] **Step 1: 본문 문장 경계 RED 테스트 작성**

`tests/test_rag_chunks.py`에 완전한 세 문장을 작은 `chunk_size`로 분리하고 다음을 검증한다.

```python
drafts = build_chunk_drafts(
    EnrichedDocument(
        text="First sentence. Second sentence is longer. Third sentence.",
        assets=(),
        processing=ProcessingSummary(),
    ),
    chunk_size=38,
    sentence_overlap=1,
)
self.assertTrue(all(draft.chunk_type == "text" for draft in drafts))
self.assertTrue(drafts[0].content.endswith("."))
self.assertIn("Second sentence is longer.", drafts[0].content)
self.assertTrue(drafts[1].content.startswith("Second sentence is longer."))
```

- [ ] **Step 2: 그림·표 구조 RED 테스트 작성**

PDF `EnrichedDocument.elements`에 text, table, figure, vision 요소를 넣고 다음을 검증한다.

```python
figure = next(draft for draft in drafts if draft.chunk_type == "figure")
self.assertEqual(figure.page, 6)
self.assertEqual(figure.image_index, 2)
self.assertEqual(figure.asset_filename, "page-0006-image-002.png")
self.assertIn("CE versus TTS", figure.embedding_text)
self.assertNotIn("<!-- source_type", figure.embedding_text)
self.assertNotIn("/rags/documents/", figure.embedding_text)
self.assertEqual(len([d for d in drafts if d.chunk_type == "figure"]), 1)
```

긴 표는 두 청크 이상으로 분리하고 모든 `content`가 같은 Markdown 헤더로 시작하며 행 중간에서 잘리지 않는지 검증한다.

- [ ] **Step 3: RED 확인**

Run:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_chunks -v
```

Expected: `util.rag_chunks`가 없어 import failure.

- [ ] **Step 4: `EnrichedDocument`가 최종 요소를 보존하도록 구현**

```python
@dataclass(frozen=True)
class EnrichedDocument:
    text: str
    assets: tuple[PdfAsset, ...]
    processing: ProcessingSummary
    elements: tuple[PdfElement, ...] = ()
```

TXT/Markdown는 `elements=()`, PDF는 기존 요소와 성공한 OCR/Vision 요소를 합쳐 정렬한 tuple을 반환한다.

- [ ] **Step 5: 구조형 청크 생성기 구현**

`util/rag_chunks.py`에 dataclass와 다음 public 함수를 구현한다.

```python
ALLOWED_CHUNK_TYPES = {"text", "table", "ocr", "figure"}

@dataclass(frozen=True)
class RagChunkDraft:
    content: str
    embedding_text: str
    chunk_type: str
    page: int | None = None
    image_index: int | None = None
    asset_filename: str | None = None

def build_chunk_drafts(
    document: EnrichedDocument,
    chunk_size: int,
    sentence_overlap: int = 1,
) -> tuple[RagChunkDraft, ...]:
    if chunk_size <= 0:
        raise ValueError("chunk_size는 1 이상이어야 합니다.")
    if sentence_overlap < 0:
        raise ValueError("sentence_overlap은 0 이상이어야 합니다.")
    if not document.elements:
        return tuple(_build_text_drafts(document.text, chunk_size, sentence_overlap))
    return tuple(_build_pdf_drafts(document, chunk_size, sentence_overlap))
```

private `_build_text_drafts`는 문장 packing과 1문장 overlap을, `_build_pdf_drafts`는 유형별 grouping을 담당한다. 표 helper는 Markdown header와 완전한 row 목록을 받은 뒤 헤더를 포함한 현재 조각이 `chunk_size`를 넘기 직전에 새 조각을 시작한다. 그림은 `(page, image_index)`로 figure와 vision을 결합하고, 같은 페이지 text의 마지막 600자를 주변 문맥으로 사용한다. generic caption `Figure N on page N`은 `embedding_text`에서 제외한다. 자산은 같은 `(page, image_index)`를 가진 `PdfAsset.filename`으로 연결한다.

- [ ] **Step 6: 집중·회귀 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_chunks tests.test_rag_ingestion tests.test_rag_pdf tests.test_rag_text -v
```

Expected: PASS.

- [ ] **Step 7: 커밋**

```powershell
git add util/rag_chunks.py util/rag_ingestion.py tests/test_rag_chunks.py tests/test_rag_ingestion.py
git commit -m "feat: build structure-aware RAG chunks"
```

---

### Task 2: 구조형 청크 DB 스키마와 저장 계약

**Files:**
- Modify: `docker/postgres/init/001_rag.sql`
- Create: `docker/postgres/init/002_structured_chunks.sql`
- Modify: `db/rag.py`
- Modify: `tests/test_rag_db.py`
- Modify: `tests/test_deployment_config.py`

**Interfaces:**
- Consumes chunk dictionaries with `content`, `embedding_text`, `chunk_type`, `page`, `image_index`, `asset_filename`, `embedding`.
- Changes `search_chunks(user_uuid, query_embedding, top_k)` rows to include the five new non-vector fields.

- [ ] **Step 1: 스키마·저장 RED 테스트 작성**

`tests/test_deployment_config.py`에서 두 SQL 파일 모두 다음 컬럼을 정의하는지 검증한다.

```sql
embedding_text text
chunk_type text NOT NULL DEFAULT 'text'
page integer
image_index integer
asset_filename text
```

`tests/test_rag_db.py`의 fake cursor로 INSERT parameter에 구조 필드가 전달되고 검색 SELECT에 새 컬럼이 포함되는지 검증한다.

- [ ] **Step 2: RED 확인**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_db tests.test_deployment_config -v
```

Expected: 새 컬럼과 INSERT 계약이 없어 FAIL.

- [ ] **Step 3: 초기 스키마와 idempotent migration 구현**

`001_rag.sql`의 `rag_chunks` 최종 정의에 컬럼을 추가한다. `002_structured_chunks.sql`은 기존 볼륨에서 실행 가능하도록 정확히 다음 형태의 `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`를 사용한다.

```sql
ALTER TABLE rag_chunks
    ADD COLUMN IF NOT EXISTS embedding_text text,
    ADD COLUMN IF NOT EXISTS chunk_type text NOT NULL DEFAULT 'text',
    ADD COLUMN IF NOT EXISTS page integer,
    ADD COLUMN IF NOT EXISTS image_index integer,
    ADD COLUMN IF NOT EXISTS asset_filename text;
```

- [ ] **Step 4: repository 저장·검색 구현**

INSERT는 `content, embedding_text, chunk_type, page, image_index, asset_filename, embedding`을 저장한다. 검색 SELECT는 동일 메타데이터를 반환한다. 기존 테스트 fixture가 구조 필드를 생략하면 `embedding_text=content`, `chunk_type='text'`, 나머지는 `None`으로 정규화해 호환한다.

- [ ] **Step 5: 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_db tests.test_deployment_config -v
```

Expected: PASS.

- [ ] **Step 6: 커밋**

```powershell
git add docker/postgres/init/001_rag.sql docker/postgres/init/002_structured_chunks.sql db/rag.py tests/test_rag_db.py tests/test_deployment_config.py
git commit -m "feat: store structured RAG chunk metadata"
```

---

### Task 3: 업로드에서 정제 임베딩 저장

**Files:**
- Modify: `routers/rags.py`
- Modify: `tests/test_rag_router.py`
- Modify: `.env.example`

**Interfaces:**
- Consumes: `build_chunk_drafts(enriched, chunk_size, sentence_overlap)`.
- Produces DB chunk dictionaries matching Task 2.
- Adds: `RAG_CHUNK_OVERLAP_SENTENCES=1`.

- [ ] **Step 1: 업로드 RED 테스트 작성**

fake `EnrichedDocument`와 두 `RagChunkDraft`를 사용한다. `create_embedding`이 `content`가 아니라 `embedding_text`로 호출되고 DB INSERT에 구조 필드가 전달되는지 검증한다.

```python
self.assertEqual(
    [call.args[0] for call in embedding.call_args_list],
    ["clean body", "chart accuracy latency"],
)
self.assertEqual(insert_document.call_args.kwargs["chunks"][1]["chunk_type"], "figure")
self.assertEqual(insert_document.call_args.kwargs["chunks"][1]["asset_filename"], "page-0002-image-001.png")
```

- [ ] **Step 2: RED 확인**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_router -v
```

Expected: router가 `split_text(enriched.text, chunk_size=chunk_size, overlap=overlap)`를 호출해 FAIL.

- [ ] **Step 3: 구조형 업로드 연결 구현**

`_create_document`는 `build_chunk_drafts`를 호출하고 각 draft의 `embedding_text`로 임베딩한다. 기존 `RAG_CHUNK_OVERLAP` 대신 `_get_int_env("RAG_CHUNK_OVERLAP_SENTENCES", 1)`을 전달한다. 값이 음수이면 500 오류가 아니라 명확한 설정 `ValueError`가 발생하도록 builder가 검증한다.

- [ ] **Step 4: 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_router tests.test_rag_chunks -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: 전체 PASS, PostgreSQL opt-in 테스트만 skip.

- [ ] **Step 5: 커밋**

```powershell
git add routers/rags.py tests/test_rag_router.py .env.example
git commit -m "feat: embed clean structured chunks on upload"
```

---

### Task 4: 검색 결과 중복 제거

**Files:**
- Create: `util/rag_retrieval.py`
- Create: `tests/test_rag_retrieval.py`
- Modify: `routers/rags.py`
- Modify: `tests/test_rag_router.py`

**Interfaces:**
- Produces: `deduplicate_chunks(chunks: list[dict], limit: int) -> list[dict]`.
- Figure identity: `(document_id, page, image_index)` when all metadata exists.
- Legacy/text identity: normalized content fingerprint.

- [ ] **Step 1: 중복 제거 RED 테스트 작성**

같은 그림의 유사도 `0.91`, `0.83` 두 행과 서로 다른 본문 행을 입력하고 높은 순위 그림 하나만 남는지 검증한다. 텍스트는 공백 정규화 후 내용이 동일한 경우 높은 순위 하나만 남긴다. 결과 순서는 입력 유사도 순서를 유지한다.

- [ ] **Step 2: RED 확인**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_retrieval -v
```

Expected: module import failure.

- [ ] **Step 3: 최소 구현 및 검색 연결**

DB에는 `top_k * 3` 후보를 요청하되 최소 15, 최대 50으로 제한한다. `_search`와 `_chat` 모두 `deduplicate_chunks(candidates, top_k)` 결과를 사용한다. user UUID 필터는 DB query에 그대로 유지한다.

- [ ] **Step 4: 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_retrieval tests.test_rag_router tests.test_rag_db -v
```

Expected: PASS.

- [ ] **Step 5: 커밋**

```powershell
git add util/rag_retrieval.py tests/test_rag_retrieval.py routers/rags.py tests/test_rag_router.py
git commit -m "feat: deduplicate structured retrieval results"
```

---

### Task 5: 공용 이미지 준비와 안전한 자산 로드

**Files:**
- Create: `util/rag_images.py`
- Create: `tests/test_rag_images.py`
- Modify: `util/rag_ingestion.py`
- Modify: `tests/test_rag_ingestion.py`
- Modify: `util/rag_retrieval.py`
- Modify: `tests/test_rag_retrieval.py`

**Interfaces:**
- Produces: `PreparedImage(content: bytes, content_type: str)`.
- Produces: `prepare_image_for_model(content: bytes, max_side: int) -> PreparedImage`.
- Produces: `RagImageInput(label, source_number, content, content_type)`.
- Produces: `load_retrieved_images(chunks, max_images, max_side) -> tuple[RagImageInput, ...]`.

- [ ] **Step 1: 이미지 준비 RED 테스트 작성**

투명 PNG는 PNG/RGBA로 유지하고 불투명 이미지는 JPEG quality 90으로 변환하며, 긴 변 3000px 이미지를 2048px로 축소하는지 검증한다. `max_side <= 0`은 `ValueError`여야 한다.

- [ ] **Step 2: 자산 로드 RED 테스트 작성**

검색 결과에 동일 그림 두 개, text 하나, 누락 파일 그림 하나를 넣는다. `get_document_asset_path`를 patch해 유효한 고유 그림만 최대 개수만큼 읽고, 누락 파일은 예외 없이 건너뛰며 raw bytes가 결과 문자열 표현에 노출되지 않는지 검증한다.

- [ ] **Step 3: RED 확인**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_images tests.test_rag_retrieval -v
```

Expected: 새 public interface가 없어 FAIL.

- [ ] **Step 4: 공용 이미지 준비 구현 및 ingestion 재사용**

기존 `rag_ingestion._prepare_image` 로직을 `rag_images.prepare_image_for_model`로 이동한다. ingestion은 반환된 `PreparedImage`를 Vision analyzer에 전달한다. Pillow 예외는 호출자가 분류하게 유지한다.

- [ ] **Step 5: 검색 이미지 로더 구현**

`load_retrieved_images`는 `chunk_type == "figure"`, UUID document ID, 단일 파일명, 존재하는 파일 조건을 통과한 결과만 유사도 순으로 처리한다. label은 `IMG1`, `IMG2`로 만들고 `source_number`는 최종 sources의 1-based 위치다.

- [ ] **Step 6: 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_images tests.test_rag_retrieval tests.test_rag_ingestion -v
```

Expected: PASS.

- [ ] **Step 7: 커밋**

```powershell
git add util/rag_images.py tests/test_rag_images.py util/rag_retrieval.py tests/test_rag_retrieval.py util/rag_ingestion.py tests/test_rag_ingestion.py
git commit -m "feat: prepare retrieved images for LLM input"
```

---

### Task 6: 멀티모달 RAG 프롬프트와 채팅 연결

**Files:**
- Modify: `util/rag_prompt.py`
- Modify: `tests/test_rag_prompt.py`
- Modify: `util/rag_llm.py`
- Modify: `tests/test_rag_llm.py`
- Modify: `routers/rags.py`
- Modify: `tests/test_rag_router.py`
- Modify: `.env.example`

**Interfaces:**
- Changes: `build_rag_messages(question, chunks, system_prompt=None, max_context_chars=3000, images: tuple[RagImageInput, ...] = ()) -> list[dict[str, object]]`.
- Changes: `create_chat_completion(messages: list[dict[str, object]], client=None) -> str`.
- Adds exact defaults: `RAG_CHAT_ATTACH_IMAGES=true`, `RAG_CHAT_MAX_IMAGES=3`, `RAG_CHAT_MAX_IMAGE_SIDE=2048`.

- [ ] **Step 1: 멀티모달 prompt RED 테스트 작성**

그림 source 1개와 `RagImageInput(label="IMG1", source_number=1, content=b"png", content_type="image/png")`를 전달하고 user message content가 text part 다음 `image_url` part를 포함하는지 검증한다.

```python
self.assertEqual(messages[1]["content"][0]["type"], "text")
self.assertIn("[IMG1]은 [S1]의 원본 이미지", messages[1]["content"][0]["text"])
self.assertEqual(messages[1]["content"][1]["image_url"]["detail"], "high")
self.assertTrue(messages[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
```

문자열화한 exception과 API sources에는 Base64가 없다는 회귀 테스트도 추가한다.

- [ ] **Step 2: 채팅 설정·흐름 RED 테스트 작성**

이미지 첨부 활성화 시 `_chat`이 deduplicated chunks로 `load_retrieved_images`를 호출하고 images를 prompt builder에 전달하는지 검증한다. 비활성화 시 loader를 호출하지 않는다. loader가 빈 tuple을 반환해도 텍스트 답변은 생성한다.

- [ ] **Step 3: RED 확인**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_prompt tests.test_rag_llm tests.test_rag_router -v
```

Expected: prompt가 문자열 content만 지원해 FAIL.

- [ ] **Step 4: 멀티모달 prompt 구현**

sources는 `[S1]` 형식으로 `문서`, `유형`, `페이지`, `이미지`, `유사도`를 표기한다. 이미지가 없으면 기존 문자열 user content를 유지해 호환한다. 이미지가 있으면 OpenAI Chat Completions의 text/image_url part 배열을 사용한다. Base64는 메시지 객체 안에서만 생성한다.

- [ ] **Step 5: 채팅 연결과 엄격한 환경 설정 구현**

boolean은 정확히 `true`/`false`, 개수와 최대 변은 양의 정수만 허용한다. `_chat`은 검색·중복 제거 후 설정이 활성화된 경우 이미지를 로드하고 메시지를 만든다. `sources` 반환값에는 bytes, data URL을 추가하지 않는다.

- [ ] **Step 6: 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_rag_prompt tests.test_rag_llm tests.test_rag_router tests.test_rag_retrieval -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: 전체 PASS, 외부 호출 없음.

- [ ] **Step 7: 커밋**

```powershell
git add util/rag_prompt.py tests/test_rag_prompt.py util/rag_llm.py tests/test_rag_llm.py routers/rags.py tests/test_rag_router.py .env.example
git commit -m "feat: attach retrieved figures to RAG answers"
```

---

### Task 7: 문서화, PostgreSQL migration, 종단 검증

**Files:**
- Modify: `README.md`
- Modify: `docs/rag-demo-spec.md`
- Modify: `tests/test_deployment_config.py`
- Modify: `tests/test_rag_integration.py`

**Interfaces:**
- Documents and verifies Tasks 1-6 as one deployable workflow.

- [ ] **Step 1: 문서 계약 RED 테스트 작성**

README와 사양서가 다음을 포함하는지 검증한다.

- 구조형 청크 유형과 문장 overlap
- URL/HTML metadata 임베딩 제외
- `RAG_CHAT_ATTACH_IMAGES`, `RAG_CHAT_MAX_IMAGES`, `RAG_CHAT_MAX_IMAGE_SIDE`
- 기존 볼륨 migration 명령
- 기존 문서는 재업로드해야 한다는 점
- 관련 그림만 외부 LLM에 전송될 수 있다는 보안 설명

- [ ] **Step 2: PostgreSQL integration 확장**

fake Vision analyzer와 fake chat completion을 사용해 PDF 업로드 후 DB의 `chunk_type='figure'`, `asset_filename IS NOT NULL`, 깨끗한 `embedding_text`를 확인한다. 검색 API sources에 metadata가 있고, `_chat`이 선택한 그림 bytes를 prompt에 전달했다는 증거를 fake completion에서 검증한다. 실제 OpenAI 호출은 하지 않는다.

- [ ] **Step 3: 문서 구현**

기존 볼륨 migration 명령을 정확히 기록한다.

```powershell
docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -f /docker-entrypoint-initdb.d/002_structured_chunks.sql
```

사용자별 DB 이름/사용자가 다르면 `.env`의 `RAG_DB_USER`, `RAG_DB_NAME` 값으로 바꿔야 한다고 설명한다.

- [ ] **Step 4: 전체 비통합 테스트 실행**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: PASS, PostgreSQL와 live OpenAI opt-in 테스트만 skip.

- [ ] **Step 5: 임시 PostgreSQL에서 migration·통합 테스트 실행**

사용 중인 8000/15432 서비스는 중단하지 않는다.

```powershell
$env:RAG_DB_PORT = "26432"
$env:RAG_DB_PASSWORD = "rag-structured-integration-password"
$env:RAG_RUN_INTEGRATION = "1"
docker compose -p rag-structured-integration up -d rag-postgres
.\.venv\Scripts\python.exe -m unittest tests.test_rag_integration.RagPostgresqlIntegrationTest -v
docker compose -p rag-structured-integration down -v --remove-orphans
Remove-Item Env:RAG_RUN_INTEGRATION
```

Expected: PASS and temporary resources removed.

- [ ] **Step 6: 현재 사용자 DB migration 실행**

먼저 사용자 승인을 받은 뒤 현재 15432 DB에 `002_structured_chunks.sql`을 실행한다. DDL은 additive이며 데이터 삭제가 없어야 한다. 다음 query로 컬럼 존재를 확인한다.

```sql
SELECT column_name
FROM information_schema.columns
WHERE table_name = 'rag_chunks'
  AND column_name IN ('embedding_text', 'chunk_type', 'page', 'image_index', 'asset_filename')
ORDER BY column_name;
```

- [ ] **Step 7: 서버 재시작과 로컬 smoke test**

현재 서버 프로세스만 최신 코드로 재시작하고 다음을 확인한다.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/rags/documents
Invoke-WebRequest http://127.0.0.1:8000/demo/rag -UseBasicParsing
```

Expected: JSON/HTTP 200. 실제 OpenAI 호출을 유발하는 PDF 업로드와 chat은 사용자 승인 없이 실행하지 않는다.

- [ ] **Step 8: 최종 보안·노이즈 검사**

```powershell
rg -n "OPENAI_API_KEY=sk-|data:image/.+base64" . --glob '!\.env' --glob '!tests/**' --glob '!docs/*.svg'
```

Expected: 실제 키와 생성된 Base64 literal 없음. 테스트 fixture와 런타임 data URL 생성 코드만 허용한다.

- [ ] **Step 9: 커밋**

```powershell
git add README.md docs/rag-demo-spec.md tests/test_deployment_config.py tests/test_rag_integration.py
git commit -m "docs: explain structured multimodal retrieval"
```

- [ ] **Step 10: 최종 리뷰와 푸시**

설계 시작 commit `b0ff818`부터 최종 HEAD까지 독립 리뷰한다. Critical/Important 문제를 모두 수정하고 전체 테스트를 재실행한 뒤 현재 `main`을 `origin/main`에 push한다. 사용자 소유의 untracked 문서는 포함하지 않는다.
