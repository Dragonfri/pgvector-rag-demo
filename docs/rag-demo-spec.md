# pgvector RAG 데모 사양

## 1. 목적과 범위

이 프로젝트는 사용자가 문서를 업로드하고 질문하면, 저장된 문서에서 관련 내용을 검색해 LLM 답변에 반영하는 독립 실행형 RAG 데모다.

현재 범위는 TXT, Markdown, PDF의 텍스트 변환, PDF 표와 내장 이미지 추출, 저텍스트 PDF 페이지 OCR, 선별된 이미지의 Vision 분석, 문자 기반 청킹, OpenAI 임베딩 생성, pgvector 검색, LLM 답변 생성, 출처 청크 표시다. 사용자 인증과 권한 검증, 로컬 OCR 엔진, 비동기 작업 큐, 기존 문서 일괄 재처리는 포함하지 않는다.

## 2. 실행 구조

기본 개발 환경에서는 FastAPI를 로컬 가상 환경에서 실행하고 PostgreSQL만 Docker Compose로 실행한다.

```text
브라우저 UI (http://127.0.0.1:8000/demo/rag)
    -> FastAPI (로컬 .venv, 포트 8000)
        -> PostgreSQL 16 + pgvector (Docker, 호스트 포트 15432)
        -> 로컬 이미지 자산 디렉터리 (data/rag-assets)
        -> OpenAI OCR/Vision API (선별된 PDF 대상만)
        -> OpenAI Embedding API
        -> OpenAI 또는 OpenAI 호환 LLM API
```

`docker compose up -d --build`를 사용하면 `rag-api`와 `rag-postgres`를 함께 실행할 수 있다. 이 경우 `rag-api`는 Compose 네트워크에서 `rag-postgres:5432`로 DB에 연결한다. 로컬 FastAPI 실행에서는 `.env`의 기본값인 `RAG_DB_HOST=127.0.0.1`, `RAG_DB_PORT=15432`를 사용한다. Compose가 노출하는 API와 DB 포트는 기본적으로 `127.0.0.1`에만 바인딩한다.

PDF OCR/Vision, 임베딩 생성, LLM 답변 생성은 각각 별도 API 호출이다. OCR/Vision과 답변 생성이 기본적으로 같은 모델 이름을 사용하더라도 `RAG_VISION_MODEL`과 `LLM_MODEL_NAME`은 독립 설정이다.

## 3. 문서 등록과 변환

문서 업로드 API는 `.txt`, `.md`, `.pdf` 파일만 받는다. TXT와 Markdown은 UTF-8 또는 UTF-8 BOM 텍스트로 읽고 줄바꿈을 정규화한다. 빈 문서와 지원하지 않는 확장자 또는 MIME 형식은 거부한다.

PDF는 PyMuPDF로 페이지 텍스트와 내장 이미지를 추출하고, pdfplumber로 표를 추출해 Markdown으로 변환한다. 저텍스트 페이지는 OCR 후보로 렌더링하고, 기준을 통과한 내장 이미지는 Vision 후보로 선별한다. 성공한 OCR 본문과 Vision의 설명·문자·표·수식은 기존 요소와 합쳐 Markdown, 청크, 임베딩, 검색 문맥에 포함한다. 추출 이미지는 `data/rag-assets/{document_id}`에 저장되고, 변환 Markdown은 `/rags/documents/{document_id}/assets/{filename}` URL로 이미지를 참조한다.

표, 다단 레이아웃, 각주, 수식은 로컬 추출기나 모델 결과에 따라 순서와 구조가 달라질 수 있다. 모델에는 이미지에서 직접 확인할 수 있는 정보만 요청하고, 읽을 수 없는 내용을 추측하지 않도록 한다. OCR/Vision 실패 메시지, API 예외 내용, Base64 이미지 데이터는 Markdown에 넣지 않는다.

원본 TXT, Markdown, PDF 바이너리는 DB에 저장하지 않는다. DB에는 변환된 Markdown과 검색용 청크만 저장한다.

## 4. PDF 줄바꿈과 Markdown 변환 규칙

PDF 추출 텍스트는 레이아웃 정보가 제한된 상태에서 다음 규칙으로 정규화한다.

- 일반 본문 줄이 문장 종결 부호 없이 이어지면 공백 하나로 합친다.
- 영문 단어가 하이픈으로 분리되고 다음 줄이 소문자로 시작하면 하이픈과 줄바꿈을 제거한다.
- soft hyphen(`U+00AD`)으로 분리된 단어는 이어 붙인다.
- 빈 줄, 문장 종결 부호, 알려진 섹션 제목, 번호가 붙은 섹션 제목, Markdown 구조, 코드 블록, 표시 수식은 줄 경계로 보존한다.

이 규칙은 레이아웃 정보가 없는 추출 텍스트에 적용되는 휴리스틱이다. 복잡한 다단 레이아웃, 표, 각주, 강조, 복합 수식은 완전하게 복원되지 않을 수 있다. 변환 결과는 문서 미리보기에서 확인한다.

정규화는 문서를 업로드할 때 한 번만 적용된다. 이미 저장된 문서는 자동으로 다시 변환되지 않으므로 규칙 변경 후에는 문서를 다시 업로드해야 한다.

## 5. 청킹과 임베딩

- `RAG_CHUNK_SIZE=1000`은 바이트나 토큰이 아닌 Python 문자 수 기준이다.
- TXT와 Markdown, PDF 본문과 OCR 요소는 문장 경계에서 나누며, `RAG_CHUNK_OVERLAP_SENTENCES=1`은 다음 청크에 이전 청크의 마지막 문장을 문장 단위 overlap으로 포함한다.
- PDF 표는 `chunk_type=table`로 저장하며, 분할된 각 청크에 표 머리글과 실제 CAPTION을 반복한다.
- PDF 그림과 Vision 결과는 `chunk_type=figure` 하나로 합친다. `page`, `image_index`, `asset_filename`으로 그림 자산을 연결하고, 같은 페이지의 본문과 비일반 그림 제목, Vision 설명을 검색 문맥에 사용한다.
- 이미지·표 CAPTION은 Tagged PDF의 직접 연결된 `Caption`을 먼저 사용한다. 구조 연결이 없으면 객체 위·아래의 가까운 텍스트를 거리와 가로 겹침으로 보수적으로 매칭하고, 후보가 없거나 모호하면 페이지와 이미지/표 순번 fallback을 사용한다.
- 실제 CAPTION은 `content`와 `embedding_text`의 맨 앞에 두며 Vision 설명보다 먼저 보존한다. 기본 RAG 프롬프트에서도 문서 CAPTION과 AI 이미지 분석이 충돌하면 CAPTION을 우선한다.
- `content`와 `embedding_text`는 Markdown 이미지 목적지, 참조 정의, 내부 자산 URL, `<!-- ... -->` HTML 메타데이터를 제거하고 의미 있는 대체 텍스트와 캡션, OCR/Vision 설명을 유지한다. 저장, 검색 API 출처, LLM 텍스트 문맥 경계에서 같은 정제를 반복한다.
- 청크 크기보다 긴 한 문장은 공백 경계에서 나누며, 공백 없는 긴 토큰은 청크 크기로 제한해 나눈다. 일반 문장 청크는 직전 청크의 완전한 마지막 문장 하나만 overlap한다.
- 표 `content`는 읽을 수 있는 Markdown을 유지하고, 표 `embedding_text`는 Markdown 파이프와 구분선이 없는 `열 이름: 값` 행 중심 일반 텍스트다.
- 기본 임베딩 모델은 OpenAI `text-embedding-3-small`이다.
- 임베딩 차원은 1536이며 DB의 `embedding` 열은 `vector(1536)`으로 고정되어 있다.
- 문서 업로드 시 각 청크에 대해 임베딩 API를 순차 호출한다.

임베딩에는 `OPENAI_API_KEY`가 필요하다. 응답 벡터 길이가 `OPENAI_EMBEDDING_DIMENSIONS`와 일치하지 않으면 저장을 중단한다.

## 6. 데이터 저장

### `rag_documents`

문서 ID, `user_uuid`, 제목, 파일 이름, MIME 형식, 변환된 Markdown, 생성 시각을 저장한다. 원본 파일 바이너리는 저장하지 않는다.

### `rag_chunks`

청크 ID, 문서 ID, 청크 순번, 청크 본문, `embedding_text`, `chunk_type`, `page`, `image_index`, `asset_filename`, 1536차원 임베딩, 생성 시각을 저장한다. 코사인 거리 검색용 IVFFlat 인덱스를 사용한다. 문서가 삭제되면 연결된 청크는 `ON DELETE CASCADE`로 삭제되지만, 현재 문서 삭제 API는 제공하지 않는다.

### 로컬 이미지 자산

- 기본 저장 위치는 `data/rag-assets/{document_id}`다.
- 파일 이름은 `page-0001-image-001.png`처럼 페이지와 이미지 순번을 사용한다.
- DB 저장 전 자산 파일을 만들고 DB 저장이 실패하면 해당 문서의 자산 디렉터리를 제거한다.
- DB 행을 수동으로 삭제해도 자산 디렉터리는 자동 삭제되지 않는다.

운영 환경에서는 원본 및 변환 문서와 이미지를 비공개 객체 스토리지에 저장하고, DB에는 파일 위치, 상태, 검색용 청크를 저장하는 구성을 권장한다. 현재 구현은 데모와 로컬 개발 목적이다.

## 7. 검색과 답변 생성

```text
사용자 질문
-> 질문을 임베딩 모델로 벡터화
-> 같은 user_uuid 범위에서 코사인 유사도 상위 청크 검색
-> 최대 3000문자의 참고 문맥 구성
-> 시스템 프롬프트, 참고 문맥, 사용자 질문을 LLM에 전달
-> 답변과 실제 검색 청크를 반환
```

- 기본 검색 개수는 `RAG_TOP_K=5`이며 요청별 최대값은 20이다.
- similarity threshold와 reranker는 없다. 관련성이 낮은 청크도 상위 결과에 포함될 수 있다.
- LLM 문맥은 `RAG_CONTEXT_MAX_CHARS=3000`으로 자른다. 이 한도 때문에 청크 중간이 잘릴 수 있다.
- 시스템 프롬프트는 검색된 참고 문맥을 우선 사용하고, 문맥에 없는 내용과 읽을 수 없는 차트의 축, 레이블, 값을 추측하지 말며, 답변을 한국어로 간결하게 작성하도록 지시한다.
- `/rags/search`와 `/rags/chat`의 `sources`는 청크 본문과 함께 `chunk_type`, 페이지와 이미지 메타데이터, `asset_filename`을 반환한다.
- `RAG_CHAT_ATTACH_IMAGES=true`이면 `chunk_type=figure`인 검색 결과 중 선택된 검색 그림만 LLM에 전송한다. 기본값은 OpenAI의 정확한 HTTPS 호스트에서만 전송하고, 다른 호환 서버는 `RAG_CHAT_ALLOW_CUSTOM_VISION=true`를 명시해야 한다. 선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있다.
- 첨부할 그림 수는 `RAG_CHAT_MAX_IMAGES=3`, 긴 변은 `RAG_CHAT_MAX_IMAGE_SIDE=2048`로 제한한다. 그림 바이트는 모델 요청에서 data URL이 되므로, 검색 결과가 아닌 자산이나 원본 PDF는 전송하지 않는다.

`LLM_BASE_URL`이 `https` 스킴과 정확히 `api.openai.com` 호스트를 모두 만족하면 `max_completion_tokens`를 사용한다. 그 밖의 OpenAI 호환 서버에는 `max_tokens`를 사용한다.

## 8. API

| Method | 경로 | 역할 |
| --- | --- | --- |
| `GET` | `/` | 데모 UI 경로를 반환 |
| `GET` | `/demo/rag` | 데모 UI |
| `GET` | `/rags/documents` | 문서 목록. 선택적 `user_uuid` 쿼리로 필터링 |
| `GET` | `/rags/documents/{id}/preview` | `user_uuid` 쿼리를 받아 변환 Markdown 조회 |
| `GET` | `/rags/documents/{id}/assets/{filename}` | 추출 이미지 조회 |
| `POST` | `/rags/documents` | `user_uuid`, `title`, `file` 폼 데이터로 문서 변환, 청킹, 임베딩, 저장 |
| `POST` | `/rags/search` | 질문과 가까운 청크만 조회 |
| `POST` | `/rags/chat` | 벡터 검색 후 LLM 답변과 출처 청크 반환 |

`/rags/search` 요청 본문은 `user_uuid`, `query`, 선택적 `top_k`다. `/rags/chat` 요청 본문은 `user_uuid`, `question`, 선택적 `top_k`다. 두 요청의 `top_k`는 1에서 20 사이여야 한다. 검색 결과가 없는 채팅 요청은 오류를 반환한다.

`POST /rags/documents`가 성공하면 기존 `document`와 함께 요청에서만 사용하는 `processing`을 반환한다. `processing`은 DB에 별도 저장하지 않는다.

```json
{
  "document": {
    "document_id": "문서 UUID"
  },
  "processing": {
    "ocr_candidates": 4,
    "ocr_succeeded": 3,
    "vision_candidates": 10,
    "vision_succeeded": 8,
    "skipped_small_images": 5,
    "skipped_duplicate_images": 2,
    "skipped_by_limit": 1,
    "warning_count": 2,
    "warnings": [
      "4페이지 OCR 분석에 실패했습니다.",
      "3페이지 이미지 2 분석에 실패했습니다."
    ]
  }
}
```

`ocr_candidates`와 `vision_candidates`는 각 필터와 문서당 한도를 적용한 뒤 실제 호출 대상으로 선별된 수다. `skipped_by_limit`는 OCR·Vision 개수 한도 초과 대상과 fatal 오류 뒤 중단된 남은 대상을 합산한다. `warning_count`는 `warnings` 배열 길이와 같다. UI는 성공 수, 후보 수, 작은 이미지·중복·한도 제외 수, 경고 수만 한 줄로 표시하고 `warnings` 상세 문구는 렌더링하지 않는다.

## 9. 환경 변수

| 변수 | 로컬 기본값 또는 예시 | 설명 |
| --- | --- | --- |
| `RAG_DB_HOST` | `127.0.0.1` | RAG DB 호스트 |
| `RAG_DB_PORT` | `15432` | 로컬에서 Docker DB에 접속하는 포트 |
| `RAG_DB_NAME` | `rag_demo` | DB 이름 |
| `RAG_DB_USER` | `rag_demo` | DB 사용자 |
| `RAG_DB_PASSWORD` | 강력한 로컬 DB 비밀번호 입력 필요 | DB 비밀번호 |
| `OPENAI_API_KEY` | 사용자 입력 | 임베딩 API 키, OpenAI LLM의 대체 API 키 |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | 임베딩 모델 |
| `OPENAI_EMBEDDING_DIMENSIONS` | `1536` | 기대하는 임베딩 차원 |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | 답변 생성 API 주소 |
| `LLM_MODEL_NAME` | `gpt-5.4-mini` | 답변 생성 모델 이름 |
| `LLM_API_KEY` | 사용자 입력 | LLM 전용 API 키 |
| `LLM_MAX_TOKENS` | `768` | 최대 출력 토큰 수 |
| `LLM_TEMPERATURE` | `0.2` | 답변 생성 temperature |
| `RAG_CHUNK_SIZE` | `1000` | 청크 문자 수 |
| `RAG_CHUNK_OVERLAP_SENTENCES` | `1` | 다음 청크에 포함할 이전 청크 마지막 문장 수 |
| `RAG_TOP_K` | `5` | 기본 검색 청크 수 |
| `RAG_CONTEXT_MAX_CHARS` | `3000` | LLM 참고 문맥 최대 문자 수 |
| `RAG_CHAT_ATTACH_IMAGES` | `true` | 검색된 그림을 채팅 모델에 첨부할지 여부 |
| `RAG_CHAT_MAX_IMAGES` | `3` | 채팅 한 요청에 첨부할 최대 그림 수 |
| `RAG_CHAT_MAX_IMAGE_SIDE` | `2048` | 첨부 전에 축소하는 최대 긴 변(px) |
| `RAG_CHAT_ALLOW_CUSTOM_VISION` | `false` | OpenAI가 아닌 호환 LLM에 그림 전송을 명시적으로 허용 |
| `RAG_ASSET_DIR` | `data/rag-assets` | 추출 이미지 저장 위치 |
| `RAG_OCR_ENABLED` | `true` | 저텍스트 페이지 렌더링과 OCR 활성화 |
| `RAG_VISION_ENABLED` | `true` | 선별 이미지 Vision 분석 활성화 |
| `RAG_VISION_MODEL` | `gpt-5.4-mini` | OCR과 Vision 요청 모델 |
| `RAG_OCR_MIN_TEXT_CHARS` | `80` | OCR 후보 판별용 정규화 텍스트 문자 수 |
| `RAG_OCR_RENDER_DPI` | `150` | OCR 후보 페이지 PNG 렌더링 DPI |
| `RAG_OCR_MAX_PAGES` | `30` | 문서당 OCR 호출 대상 최대 페이지 수 |
| `RAG_VISION_MIN_IMAGE_SIDE` | `100` | Vision 이미지의 최소 짧은 변(px) |
| `RAG_VISION_MIN_IMAGE_AREA` | `40000` | Vision 이미지의 최소 면적(px²) |
| `RAG_VISION_MAX_IMAGE_SIDE` | `2048` | 전송 이미지의 최대 긴 변(px) |
| `RAG_VISION_MAX_IMAGES` | `40` | 문서당 Vision 호출 대상 최대 이미지 수 |
| `RAG_VISION_MAX_TOKENS` | `1200` | OCR/Vision 요청당 최대 출력 토큰 |

`LLM_BASE_URL`이 `https://api.openai.com`의 정확한 호스트일 때만, OpenAI를 LLM으로 사용할 때 `LLM_API_KEY`가 비어 있으면 `OPENAI_API_KEY`를 대체 키로 사용한다. 다른 OpenAI 호환 LLM 서버는 `LLM_API_KEY`가 비어 있으면 클라이언트 초기화용 기본 키 `vllm`을 사용한다.

`RAG_OCR_ENABLED`와 `RAG_VISION_ENABLED`는 공백이나 대소문자 변형 없이 정확히 `true` 또는 `false`여야 한다. 선별 기준과 개수·크기 한도는 0이 아닌 양의 정수여야 한다. `RAG_VISION_MODEL`의 값이 비어 있으면 코드 기본값 `gpt-5.4-mini`를 사용하고, `RAG_VISION_MAX_TOKENS`는 Vision 요청의 `max_completion_tokens`로 전달한다.

API 키와 DB 비밀번호는 Git에 저장하지 않는다. `.env` 또는 현재 PowerShell 세션의 환경 변수로 주입한다.

`RAG_DB_PASSWORD`는 PostgreSQL 볼륨의 첫 실행 전에 설정해야 한다. 이미 초기화된 로컬 DB는 환경 변수만 바꿔도 비밀번호가 변경되지 않으므로, 역할 비밀번호를 별도로 변경하거나 개발 데이터 삭제를 허용할 때만 새 볼륨을 만들어야 한다.

## 10. 보안과 운영 제약

- `user_uuid`는 클라이언트가 직접 보내는 문자열이며 인증된 사용자 식별자가 아니다.
- 이 프로젝트는 인증과 권한 검증이 없는 로컬 전용 데모다. API와 PostgreSQL 포트는 `127.0.0.1`에만 바인딩하며, 공개 네트워크에 노출하거나 운영 서비스로 사용하면 안 된다.
- 문서 목록, 검색, 미리보기는 `user_uuid`를 이용하지만 인증이나 권한 검증은 하지 않는다.
- 이미지 조회 경로는 현재 사용자 검증 없이 문서 UUID와 파일 이름으로 접근한다.
- 파일 크기 제한, 악성 파일 검사, API rate limit, 업로드 중복 제거가 없다.
- OpenAI OCR/Vision에는 선별된 PDF 페이지와 이미지가, OpenAI 또는 호환 LLM에는 문서 원문 일부가 전송될 수 있다. 채팅 이미지 첨부를 켠 경우에도 선택된 검색 그림만 LLM에 전송하므로, 민감 문서의 외부 전송 정책을 먼저 정해야 한다.
- DB 비밀번호와 API 키는 운영 환경에서 secret manager로 관리해야 한다.

## 11. PDF OCR과 Vision

### 11.1 자동 선별과 호출 순서

PDF 페이지를 페이지 번호 순서로 읽어 정규화된 텍스트 길이를 계산한다. 길이가 `RAG_OCR_MIN_TEXT_CHARS`보다 작은 페이지, 즉 기본 설정에서는 80자 미만인 페이지만 OCR 후보가 된다. 비교는 엄격한 `<`이므로 정확히 80자인 페이지는 후보가 아니다. OCR이 활성화된 경우에만 후보 페이지를 `RAG_OCR_RENDER_DPI=150`인 PNG로 렌더링하며, 후보 중 앞의 `RAG_OCR_MAX_PAGES=30`개만 선택한다.

내장 이미지는 페이지 번호와 PyMuPDF 이미지 순서대로 검사한다. 선별 순서는 **크기 필터 → SHA-256 중복 제거 → 문서당 개수 제한**이다.

1. 짧은 변이 `RAG_VISION_MIN_IMAGE_SIDE=100`px보다 작거나 면적이 `RAG_VISION_MIN_IMAGE_AREA=40000`px²보다 작으면 작은 이미지로 제외한다.
2. 작은 이미지가 아닌 자산의 원본 바이트 SHA-256을 비교해 같은 바이트가 이미 나타났으면 중복 이미지로 제외한다.
3. 앞의 필터를 통과한 고유 이미지 중 앞의 `RAG_VISION_MAX_IMAGES=40`개만 선택한다.

선택 이미지는 긴 변이 `RAG_VISION_MAX_IMAGE_SIDE=2048`px를 넘을 때 LANCZOS로 비율을 유지해 축소한다. 투명 이미지는 PNG로, 불투명 이미지는 품질 90의 JPEG로 전송한다. OCR 후보를 모두 처리한 뒤 Vision 이미지를 처리하며, 두 목록 안에서는 선별 순서를 유지한다. 요청은 업로드 threadpool 안에서 하나씩 순차 실행한다.

`RAG_OCR_ENABLED=false`는 OCR 후보 수집과 페이지 렌더링, OCR 호출을 모두 끈다. `RAG_VISION_ENABLED=false`는 Vision 선별과 호출을 끄지만 내장 이미지의 로컬 추출·저장과 Markdown 링크는 유지한다. 두 기능은 독립적으로 비활성화할 수 있다.

각 페이지의 정규화된 텍스트가 80자 이상이고 크기·중복·개수 필터 뒤 선별된 이미지가 없는 텍스트 전용 PDF에서는 분석기와 클라이언트를 만들지 않으므로 OCR 또는 Vision API 호출은 0회다. 이 무호출 조건은 추가 OCR/Vision 호출에 관한 것이며, 업로드 청크의 기존 임베딩 API 호출까지 생략한다는 뜻은 아니다.

### 11.2 모델 결과와 Markdown

OCR과 Vision은 `RAG_VISION_MODEL=gpt-5.4-mini`, 이미지 상세도 `high`, JSON Schema Structured Output, `RAG_VISION_MAX_TOKENS=1200`을 사용한다. 결과는 다음 필드만 허용한다.

```json
{
  "kind": "scanned_page | figure | chart | diagram | table | formula | photo | other",
  "ocr_text": "이미지에서 확인한 문자",
  "description": "객관적인 설명",
  "table_markdown": "| 열 | 열 |",
  "formulas_latex": ["E = mc^2"],
  "warnings": ["읽을 수 없는 레이블"]
}
```

성공한 보강 요소는 페이지 번호, 요소 종류, `image_index` 순으로 다시 정렬한다. 요소 종류의 정확한 순서는 `text → ocr → table → figure → vision`이다. 기존의 짧은 로컬 텍스트와 이미지 링크를 삭제하거나 대체하지 않는다.

OCR 내용 앞에는 다음 metadata 주석을 기록한다. OCR의 비어 있지 않은 `ocr_text`, 설명, 표, 수식을 순서대로 출력한다.

```markdown
<!-- source_type=ocr; page=3 -->
OCR로 복원한 본문
```

Vision 내용은 해당 페이지의 `figure` 요소 다음에 배치하며 다음 제목과 metadata를 사용한다. 같은 페이지에 이미지가 여러 개면 모든 `figure` 요소 뒤에 `image_index` 순서로 Vision 요소가 이어진다. 설명, 이미지 내 텍스트, 표, 수식 중 비어 있지 않은 값만 출력한다.

```markdown
### Figure 2 분석
<!-- source_type=vision; page=3; image_index=2; kind=chart -->
- 설명: 두 모델의 정확도를 비교한 차트다.
- 이미지 내 텍스트: Accuracy, Model A, Model B

| Model | Accuracy |
| --- | --- |
| Model A | 91.2% |

- 수식: $E = mc^2$
```

분석 결과가 성공했더라도 출력할 내용이 모두 비어 있으면 metadata와 분석 제목을 추가하지 않는다. 실패 메시지, SDK 예외, 인증 정보, 이미지 Base64는 Markdown과 클라이언트 UI에 노출하지 않는다.

### 11.3 부분 성공과 중단 정책

다음 오류는 부분 성공으로 처리하고 경고를 추가한 뒤 다음 대상을 계속 처리한다.

- 개별 OCR 또는 Vision 요청의 일반 오류
- JSON 파싱, 필드, `kind` 검증 실패
- 개별 이미지 변환 실패
- OCR 페이지 수 또는 Vision 이미지 수 한도 초과

성공한 보강 내용은 그대로 Markdown과 청크에 포함하고, 로컬 추출과 임베딩·DB 저장이 성공하면 문서 업로드도 성공한다. 모델 요청의 원문 예외 메시지는 반환하지 않고 페이지와 이미지 번호가 포함된 일반 경고만 `processing.warnings`에 기록한다.

인증 실패, 권한 실패, OpenAI 클라이언트 구성 실패는 `fatal`로 분류한다. OCR 중 fatal이 발생하면 남은 OCR 후보와 선별된 모든 Vision 이미지를 호출하지 않는다. Vision 중 fatal이 발생하면 남은 Vision 이미지를 호출하지 않는다. 중단된 대상 수는 `skipped_by_limit`에 더하고, 이미 성공한 결과와 로컬 추출 결과는 보존하므로 이 경우도 업로드는 부분 성공할 수 있다. 애플리케이션은 SDK 기본 재시도 외에 별도 무제한 재시도를 추가하지 않는다.

손상된 PDF나 로컬 추출 파이프라인 실패, 생성된 청크 없음, 임베딩 실패, 자산 저장 실패, DB 저장 실패는 전체 업로드를 중단한다.

### 11.4 비용과 지연

저텍스트 OCR 후보와 선별된 Vision 이미지마다 별도 모델 호출이 순차 실행되므로 후보 수에 비례해 API 비용과 업로드 지연이 증가한다. OCR·Vision 개수 한도, 이미지 축소, 출력 토큰 한도는 한 문서의 비용과 처리 시간을 제한한다. 충분한 텍스트와 선별 이미지가 없는 PDF에는 OCR/Vision 비용과 지연이 추가되지 않지만, 기존 임베딩 비용과 지연은 그대로 발생한다. 실제 호출 수와 제외 수는 업로드 응답의 `processing` 및 UI 요약으로 확인한다.

## 12. 확인 절차

독립된 복제본에서 다음 순서로 확인한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`Copy-Item .env.example .env` 직후, 어떤 `docker compose` 명령도 실행하기 전에 `.env`의 `RAG_DB_PASSWORD`를 비어 있지 않은 값으로 설정한다. 공백만으로 된 값은 유효하지 않다.

```powershell
docker compose up -d rag-postgres
python -m uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

별도 PowerShell에서 `http://127.0.0.1:8000/demo/rag`를 열고 문서 업로드, 검색, 채팅, Markdown 미리보기를 확인한다. 전체 컨테이너 실행은 `docker compose up -d --build`, 테스트는 `python -m unittest discover -s tests -v`, 종료는 `docker compose down`을 사용한다.

실제 PostgreSQL을 검증하는 opt-in 통합 테스트는 사용 중인 8000/15432 서비스와 분리된 26432 포트, `rag-structured-integration` Compose 프로젝트, 전용 DB 사용자와 DB 이름으로 실행한다. 테스트는 migration 전 legacy 스키마 행을 만든 뒤 `002_structured_chunks.sql`을 두 번 적용해 행 보존, 기본값/null, 기존 행 검색을 검증한다. OpenAI를 호출하지 않고 결정적인 fake embedding, fake Vision 분석기, 메시지의 이미지 바이트를 검증하는 fake chat completion을 사용하며, 생성한 DB 행과 이미지 자산을 종료 전에 삭제한다.

```powershell
$env:COMPOSE_DISABLE_ENV_FILE = "true"
$env:RAG_INTEGRATION_PROJECT = "rag-structured-integration"
$env:RAG_DB_HOST = "127.0.0.1"
$env:RAG_DB_PORT = "26432"
$env:RAG_DB_USER = "rag_structured_integration"
$env:RAG_DB_NAME = "rag_structured_integration"
$env:RAG_DB_PASSWORD = "rag-structured-integration-password"
$env:RAG_RUN_INTEGRATION = "1"
docker compose -p $env:RAG_INTEGRATION_PROJECT up -d --wait rag-postgres
.\.venv\Scripts\python.exe -m unittest tests.test_rag_integration.RagPostgresqlIntegrationTest -v
docker compose -p $env:RAG_INTEGRATION_PROJECT down -v --remove-orphans
Remove-Item Env:RAG_RUN_INTEGRATION
Remove-Item Env:RAG_DB_PASSWORD
Remove-Item Env:RAG_DB_NAME
Remove-Item Env:RAG_DB_USER
Remove-Item Env:RAG_DB_PORT
Remove-Item Env:RAG_DB_HOST
Remove-Item Env:RAG_INTEGRATION_PROJECT
Remove-Item Env:COMPOSE_DISABLE_ENV_FILE
```

`COMPOSE_DISABLE_ENV_FILE=true`로 프로젝트 `.env`를 읽지 않는다. `RAG_RUN_INTEGRATION=1`만 설정해서는 실행되지 않는다. 설정 누락, `rag-structured-integration`이 아닌 프로젝트, 전용 DB 사용자/이름 불일치, 15432 포트 사용은 DB 연결 전에 실패한다.

실제 OpenAI Vision 검증은 기본 discover에서 건너뛰는 opt-in live test다. `RAG_RUN_VISION_INTEGRATION=1`을 명시한 경우에만 한 페이지·한 이미지 수준의 제한된 실제 호출을 실행한다. 이 테스트는 실제 API 비용과 네트워크 지연을 발생시키므로 사용자가 비용 발생과 외부 전송에 명시적으로 동의한 경우에만 별도로 실행한다. 자연어 문장 전체를 고정 비교하지 않고 결과 종류와 비어 있지 않은 OCR 내용만 확인한다.

```powershell
$env:RAG_RUN_VISION_INTEGRATION = "1"
python -m unittest tests.test_rag_vision_live -v
Remove-Item Env:RAG_RUN_VISION_INTEGRATION
```

## 13. 기존 DB migration과 재업로드

기존 PostgreSQL 볼륨은 컨테이너가 다시 시작되어도 init 스크립트를 자동 적용하지 않는다. 실행 중인 `rag-postgres`에 구조화 청크 열을 추가할 때는 다음 명령을 사용한다.

```powershell
docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -f /docker-entrypoint-initdb.d/002_structured_chunks.sql
```

DB 사용자나 이름을 기본값과 다르게 구성했으면 `rag_demo` 자리를 `.env`의 `RAG_DB_USER`, `RAG_DB_NAME`으로 바꾼다. migration은 기존 행을 구조화 청크로 변환하지 않으므로, 기존 문서는 다시 업로드해야 `embedding_text`, `chunk_type`, 페이지와 그림 자산 메타데이터가 생성된다. 애플리케이션 시작 시 migration을 자동 실행하거나 기존 문서를 자동 재처리하지 않는다.
