# pgvector RAG 데모 사양

## 1. 목적과 범위

이 프로젝트는 사용자가 문서를 업로드하고 질문하면, 저장된 문서에서 관련 내용을 검색해 LLM 답변에 반영하는 독립 실행형 RAG 데모다.

현재 범위는 TXT, Markdown, PDF의 텍스트 변환, PDF 표와 내장 이미지 추출, 문자 기반 청킹, OpenAI 임베딩 생성, pgvector 검색, LLM 답변 생성, 출처 청크 표시다. 사용자 인증과 권한 검증, OCR, Vision 이미지 설명, 수식의 구조화된 복원은 포함하지 않는다. OCR과 Vision은 명시적으로 보류된 기능이다.

## 2. 실행 구조

기본 개발 환경에서는 FastAPI를 로컬 가상 환경에서 실행하고 PostgreSQL만 Docker Compose로 실행한다.

```text
브라우저 UI (http://127.0.0.1:8000/demo/rag)
    -> FastAPI (로컬 .venv, 포트 8000)
        -> PostgreSQL 16 + pgvector (Docker, 호스트 포트 15432)
        -> 로컬 이미지 자산 디렉터리 (data/rag-assets)
        -> OpenAI Embedding API
        -> OpenAI 또는 OpenAI 호환 LLM API
```

`docker compose up -d --build`를 사용하면 `rag-api`와 `rag-postgres`를 함께 실행할 수 있다. 이 경우 `rag-api`는 Compose 네트워크에서 `rag-postgres:5432`로 DB에 연결한다. 로컬 FastAPI 실행에서는 `.env`의 기본값인 `RAG_DB_HOST=127.0.0.1`, `RAG_DB_PORT=15432`를 사용한다. Compose가 노출하는 API와 DB 포트는 기본적으로 `127.0.0.1`에만 바인딩한다.

임베딩 생성과 LLM 답변 생성은 별도 API 호출이다. 임베딩 모델을 바꿔도 LLM 모델이 자동으로 바뀌지 않는다.

## 3. 문서 등록과 변환

문서 업로드 API는 `.txt`, `.md`, `.pdf` 파일만 받는다. TXT와 Markdown은 UTF-8 또는 UTF-8 BOM 텍스트로 읽고 줄바꿈을 정규화한다. 빈 문서와 지원하지 않는 확장자 또는 MIME 형식은 거부한다.

PDF는 PyMuPDF로 페이지 텍스트와 내장 이미지를 추출하고, pdfplumber로 표를 추출해 Markdown으로 변환한다. 변환된 Markdown에는 원본 유형, 페이지, 섹션 등의 출처 메타데이터가 포함될 수 있다. 추출 이미지는 `data/rag-assets/{document_id}`에 저장되고, 변환 Markdown은 `/rags/documents/{document_id}/assets/{filename}` URL로 이미지를 참조한다.

PDF의 이미지 안 텍스트는 OCR하지 않는다. 그림, 차트, 도표의 의미를 Vision 모델로 설명하지 않으며, 이미지 자체나 그 설명은 임베딩과 RAG 답변 문맥에 포함되지 않는다. 표, 다단 레이아웃, 각주, 수식은 추출기 결과에 따라 순서나 구조가 달라질 수 있다. 수식은 LaTex 또는 MathML로 복원하지 않는다.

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
- `RAG_CHUNK_OVERLAP=200`이면 다음 청크는 이전 청크의 마지막 200문자를 포함한다.
- 기본 이동 간격은 800문자다.
- 현재 청커는 제목, 문단, 문장 경계를 인식하지 않는 단순 문자 분할 방식이다.
- 기본 임베딩 모델은 OpenAI `text-embedding-3-small`이다.
- 임베딩 차원은 1536이며 DB의 `embedding` 열은 `vector(1536)`으로 고정되어 있다.
- 문서 업로드 시 각 청크에 대해 임베딩 API를 순차 호출한다.

임베딩에는 `OPENAI_API_KEY`가 필요하다. 응답 벡터 길이가 `OPENAI_EMBEDDING_DIMENSIONS`와 일치하지 않으면 저장을 중단한다.

## 6. 데이터 저장

### `rag_documents`

문서 ID, `user_uuid`, 제목, 파일 이름, MIME 형식, 변환된 Markdown, 생성 시각을 저장한다. 원본 파일 바이너리는 저장하지 않는다.

### `rag_chunks`

청크 ID, 문서 ID, 청크 순번, 청크 본문, 1536차원 임베딩, 생성 시각을 저장한다. 코사인 거리 검색용 IVFFlat 인덱스를 사용한다. 문서가 삭제되면 연결된 청크는 `ON DELETE CASCADE`로 삭제되지만, 현재 문서 삭제 API는 제공하지 않는다.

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
- 시스템 프롬프트는 검색된 참고 문맥을 우선 사용하고, 문맥에 없는 내용은 추측하지 말며, 답변을 한국어로 간결하게 작성하도록 지시한다.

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
| `RAG_CHUNK_OVERLAP` | `200` | 청크 중복 문자 수 |
| `RAG_TOP_K` | `5` | 기본 검색 청크 수 |
| `RAG_CONTEXT_MAX_CHARS` | `3000` | LLM 참고 문맥 최대 문자 수 |
| `RAG_ASSET_DIR` | `data/rag-assets` | 추출 이미지 저장 위치 |

`LLM_BASE_URL`이 `https://api.openai.com`의 정확한 호스트일 때만, OpenAI를 LLM으로 사용할 때 `LLM_API_KEY`가 비어 있으면 `OPENAI_API_KEY`를 대체 키로 사용한다. 다른 OpenAI 호환 LLM 서버는 `LLM_API_KEY`가 비어 있으면 클라이언트 초기화용 기본 키 `vllm`을 사용한다.

API 키와 DB 비밀번호는 Git에 저장하지 않는다. `.env` 또는 현재 PowerShell 세션의 환경 변수로 주입한다.

`RAG_DB_PASSWORD`는 PostgreSQL 볼륨의 첫 실행 전에 설정해야 한다. 이미 초기화된 로컬 DB는 환경 변수만 바꿔도 비밀번호가 변경되지 않으므로, 역할 비밀번호를 별도로 변경하거나 개발 데이터 삭제를 허용할 때만 새 볼륨을 만들어야 한다.

## 10. 보안과 운영 제약

- `user_uuid`는 클라이언트가 직접 보내는 문자열이며 인증된 사용자 식별자가 아니다.
- 이 프로젝트는 인증과 권한 검증이 없는 로컬 전용 데모다. API와 PostgreSQL 포트는 `127.0.0.1`에만 바인딩하며, 공개 네트워크에 노출하거나 운영 서비스로 사용하면 안 된다.
- 문서 목록, 검색, 미리보기는 `user_uuid`를 이용하지만 인증이나 권한 검증은 하지 않는다.
- 이미지 조회 경로는 현재 사용자 검증 없이 문서 UUID와 파일 이름으로 접근한다.
- 파일 크기 제한, 악성 파일 검사, API rate limit, 업로드 중복 제거가 없다.
- OpenAI 또는 호환 LLM에 전달하는 참고 문맥에는 문서 원문 일부가 포함될 수 있으므로 민감 문서의 외부 전송 정책을 먼저 정해야 한다.
- DB 비밀번호와 API 키는 운영 환경에서 secret manager로 관리해야 한다.

## 11. 보류된 OCR과 Vision

OCR과 Vision은 현재 구현하지 않으며, 현재 릴리스의 처리 경로에 포함하지 않는다.

- PDF 내장 이미지는 파일로 추출하고 Markdown에 URL만 기록한다.
- 이미지 안 글자는 OCR하지 않는다.
- 그림, 차트, 구조화된 표의 의미는 Vision 모델로 해석하지 않는다.
- 이미지와 OCR/Vision 결과는 임베딩, 검색, LLM 답변에 반영하지 않는다.

향후 기능으로 도입할 경우에는 로컬 OCR, 이미지 입력을 지원하는 Vision 모델, 출처와 생성 모델 메타데이터, 재처리 또는 재임베딩 절차를 별도 설계와 검증 후 추가해야 한다. 이 문서는 그러한 기능이 현재 제공된다는 뜻이 아니다.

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

실제 PostgreSQL을 검증하는 opt-in 통합 테스트는 `docker compose up -d rag-postgres`로 DB를 실행한 뒤 `RAG_RUN_INTEGRATION=1` 상태에서 다음과 같이 실행한다. 테스트는 OpenAI를 호출하지 않고 결정적인 가짜 임베딩과 채팅 함수를 사용하며, 생성한 DB 행과 이미지 자산을 종료 전에 삭제한다.

```powershell
$env:RAG_RUN_INTEGRATION = "1"
python -m unittest tests.test_rag_integration -v
Remove-Item Env:RAG_RUN_INTEGRATION
```
