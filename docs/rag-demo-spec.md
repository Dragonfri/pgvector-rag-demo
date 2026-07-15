# pgvector RAG 데모 프로젝트 사양

## 1. 목적과 범위

이 프로젝트는 사용자가 문서를 업로드하고 질문하면, 문서에서 관련 내용을 검색해 LLM 답변에 반영하는 RAG 동작을 확인하기 위한 데모다.

현재 범위는 문서 업로드, PDF의 기본 Markdown 변환, 내장 이미지 추출과 로컬 저장, 문자 기준 청킹, OpenAI 임베딩 생성, pgvector 검색, LLM 답변 생성, 출처 청크 확인까지다. 인증, 운영용 권한 관리, OCR, Vision 이미지 설명, 정교한 수식 복원은 아직 포함하지 않는다. OCR과 Vision은 로컬 멀티모달 LLM 서버가 준비된 뒤 별도 단계로 진행한다.

## 2. 실행 구조

기본 개발 실행 구조는 다음과 같다.

```text
브라우저 UI (127.0.0.1:8000/demo/rag)
    -> 로컬 FastAPI 서버 (.venv, 8000 포트)
        -> Docker PostgreSQL + pgvector (호스트 15432 -> 컨테이너 5432)
        -> 로컬 이미지 자산 저장소 (data/rag-assets)
        -> OpenAI Embedding API
        -> OpenAI 또는 OpenAI 호환 LLM API
```

- `rag-postgres` 컨테이너만 Docker에서 실행하고 FastAPI는 로컬 가상환경에서 실행하는 방식을 기본으로 사용한다.
- `docker-compose.yml`의 `fastapi-app` 서비스까지 실행하는 구성도 가능하다. 이때 FastAPI 컨테이너는 DB에 `rag-postgres:5432`로 접속한다.
- 임베딩과 답변 생성은 서로 독립된 호출이다. 임베딩 모델을 바꿔도 LLM 모델이 자동으로 바뀌지 않는다.

## 3. 문서 등록 흐름

```text
파일 업로드
-> 텍스트/표 추출 및 Markdown 변환
-> PDF 줄바꿈 정규화
-> 1000자 청크 분할(200자 overlap)
-> 청크별 OpenAI 임베딩 생성
-> PostgreSQL + pgvector 저장
```

### 지원 형식

- `.txt`, `.md`: UTF-8 텍스트로 읽는다.
- `.pdf`: PyMuPDF로 페이지 텍스트와 내장 이미지 바이트를 추출하고, pdfplumber로 표를 추출한다.
- 그 외 형식은 거부한다.

PDF 변환 결과에는 다음과 같은 출처 메타데이터를 넣는다.

```markdown
<!-- source_type=text; page=1; section=unknown -->
## Page 1 - text
```

- 표는 Markdown 표로 추가한다.
- 이미지는 `data/rag-assets/{document_id}` 아래에 페이지·순번 기반 파일명으로 저장한다.
- Markdown에는 이미지의 페이지, 순번, 조회 URL과 OCR/Vision 미처리 상태를 기록한다.
- 이미지 안의 글자와 의미는 아직 추출하지 않는다. 따라서 현재 이미지 자체는 임베딩되지 않으며 LLM에도 전달되지 않는다.
- 수식은 현재 PDF 텍스트 추출 결과를 그대로 사용한다. LaTeX나 MathML로 의미 있게 복원하지 않는다.
- 페이지 본문에 포함된 표 텍스트와 별도로 추출한 Markdown 표가 중복될 수 있다.

## 4. PDF 줄바꿈 정규화 규칙

PDF는 화면 배치를 위해 한 문장을 여러 줄로 저장하는 경우가 많다. 현재 구현은 다음 규칙으로 줄바꿈을 정리한다.

### 합치는 경우

- 일반 본문 줄이 문장 종결 부호 없이 다음 줄로 이어지면 공백 하나로 합친다.
- 영문 단어가 `inter-`와 `pretable`처럼 줄 사이에서 분철되고 다음 줄이 소문자로 시작하면 하이픈과 줄바꿈을 제거한다.
- soft hyphen(`U+00AD`)으로 분철된 단어도 이어 붙인다.

### 유지하는 경우

- 빈 줄로 구분된 문단
- 앞줄이 `.`, `!`, `?`, `:`, `;`와 같은 문장 종결 부호로 끝나는 경우
- `Abstract`, `Introduction`, `초록`, `서론`, `결론` 등 알려진 섹션 제목
- `1. Introduction`, `1.1 Motivation`처럼 번호가 붙은 섹션 제목
- 120자 이하의 영문 대문자 제목
- Markdown 제목, 목록, 인용문, 표, HTML 메타데이터
- 백틱 3개 또는 물결표 3개로 감싼 fenced code block 내부
- `$$ ... $$`, `\[ ... \]` 형태의 표시 수식 블록

이 규칙은 레이아웃 정보가 없는 추출 텍스트에 적용하는 휴리스틱이다. 다단 편집, 저자명, 각주, 복합어 하이픈, 복잡한 수식은 잘못 합쳐지거나 분리될 수 있다. 변환 Markdown 미리보기에서 결과를 확인할 수 있다.

정규화는 문서 업로드 시 한 번 적용된다. 이미 DB에 저장된 문서와 청크는 자동으로 다시 변환되지 않으므로 새 규칙을 적용하려면 문서를 다시 업로드해야 한다.

## 5. 청크와 임베딩 규칙

- `RAG_CHUNK_SIZE=1000`: 바이트나 토큰이 아닌 Python 문자열의 글자 수 기준이다.
- `RAG_CHUNK_OVERLAP=200`: 다음 청크가 이전 청크의 마지막 200자를 다시 포함한다.
- 기본 이동 간격은 800자다.
- 현재 청킹은 제목, 문단, 표의 경계를 인식하지 않는 단순 문자 분할이다.
- 임베딩 모델 기본값은 OpenAI `text-embedding-3-small`이다.
- 임베딩 차원은 1536이며 DB 컬럼도 `vector(1536)`으로 고정되어 있다.
- 문서 업로드 시 청크마다 임베딩 API를 한 번씩 순차 호출한다.

## 6. 데이터 저장 규칙

### `rag_documents`

- 문서 ID, 사용자 ID, 제목, 파일명, MIME type, 변환된 Markdown, 생성 시각을 저장한다.
- 현재 원본 TXT, MD, PDF 파일의 바이너리는 저장하지 않는다.

### `rag_chunks`

- 문서 ID, 청크 순번, 청크 본문, 1536차원 임베딩, 생성 시각을 저장한다.
- cosine distance 검색용 IVFFlat 인덱스를 사용한다.
- 문서가 삭제되면 연결된 청크도 `ON DELETE CASCADE`로 삭제되지만, 현재 삭제 API는 없다.

### 로컬 이미지 자산

- 기본 저장 위치는 `data/rag-assets/{document_id}`다.
- 파일명은 `page-0001-image-001.png`처럼 페이지와 이미지 순번으로 만든다.
- Markdown은 `/rags/documents/{document_id}/assets/{filename}` URL을 참조한다.
- 이미지 파일은 임베딩 생성이 끝난 뒤 DB 등록 직전에 저장하며, DB 등록이 실패하면 해당 문서 자산 폴더를 제거한다.
- DB 행을 수동 삭제해도 이미지 폴더는 자동 삭제되지 않는다. 문서 삭제 API를 추가할 때 함께 정리해야 한다.

운영 환경에서는 원본과 변환 Markdown을 비공개 객체 스토리지에 두고, DB에는 파일 위치와 상태, 검색용 청크만 저장하는 구성을 권장한다. 현재 DB 저장 방식은 데모와 디버깅 편의를 위한 것이다.

## 7. 질문과 답변 생성 흐름

```text
사용자 질문
-> 질문을 같은 OpenAI 임베딩 모델로 벡터화
-> user_uuid 범위에서 cosine similarity 상위 5개 청크 검색
-> 최대 3000자의 RAG 참고 문맥 구성
-> 시스템 프롬프트 + 참고 문맥 + 사용자 질문을 LLM에 전달
-> 답변과 실제 검색 청크를 UI에 함께 표시
```

- 기본 검색 개수는 `RAG_TOP_K=5`이며 요청별 최대값은 20이다.
- 현재 similarity 최소 기준과 reranker는 없다. 따라서 관련성이 낮은 청크도 상위 결과로 반환될 수 있다.
- LLM에 전달하는 참고 문맥은 기본 3000자로 잘리며, 청크 중간에서 잘릴 수 있다.
- 시스템 프롬프트는 검색 문맥을 우선하고, 문맥에 없는 내용은 추측하지 않으며, 한국어로 간결하게 답하도록 지시한다.
- OpenAI 공식 API는 `max_completion_tokens`, OpenAI 호환 외부 서버는 `max_tokens`를 사용한다.

## 8. 주요 API

| Method | 경로 | 역할 |
| --- | --- | --- |
| `GET` | `/demo/rag` | 데모 UI |
| `GET` | `/rags/documents` | 사용자 문서 목록 |
| `GET` | `/rags/documents/{id}/preview` | 변환 Markdown 조회 |
| `GET` | `/rags/documents/{id}/assets/{filename}` | 추출 이미지 조회 |
| `POST` | `/rags/documents` | 문서 변환, 청킹, 임베딩, 저장 |
| `POST` | `/rags/search` | 벡터 검색 결과만 조회 |
| `POST` | `/rags/chat` | 벡터 검색 후 LLM 답변 생성 |

## 9. 주요 환경변수

| 변수 | 로컬 실행 기본값/예시 | 설명 |
| --- | --- | --- |
| `RAG_DB_HOST` | `127.0.0.1` | RAG DB 호스트 |
| `RAG_DB_PORT` | `15432` | 로컬에서 Docker DB에 접속할 포트 |
| `RAG_DB_NAME` | `rag_demo` | DB 이름 |
| `RAG_DB_USER` | `rag_demo` | DB 사용자 |
| `RAG_DB_PASSWORD` | 로컬 전용 값 | DB 비밀번호 |
| `OPENAI_API_KEY` | 사용자 키 | 임베딩과 OpenAI LLM 인증 |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | 임베딩 모델 |
| `OPENAI_EMBEDDING_DIMENSIONS` | `1536` | 임베딩 차원 |
| `RAG_CHUNK_SIZE` | `1000` | 청크 글자 수 |
| `RAG_CHUNK_OVERLAP` | `200` | 청크 중복 글자 수 |
| `RAG_TOP_K` | `5` | 검색 청크 수 |
| `RAG_CONTEXT_MAX_CHARS` | `3000` | LLM 참고 문맥 최대 글자 수 |
| `RAG_ASSET_DIR` | `data/rag-assets` | 추출 이미지 저장 위치 |
| `CHAT_BASE_URL` | OpenAI 또는 외부 LLM URL | 답변 생성 API 주소 |
| `CHAT_MODEL_NAME` | 사용할 채팅 모델 | 답변 생성 모델명 |
| `CHAT_MAX_TOKENS` | `768` | 최대 출력 토큰 수 |
| `CHAT_TEMPERATURE` | `0.2` | 답변 생성 temperature |

API 키는 코드나 Git에 저장하지 않고 `.env` 또는 현재 PowerShell 세션의 환경변수로만 주입한다.

## 10. 현재 보안 및 운영 제약

- `user_uuid`는 클라이언트가 직접 보내는 문자열이며 인증된 사용자 식별자가 아니다.
- 사용자별 검색 필터는 있지만 다른 사용자의 ID를 알면 접근을 시도할 수 있으므로 운영용 격리 수단이 아니다.
- 이미지 조회 엔드포인트도 현재 인증이 없으며 문서 UUID를 아는 사용자는 접근할 수 있다.
- 파일 크기 제한, 악성 파일 검사, API rate limit, 업로드 중복 제거가 없다.
- DB 비밀번호와 OpenAI 키는 운영 환경에서 secret manager로 관리해야 한다.
- 외부 LLM으로 보내는 검색 문맥에는 문서 원문 일부가 포함되므로 민감 문서의 반출 정책을 먼저 정해야 한다.

## 11. OCR과 Vision 처리 결정

OCR과 Vision 기능은 현재 구현하지 않고 보류한다. 로컬 멀티모달 LLM 서버가 구축되고 이미지 입력 API를 검증한 뒤 작업을 재개한다.

### 현재 상태

- PDF 내장 이미지는 파일로 추출하고 Markdown에 페이지, 이미지 순번, 조회 URL을 기록한다.
- 이미지 내부 글자는 OCR하지 않는다.
- 그림, 차트, 구조도의 의미를 Vision 모델로 해석하지 않는다.
- 이미지 파일이나 이미지 의미는 현재 임베딩과 RAG 답변에 반영되지 않는다.
- Markdown의 `OCR 및 Vision 설명은 아직 생성되지 않았습니다.` 문구는 미처리 상태를 나타낸다.

### 재개 시 처리 방향

```text
추출 이미지
-> 로컬 OCR로 이미지 내부 텍스트 추출
-> 주변 본문과 캡션 수집
-> 로컬 멀티모달 LLM에 이미지 + OCR + 캡션 전달
-> 구조화된 이미지 설명 생성
-> Markdown에 출처와 생성 모델 정보 기록
-> 문서 재청킹 및 재임베딩
```

- OCR은 로컬 엔진을 우선 사용하며 OpenAI API가 필요하지 않도록 한다.
- Vision은 로컬 멀티모달 LLM을 기본으로 사용한다.
- OpenAI Vision은 로컬 모델의 품질 비교나 임시 대체가 필요한 경우에만 선택적으로 사용한다.
- Vision 모델은 Base64 또는 내부 이미지 URL 입력, 한국어 설명, 구조화된 JSON 출력, 요청 제한과 timeout 처리를 지원해야 한다.
- 로고, 장식, 반복 이미지와 지나치게 작은 이미지는 Vision 처리 대상에서 제외한다.
- Vision 설명은 모델이 생성한 해석이므로 원문 사실과 구분하고 `vision_generated=true`, 모델명, 페이지, 이미지 순번을 함께 기록한다.
- 기존 업로드 문서는 자동으로 OCR/Vision 처리되지 않는다. 기능 도입 후 재처리 작업 또는 재업로드가 필요하다.

채팅 LLM과 Vision LLM의 교체 주기가 다를 수 있으므로 향후 설정은 `CHAT_*`와 분리한 `VISION_BASE_URL`, `VISION_MODEL_NAME`, `VISION_API_KEY` 계열 환경변수를 사용한다. 이 변수들은 아직 코드에서 사용하지 않는 예정 사양이다.

## 12. 다음 확장 순서

1. 로컬 멀티모달 LLM 서버 구축과 이미지 입력 API 검증
2. 스캔 PDF와 추출 이미지의 로컬 OCR 처리
3. Vision 처리 대상 이미지 선별과 중복 제거
4. 로컬 Vision 모델을 이용한 그림, 차트, 구조도 설명 생성
5. 이미지 OCR/Vision 결과를 원문 캡션과 결합해 청크화
6. 수식의 LaTeX/MathML 복원과 원문 위치 메타데이터 추가
7. 제목, 문단, 표 단위의 구조 인식 청킹
8. 원본/변환 파일과 이미지의 객체 스토리지 분리
9. 임베딩 배치 처리, 중복 제거, 재시도와 처리 상태 관리
10. similarity threshold, hybrid search, reranking 도입
