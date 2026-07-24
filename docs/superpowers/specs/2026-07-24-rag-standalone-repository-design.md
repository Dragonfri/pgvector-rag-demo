# RAG 독립 저장소 분리 설계

## 1. 목적

현재 `ai-server` 저장소의 `codex/pgvector-rag-demo` 브랜치에 구현된 RAG 데모를 별도의 독립 프로젝트로 분리한다.

새 프로젝트는 다음 조건을 만족해야 한다.

- 기존 `ai-server` 저장소가 없어도 설치, 실행, 테스트할 수 있다.
- RAG 작업 커밋의 작성자, 작성 시각, 커밋 메시지와 변경 과정을 보존한다.
- 기존 프로젝트의 채팅, 사용자, 공용 DB 코드와 과거 파일은 새 저장소에서 제거한다.
- OpenAI API 키와 로컬 DB 비밀번호 등 실제 비밀값은 Git 이력에 포함하지 않는다.
- 기존 저장소와 worktree는 분리 작업 중 변경하거나 삭제하지 않는다.

## 2. 이력 보존 기준

새 저장소는 `git filter-repo`를 사용해 RAG 관련 경로의 이력만 추출한다.

필터링 과정에서 커밋의 파일 트리와 부모 관계가 변경되므로 기존 커밋 SHA는 유지되지 않는다. 대신 다음 정보는 보존한다.

- 커밋 작성자
- 커밋 작성 시각
- 커밋 메시지
- 선택된 RAG 파일의 변경 내용과 변경 순서

RAG 파일과 기존 프로젝트 파일을 함께 수정한 커밋은 선택된 RAG 파일의 변경만 남는다. 필터링 대상 파일이 없는 커밋은 새 이력에서 제거될 수 있다.

## 3. 분리 방식

원본 저장소에서 직접 이력을 수정하지 않는다. 별도의 새 폴더에 저장소를 복제한 다음 복제본에서만 필터링한다.

```text
기존 ai-server 저장소와 worktree 보존
-> 별도 임시 복제본 생성
-> codex/pgvector-rag-demo 브랜치 선택
-> RAG 관련 경로만 git filter-repo로 추출
-> 독립 실행 구조 정리
-> 테스트 및 비밀값 검사
-> 새 Git 저장소 원격 연결
-> 새 브랜치 push
```

필터링이 실패하거나 결과가 예상과 다르면 복제본만 삭제하고 처음부터 다시 수행한다. 원본 저장소는 복구 작업의 대상이 되지 않는다.

## 4. 이력 추출 대상

다음 파일과 디렉터리의 이력을 추출한다.

```text
.gitignore
db/rag.py
docker/postgres/init/
docker-compose.yml
docs/rag-demo-spec.md
docs/superpowers/plans/2026-06-25-pgvector-rag-demo.md
docs/superpowers/specs/2026-06-25-pgvector-rag-demo-design.md
docs/superpowers/specs/2026-07-24-rag-standalone-repository-design.md
entity/rag.py
routers/rags.py
server.py
static/rag-demo.html
tests/
util/rag_assets.py
util/rag_embeddings.py
util/rag_llm.py
util/rag_pdf.py
util/rag_prompt.py
util/rag_text.py
```

`server.py`와 `docker-compose.yml`은 기존 서비스와 공유하던 파일이므로 과거 내용에 기존 프로젝트 구성이 포함될 수 있다. 이 파일들은 이력 추출 후 독립 프로젝트 정리 커밋에서 RAG 전용 내용으로 교체한다.

다음 항목은 이력 추출 대상에서 제외한다.

```text
.env
.venv/
data/
__pycache__/
기존 chat 및 chatbot 코드
기존 사용자 및 공용 DB 코드
기존 프로젝트 전용 Dockerfile
기존 프로젝트의 전체 requirements.txt
```

## 5. 독립 프로젝트 구조

필터링 후 프로젝트를 다음 구조로 정리한다.

```text
rag-demo/
|-- db/
|   `-- rag.py
|-- entity/
|   `-- rag.py
|-- routers/
|   `-- rags.py
|-- util/
|   |-- rag_assets.py
|   |-- rag_embeddings.py
|   |-- rag_llm.py
|   |-- rag_pdf.py
|   |-- rag_prompt.py
|   `-- rag_text.py
|-- static/
|   `-- rag-demo.html
|-- docker/
|   `-- postgres/init/001_rag.sql
|-- tests/
|-- docs/
|-- server.py
|-- .env.example
|-- .gitignore
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
`-- README.md
```

첫 분리에서는 현재 모듈 경로를 유지한다. 파일을 `app/` 아래로 이동하는 추가 구조 변경은 이력 확인을 어렵게 하고 테스트 변경량을 늘리므로 이번 범위에 포함하지 않는다.

## 6. 코드 및 설정 정리

### FastAPI 진입점

`server.py`는 RAG 라우터와 정적 UI만 등록한다.

- 기존 `chat`, `chatbots` import 제거
- 기존 라우터 등록 제거
- `/rags/*` API 등록
- `/demo/rag` UI 경로 유지
- `.env` 로딩과 정적 파일 마운트 유지

### 환경변수

기존 서비스에서 가져온 `CHAT_*` 명칭은 RAG 프로젝트의 역할에 맞춰 `LLM_*`로 변경한다.

```text
LLM_BASE_URL
LLM_MODEL_NAME
LLM_API_KEY
LLM_MAX_TOKENS
LLM_TEMPERATURE
```

OpenAI 임베딩 설정과 RAG 설정은 현재 이름을 유지한다.

```text
OPENAI_API_KEY
OPENAI_EMBEDDING_MODEL
OPENAI_EMBEDDING_DIMENSIONS
RAG_DB_*
RAG_CHUNK_SIZE
RAG_CHUNK_OVERLAP
RAG_TOP_K
RAG_CONTEXT_MAX_CHARS
RAG_ASSET_DIR
```

OpenAI를 LLM과 임베딩에 함께 사용하는 경우 `LLM_API_KEY`가 비어 있으면 `OPENAI_API_KEY`를 사용할 수 있도록 명시적으로 처리한다.

### Python 의존성

기존 전체 환경을 복사하지 않고 RAG 실행과 테스트에 필요한 패키지만 새 `requirements.txt`에 기록한다.

주요 직접 의존성은 다음과 같다.

- FastAPI 및 Uvicorn
- python-dotenv
- python-multipart
- OpenAI Python SDK
- psycopg2-binary
- PyMuPDF
- pdfplumber

정확한 버전은 현재 정상 동작한 가상환경과 테스트 결과를 기준으로 고정한다. CrewAI, Docling, Transformers 등 현재 RAG 실행 경로에서 사용하지 않는 패키지는 포함하지 않는다.

### Docker

새 Dockerfile은 기존 `oldfoxjh/ai-server` 이미지를 사용하지 않고 Python 공식 이미지를 기반으로 작성한다.

`docker-compose.yml`은 다음 두 서비스를 제공한다.

- RAG FastAPI 애플리케이션
- PostgreSQL 16 + pgvector

로컬 개발에서는 PostgreSQL만 Docker로 실행하고 FastAPI를 가상환경에서 실행하는 방식도 계속 지원한다.

## 7. 데이터 처리 범위

저장소 분리는 코드와 Git 이력을 대상으로 한다. 현재 Docker volume과 로컬 `data/rag-assets`는 자동으로 새 프로젝트에 복사하지 않는다.

기존 테스트 데이터를 보존해야 한다면 별도 작업으로 다음을 수행한다.

- PostgreSQL dump 및 restore
- `data/rag-assets` 디렉터리 복사
- 문서 ID와 이미지 자산 경로 일치 확인

실제 API 키, 로컬 비밀번호, 개인 문서는 새 Git 저장소에 추가하지 않는다.

## 8. 검증 기준

새 저장소는 다음 검증을 모두 통과해야 한다.

1. 기존 `ai-server` 경로를 참조하는 import가 없다.
2. 기존 `chat`, `chatbots`, `users`, `db.common` 모듈을 참조하지 않는다.
3. 새 가상환경에서 `requirements.txt`만으로 설치할 수 있다.
4. RAG 단위 테스트 전체가 통과한다.
5. PostgreSQL 컨테이너가 새 Compose 구성으로 시작된다.
6. 문서 업로드, 검색, 채팅, Markdown 미리보기가 정상 동작한다.
7. PDF 텍스트, 표, 이미지 추출 테스트가 통과한다.
8. Git 추적 파일과 전체 Git 이력에 실제 API 키가 없다.
9. 기존 `ai-server` 저장소와 worktree 상태가 분리 전과 동일하다.
10. 새 원격 저장소를 새로 clone한 환경에서도 README 절차로 실행할 수 있다.

## 9. Git 및 원격 저장소

필터링을 완료한 복제본은 기존 `origin` 연결을 제거하고 새 저장소만 `origin`으로 등록한다.

새 저장소의 기본 브랜치는 `main`을 사용한다. 필터링된 RAG 이력 위에 독립 프로젝트 정리 커밋을 추가한 후 새 원격으로 push한다.

새 원격 저장소가 준비되기 전까지는 필터링된 로컬 저장소를 보존하며 기존 원격으로 push하지 않는다.

## 10. 실패 대응

- 이력 필터링 결과에 기존 프로젝트 파일이 남으면 경로 목록을 수정해 복제부터 다시 수행한다.
- 필요한 RAG 커밋이 사라지면 해당 파일 경로를 필터 대상에 추가하고 다시 수행한다.
- 공유 파일의 과거 내용 때문에 보안상 제거가 필요한 문자열이 남으면 추가 이력 재작성으로 제거한다.
- 테스트가 실패하면 새 저장소의 정리 커밋에서 수정하며 원본 브랜치를 변경하지 않는다.
- 새 원격 push 전 `git log`, `git status`, 추적 파일 목록과 비밀값 검사를 최종 확인한다.
