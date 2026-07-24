# RAG Standalone Repository Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `codex/pgvector-rag-demo` 브랜치의 RAG 관련 Git 이력을 보존하면서 `C:\Users\kimyo\pgvector-rag-demo`에 독립 실행 가능한 새 저장소를 만든다.

**Architecture:** 원본 `ai-server` 저장소는 읽기 전용 원본으로 유지하고, 새 폴더에 단일 브랜치를 복제한 뒤 `git filter-repo`로 RAG 경로만 남긴다. 필터링된 저장소에서 기존 채팅 코드와 런타임 의존성을 제거하고 FastAPI, PostgreSQL + pgvector, OpenAI 호환 LLM으로 구성된 독립 프로젝트로 정리한다.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, OpenAI Python SDK, PostgreSQL 16, pgvector, psycopg2, PyMuPDF, pdfplumber, Docker Compose, unittest, git-filter-repo

## Global Constraints

- 원본 저장소 `C:\Users\kimyo\ai-server`와 worktree `C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo`의 파일과 Git 이력을 수정하거나 삭제하지 않는다.
- 새 저장소 경로는 `C:\Users\kimyo\pgvector-rag-demo`를 사용한다.
- 이력 필터링 결과에서 커밋 SHA 변경은 허용하지만 작성자, 작성 시각, 메시지와 RAG 변경 순서를 보존한다.
- `.env`, `.venv`, `data`, 실제 API 키와 로컬 비밀번호는 새 Git 이력에 포함하지 않는다.
- 첫 분리에서는 `db/`, `entity/`, `routers/`, `util/` 모듈 구조를 유지하고 `app/` 재배치는 하지 않는다.
- 새 저장소의 기본 브랜치는 `main`을 사용한다.
- 새 원격 URL을 사용자에게 받기 전에는 어떤 원격에도 push하지 않는다.
- 코드 변경은 테스트를 먼저 실패시키고 최소 구현으로 통과시키는 순서로 수행한다.

## Target File Structure

```text
C:\Users\kimyo\pgvector-rag-demo
|-- db/
|   `-- rag.py
|-- docker/
|   `-- postgres/init/001_rag.sql
|-- docs/
|-- entity/
|   `-- rag.py
|-- routers/
|   `-- rags.py
|-- static/
|   `-- rag-demo.html
|-- tests/
|-- util/
|   |-- rag_assets.py
|   |-- rag_embeddings.py
|   |-- rag_llm.py
|   |-- rag_pdf.py
|   |-- rag_prompt.py
|   `-- rag_text.py
|-- .env.example
|-- .gitignore
|-- Dockerfile
|-- README.md
|-- docker-compose.yml
|-- requirements.txt
`-- server.py
```

---

### Task 1: Create the Filtered Repository Without Touching the Source

**Files:**
- Source: `C:\Users\kimyo\ai-server`
- Create: `C:\Users\kimyo\pgvector-rag-demo`
- Preserve: `C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo`

**Interfaces:**
- Consumes: source branch `codex/pgvector-rag-demo` whose tip contains this implementation plan
- Produces: local repository `C:\Users\kimyo\pgvector-rag-demo` with filtered RAG history on branch `main`

- [ ] **Step 1: Record the source state**

Run:

```powershell
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo rev-parse HEAD
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo log -1 --format="%s"
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo status --short
```

Expected:

- the first command prints a 40-character commit SHA;
- the second command prints `docs: plan standalone RAG repository extraction`;
- the status contains only ` M .env`.

Do not continue if tracked source files other than `.env` are modified.

- [ ] **Step 2: Verify the destination does not already exist**

Run:

```powershell
$destination = "C:\Users\kimyo\pgvector-rag-demo"
if (Test-Path -LiteralPath $destination) {
    throw "Destination already exists: $destination"
}
```

Expected: command exits successfully with no output.

- [ ] **Step 3: Install git-filter-repo in a disposable tool environment**

Run:

```powershell
$toolVenv = Join-Path $env:TEMP "rag-filter-repo-tools"
& C:\Users\kimyo\ai-server\.venv\Scripts\python.exe -m venv $toolVenv
& "$toolVenv\Scripts\python.exe" -m pip install git-filter-repo
& "$toolVenv\Scripts\git-filter-repo.exe" --version
```

Expected: installation succeeds and the final command prints a git-filter-repo version.

- [ ] **Step 4: Clone only the RAG feature branch**

Run:

```powershell
git clone --no-local --single-branch --branch codex/pgvector-rag-demo `
    C:\Users\kimyo\ai-server `
    C:\Users\kimyo\pgvector-rag-demo
```

Expected: clone completes and the destination tip has commit message `docs: plan standalone RAG repository extraction`.

- [ ] **Step 5: Filter the clone to RAG paths**

Run from `C:\Users\kimyo\pgvector-rag-demo`:

```powershell
$filterRepo = Join-Path $env:TEMP "rag-filter-repo-tools\Scripts\git-filter-repo.exe"
& $filterRepo --force `
    --path .gitignore `
    --path db/rag.py `
    --path docker/postgres/init `
    --path docker-compose.yml `
    --path docs/rag-demo-spec.md `
    --path docs/superpowers/plans/2026-06-25-pgvector-rag-demo.md `
    --path docs/superpowers/plans/2026-07-24-rag-standalone-repository.md `
    --path docs/superpowers/specs/2026-06-25-pgvector-rag-demo-design.md `
    --path docs/superpowers/specs/2026-07-24-rag-standalone-repository-design.md `
    --path entity/rag.py `
    --path routers/rags.py `
    --path server.py `
    --path static/rag-demo.html `
    --path tests `
    --path util/rag_assets.py `
    --path util/rag_embeddings.py `
    --path util/rag_llm.py `
    --path util/rag_pdf.py `
    --path util/rag_prompt.py `
    --path util/rag_text.py
```

Expected: filtering completes, `.env` is absent from all commits, and the old `origin` is removed by git-filter-repo.

- [ ] **Step 6: Rename the filtered branch and inspect history**

Run:

```powershell
git branch -M main
git remote -v
git log --oneline --decorate --max-count=20
git ls-files
```

Expected:

- `git remote -v` prints nothing.
- branch is `main`.
- RAG commit messages remain in chronological history.
- tracked files match the filter list.

- [ ] **Step 7: Verify the source state is unchanged**

Run:

```powershell
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo rev-parse HEAD
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo log -1 --format="%s"
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo status --short
```

Expected: tip message is still `docs: plan standalone RAG repository extraction` and only `.env` is modified.

---

### Task 2: Make FastAPI Start Without Existing Chat Modules

**Files:**
- Create: `C:\Users\kimyo\pgvector-rag-demo\tests\test_server.py`
- Modify: `C:\Users\kimyo\pgvector-rag-demo\server.py`

**Interfaces:**
- Consumes: `routers.rags.router`
- Produces: `server.app: FastAPI` exposing `/`, `/demo/rag`, and `/rags/*`

- [ ] **Step 1: Write the failing server isolation test**

Create `tests/test_server.py`:

```python
import unittest

from server import app


class ServerTest(unittest.TestCase):
    def test_server_registers_only_rag_application_routes(self):
        paths = {route.path for route in app.routes}

        self.assertIn("/", paths)
        self.assertIn("/demo/rag", paths)
        self.assertIn("/rags/documents", paths)
        self.assertIn("/rags/search", paths)
        self.assertIn("/rags/chat", paths)

    def test_server_does_not_register_legacy_chat_routes(self):
        paths = {route.path for route in app.routes}

        self.assertNotIn("/chat", paths)
        self.assertNotIn("/chatbots", paths)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```powershell
& C:\Users\kimyo\ai-server\.venv\Scripts\python.exe -m unittest tests.test_server -v
```

Expected: import fails because filtered `server.py` still imports removed `routers.chat` or `routers.chatbots`.

- [ ] **Step 3: Replace server.py with the standalone entrypoint**

Replace `server.py` with:

```python
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from routers import rags


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    yield


app = FastAPI(title="pgvector RAG Demo", lifespan=lifespan)
app.include_router(rags.router)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    return {"demo_url": "/demo/rag"}


@app.get("/demo/rag")
def rag_demo():
    return FileResponse(static_dir / "rag-demo.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
```

- [ ] **Step 4: Run the server isolation tests**

Run:

```powershell
& C:\Users\kimyo\ai-server\.venv\Scripts\python.exe -m unittest tests.test_server -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit the standalone entrypoint**

Run:

```powershell
git add server.py tests/test_server.py
git commit -m "refactor: isolate RAG FastAPI application"
```

Expected: one commit containing only `server.py` and `tests/test_server.py`.

---

### Task 3: Replace Legacy CHAT Environment Names With LLM Names

**Files:**
- Modify: `C:\Users\kimyo\pgvector-rag-demo\tests\test_rag_llm.py`
- Modify: `C:\Users\kimyo\pgvector-rag-demo\util\rag_llm.py`

**Interfaces:**
- Consumes: `LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `OPENAI_API_KEY`
- Produces: `build_llm_client() -> Any`, `create_chat_completion(messages, client=None) -> str`

- [ ] **Step 1: Change tests to require the LLM environment contract**

In `tests/test_rag_llm.py`, replace every test environment key as follows:

```text
CHAT_BASE_URL -> LLM_BASE_URL
CHAT_MODEL_NAME -> LLM_MODEL_NAME
CHAT_MAX_TOKENS -> LLM_MAX_TOKENS
CHAT_TEMPERATURE -> LLM_TEMPERATURE
```

Add this test:

```python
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
```

Replace the existing OpenAI API key test with:

```python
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
```

The missing-key test must use this environment:

```python
{"LLM_BASE_URL": "https://api.openai.com/v1"}
```

The custom-server test must use this environment and keep expecting the compatibility key `vllm`:

```python
{"LLM_BASE_URL": "http://llm.local/v1"}
```

- [ ] **Step 2: Run the LLM tests to verify they fail**

Run:

```powershell
& C:\Users\kimyo\ai-server\.venv\Scripts\python.exe -m unittest tests.test_rag_llm -v
```

Expected: tests fail because `util/rag_llm.py` still reads `CHAT_*`.

- [ ] **Step 3: Implement the LLM environment contract**

Replace `build_llm_client` and update the environment reads in `create_chat_completion`:

```python
def build_llm_client() -> Any:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if not base_url:
        raise RuntimeError("LLM_BASE_URL이 설정되어 있지 않습니다.")
    if OpenAI is None:
        raise RuntimeError("openai 패키지가 설치되어 있지 않습니다.")

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if _is_openai_base_url(base_url):
        api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "OpenAI LLM을 사용하려면 LLM_API_KEY 또는 OPENAI_API_KEY가 설정되어 있어야 합니다."
            )
    else:
        api_key = api_key or "vllm"

    return OpenAI(api_key=api_key, base_url=base_url)


def create_chat_completion(messages: list[dict[str, str]], client: Any | None = None) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model_name = os.getenv("LLM_MODEL_NAME", "").strip()
    if not base_url:
        raise RuntimeError("LLM_BASE_URL이 설정되어 있지 않습니다.")
    if not model_name:
        raise RuntimeError("LLM_MODEL_NAME이 설정되어 있지 않습니다.")

    llm_client = client or build_llm_client()
    completion_kwargs = {
        "model": model_name,
        "messages": messages,
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
    }
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "768"))
    if _is_openai_base_url(base_url):
        completion_kwargs["max_completion_tokens"] = max_tokens
    else:
        completion_kwargs["max_tokens"] = max_tokens

    response = llm_client.chat.completions.create(**completion_kwargs)
    return (response.choices[0].message.content or "").strip()
```

- [ ] **Step 4: Run the LLM tests**

Run:

```powershell
& C:\Users\kimyo\ai-server\.venv\Scripts\python.exe -m unittest tests.test_rag_llm -v
```

Expected: all LLM tests pass.

- [ ] **Step 5: Commit the environment rename**

Run:

```powershell
git add util/rag_llm.py tests/test_rag_llm.py
git commit -m "refactor: use standalone LLM configuration"
```

---

### Task 4: Define the Standalone Python and Secret Configuration

**Files:**
- Create: `C:\Users\kimyo\pgvector-rag-demo\.env.example`
- Create: `C:\Users\kimyo\pgvector-rag-demo\requirements.txt`
- Modify: `C:\Users\kimyo\pgvector-rag-demo\.gitignore`

**Interfaces:**
- Consumes: Python 3.12
- Produces: reproducible runtime dependencies and a secret-free environment template

- [ ] **Step 1: Create the minimal requirements.txt**

Create `requirements.txt`:

```text
fastapi==0.136.1
openai==2.41.1
pdfplumber==0.11.9
psycopg2-binary==2.9.12
PyMuPDF==1.26.7
python-dotenv==1.2.2
python-multipart==0.0.32
uvicorn==0.49.0
```

- [ ] **Step 2: Create the environment template**

Create `.env.example`:

```dotenv
RAG_DB_HOST=127.0.0.1
RAG_DB_PORT=15432
RAG_DB_NAME=rag_demo
RAG_DB_USER=rag_demo
RAG_DB_PASSWORD=change-me

OPENAI_API_KEY=
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_DIMENSIONS=1536

LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL_NAME=gpt-5.4-mini
LLM_API_KEY=
LLM_MAX_TOKENS=768
LLM_TEMPERATURE=0.2

RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
RAG_TOP_K=5
RAG_CONTEXT_MAX_CHARS=3000
RAG_ASSET_DIR=data/rag-assets
```

- [ ] **Step 3: Replace .gitignore with standalone exclusions**

Replace `.gitignore` with:

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.coverage
htmlcov/
data/rag-assets/
.idea/
.vscode/
```

- [ ] **Step 4: Verify a fresh virtual environment installs**

Run:

```powershell
& C:\Users\kimyo\ai-server\.venv\Scripts\python.exe -m venv C:\Users\kimyo\pgvector-rag-demo\.venv
& C:\Users\kimyo\pgvector-rag-demo\.venv\Scripts\python.exe -m pip install --upgrade pip
& C:\Users\kimyo\pgvector-rag-demo\.venv\Scripts\python.exe -m pip install -r C:\Users\kimyo\pgvector-rag-demo\requirements.txt
& C:\Users\kimyo\pgvector-rag-demo\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: dependency installation succeeds and the full test suite ends with `OK`.

- [ ] **Step 5: Verify secret files are ignored**

Run:

```powershell
Copy-Item .env.example .env
git status --short
git check-ignore -v .env .venv
```

Expected: `.env` and `.venv` are ignored and do not appear as untracked files.

- [ ] **Step 6: Commit dependency and environment files**

Run:

```powershell
git add .gitignore .env.example requirements.txt
git commit -m "build: define standalone RAG dependencies"
```

---

### Task 5: Replace the Existing Docker Runtime

**Files:**
- Create: `C:\Users\kimyo\pgvector-rag-demo\Dockerfile`
- Modify: `C:\Users\kimyo\pgvector-rag-demo\docker-compose.yml`
- Test: Dockerfile build and `docker compose config`

**Interfaces:**
- Consumes: `requirements.txt`, `server:app`, `docker/postgres/init/001_rag.sql`
- Produces: `rag-api` and `rag-postgres` Docker Compose services

- [ ] **Step 1: Create the standalone Dockerfile**

Create `Dockerfile`:

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: Replace docker-compose.yml**

Replace `docker-compose.yml` with:

```yaml
services:
  rag-api:
    build:
      context: .
    env_file:
      - .env
    environment:
      RAG_DB_HOST: rag-postgres
      RAG_DB_PORT: 5432
    ports:
      - "8000:8000"
    volumes:
      - rag_assets_data:/app/data/rag-assets
    depends_on:
      rag-postgres:
        condition: service_healthy

  rag-postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_DB: ${RAG_DB_NAME:-rag_demo}
      POSTGRES_USER: ${RAG_DB_USER:-rag_demo}
      POSTGRES_PASSWORD: ${RAG_DB_PASSWORD:-rag_demo_password}
    ports:
      - "${RAG_DB_PORT:-15432}:5432"
    volumes:
      - rag_postgres_data:/var/lib/postgresql/data
      - ./docker/postgres/init:/docker-entrypoint-initdb.d:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}"]
      interval: 5s
      timeout: 5s
      retries: 10

volumes:
  rag_assets_data:
  rag_postgres_data:
```

- [ ] **Step 3: Validate the Compose model**

Run:

```powershell
docker compose --env-file .env.example config
```

Expected: normalized Compose YAML is printed with no errors and contains `rag-api` and `rag-postgres`.

- [ ] **Step 4: Build the API image**

Run:

```powershell
docker compose --env-file .env.example build rag-api
```

Expected: image build completes successfully using `python:3.12-slim`; no `oldfoxjh/ai-server` reference appears.

- [ ] **Step 5: Commit the Docker runtime**

Run:

```powershell
git add Dockerfile docker-compose.yml
git commit -m "build: add standalone RAG containers"
```

---

### Task 6: Write Standalone Usage Documentation

**Files:**
- Create: `C:\Users\kimyo\pgvector-rag-demo\README.md`
- Modify: `C:\Users\kimyo\pgvector-rag-demo\docs\rag-demo-spec.md`

**Interfaces:**
- Consumes: `.env.example`, Docker Compose services, local virtual environment commands
- Produces: complete setup, execution, testing, and architecture documentation

- [ ] **Step 1: Create README.md**

Create `README.md` with these exact sections and commands:

````markdown
# pgvector RAG Demo

PDF, Markdown, TXT 문서를 업로드하고 OpenAI Embedding과 PostgreSQL pgvector로 관련 청크를 검색한 뒤 LLM 답변을 생성하는 데모 프로젝트입니다.

## 구성

- FastAPI: 문서 업로드, 검색, 채팅 API와 데모 UI
- PostgreSQL 16 + pgvector: 문서, 청크, 1536차원 임베딩 저장
- OpenAI `text-embedding-3-small`: 문서와 질문 임베딩
- OpenAI 또는 OpenAI 호환 LLM: 최종 답변 생성
- PyMuPDF + pdfplumber: PDF 텍스트, 표, 이미지 추출

## 준비

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env`에 `OPENAI_API_KEY`와 사용할 LLM 설정을 입력합니다.

## 로컬 실행

```powershell
docker compose up -d rag-postgres
.\.venv\Scripts\Activate.ps1
python -m uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

브라우저에서 `http://127.0.0.1:8000/demo/rag`를 엽니다.

## 전체 Docker 실행

```powershell
docker compose up -d --build
docker compose ps
```

## 테스트

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
```

## 종료

```powershell
docker compose down
```

DB 데이터까지 삭제하려는 경우에만 `docker compose down -v`를 사용합니다.

## 현재 제한

- OCR과 Vision 이미지 설명은 아직 구현하지 않았습니다.
- 사용자 인증과 권한 검증은 데모 범위에 포함하지 않습니다.
- 원본 PDF 바이너리는 DB에 저장하지 않습니다.
````

- [ ] **Step 2: Update the specification terminology**

In `docs/rag-demo-spec.md`:

- replace active `CHAT_BASE_URL` references with `LLM_BASE_URL`;
- replace active `CHAT_MODEL_NAME` references with `LLM_MODEL_NAME`;
- replace active `CHAT_MAX_TOKENS` references with `LLM_MAX_TOKENS`;
- replace active `CHAT_TEMPERATURE` references with `LLM_TEMPERATURE`;
- add `LLM_API_KEY` and its fallback to `OPENAI_API_KEY`;
- remove descriptions that imply the API is part of the original `ai-server` service;
- keep OCR and Vision explicitly deferred.

- [ ] **Step 3: Check documentation commands and stale names**

Run:

```powershell
rg -n "CHAT_|oldfoxjh/ai-server|routers\.chat|routers\.chatbots" `
    README.md docs/rag-demo-spec.md .env.example
docker compose --env-file .env.example config
```

Expected: `rg` finds no active legacy configuration or old image references.

- [ ] **Step 4: Commit the standalone documentation**

Run:

```powershell
git add README.md docs/rag-demo-spec.md
git commit -m "docs: document standalone RAG setup"
```

---

### Task 7: Run Full Isolation, Runtime, and History Verification

**Files:**
- Verify: all tracked files in `C:\Users\kimyo\pgvector-rag-demo`
- Preserve: source repository and worktree

**Interfaces:**
- Consumes: completed standalone repository
- Produces: evidence that code, runtime, history, and secrets are isolated

- [ ] **Step 1: Run the complete Python test suite in the new environment**

Run:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: all tests pass and the final output is `OK`.

- [ ] **Step 2: Search for legacy runtime dependencies**

Run:

```powershell
$legacy = rg -n `
    "from routers import chat|import db\.common|import db\.chatbots|db\.users|entity\.chatbot|entity\.chat|util\.chat|CHAT_" `
    --glob "*.py" `
    --glob "*.html" `
    --glob "*.md" `
    --glob "*.yml" `
    --glob "*.yaml" `
    --glob "*.example" `
    --glob "!docs/superpowers/**"
if ($LASTEXITCODE -eq 0) {
    $legacy
    throw "Legacy runtime references remain."
}
```

Expected: no legacy runtime references remain. Historical migration documents may be excluded from this check if they intentionally name the source system.

- [ ] **Step 3: Verify the tracked file boundary**

Run:

```powershell
git ls-files
git status --short
```

Expected:

- only RAG code, tests, Docker files, docs, and templates are tracked;
- `.env`, `.venv`, `data`, old chat code, old user code, and old common DB code are absent;
- working tree is clean.

- [ ] **Step 4: Scan the complete filtered history for likely secrets**

Run:

```powershell
$history = git log -p --all
$secretMatches = $history | Select-String -Pattern `
    "sk-[A-Za-z0-9_-]{16,}", `
    "OPENAI_API_KEY\s*=\s*[^+\-\s#][^\s]*", `
    "LLM_API_KEY\s*=\s*[^+\-\s#][^\s]*"
if ($secretMatches) {
    $secretMatches
    throw "Potential secret found in Git history."
}
```

Expected: no matches.

- [ ] **Step 5: Start PostgreSQL and run an API smoke test**

Run:

```powershell
$env:RAG_DB_PORT = "25432"
if (Get-NetTCPConnection -LocalPort 25432 -ErrorAction SilentlyContinue) {
    throw "Port 25432 is already in use."
}
docker compose up -d rag-postgres
docker compose ps
& .\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

In a second PowerShell session:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/rags/documents
Invoke-WebRequest http://127.0.0.1:8000/demo/rag -UseBasicParsing
```

Expected:

- root response contains `demo_url` equal to `/demo/rag`;
- document list request returns an empty or populated `documents` array through PostgreSQL;
- demo request returns HTTP 200;
- PostgreSQL is healthy.

Stop Uvicorn with `Ctrl+C`. Keep PostgreSQL running only if further manual verification is needed.

- [ ] **Step 6: Verify the original repository again**

Run:

```powershell
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo rev-parse HEAD
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo log -1 --format="%s"
git -C C:\Users\kimyo\ai-server\.worktrees\codex-pgvector-rag-demo status --short
```

Expected: original tip message remains `docs: plan standalone RAG repository extraction` and its pre-existing `.env` modification is unchanged.

- [ ] **Step 7: Record final repository state**

Run:

```powershell
git log --oneline --decorate --max-count=20
git status --short
git remote -v
```

Expected:

- filtered RAG history is followed by standalone cleanup commits;
- working tree is clean;
- no remote is configured.

---

### Task 8: Connect the User-Created Remote and Push

**Files:**
- Modify: local Git configuration in `C:\Users\kimyo\pgvector-rag-demo\.git`

**Interfaces:**
- Consumes: exact empty-repository URL supplied by the user through `NEW_RAG_REMOTE_URL`
- Produces: remote branch `origin/main`

- [ ] **Step 1: Ask for the exact new repository URL**

The repository must be empty and must not contain an auto-generated README, license, or `.gitignore`. Do not derive or guess the owner or URL.

- [ ] **Step 2: Validate the supplied URL**

Run after assigning the exact user-provided URL:

```powershell
$env:NEW_RAG_REMOTE_URL = Read-Host "새 RAG 저장소 URL"
if ([string]::IsNullOrWhiteSpace($env:NEW_RAG_REMOTE_URL)) {
    throw "NEW_RAG_REMOTE_URL is required."
}
git ls-remote $env:NEW_RAG_REMOTE_URL
```

Expected: authentication succeeds and the empty remote returns no refs.

- [ ] **Step 3: Add the new origin**

Run:

```powershell
git remote add origin $env:NEW_RAG_REMOTE_URL
git remote -v
```

Expected: fetch and push URLs both point only to the new RAG repository.

- [ ] **Step 4: Push main after explicit external-action approval**

Run:

```powershell
git push -u origin main
```

Expected: `main` is created remotely and the local branch tracks `origin/main`.

- [ ] **Step 5: Verify the remote history and repository contents**

Run:

```powershell
git status --short
git branch -vv
git log --oneline origin/main --max-count=20
```

Expected: working tree is clean, `main` tracks `origin/main`, and filtered RAG history plus standalone cleanup commits are visible.
