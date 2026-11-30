# pgvector RAG Demo

Kordoc 지원 문서와 스캔 이미지를 Markdown으로 정규화하고, OpenAI Embedding과 OpenSearch 하이브리드 검색으로 관련 청크를 찾은 뒤 LLM 답변을 생성하는 데모 프로젝트입니다.

## 기준 버전 범위

`codex/kordoc-modular-baseline`은 `reusable-kordoc`의 Kordoc 통합과 공통 파이프라인 모듈화를 기준으로 분리한 버전입니다. 범용 FAQ CSV 등록은 유지하며 evaluation 도구와 SPACEIN 전용 질문 분기·서비스 연동은 포함하지 않습니다.

`rag_pipeline/core`는 데이터 모델·포트와 등록·검색·답변 흐름을 정의하고, `rag_pipeline/adapters`가 Kordoc·임베딩·PostgreSQL·OpenSearch·자산 저장·LLM을 연결합니다. HTTP 진입점은 `routers/rags.py`, 작업 실행은 `rag_pipeline/worker.py`가 담당합니다.

## 구성

- FastAPI: 업로드 검증·작업 접수, 상태 조회, 검색·채팅 API와 데모 UI
- Python Worker: PostgreSQL 작업 claim/lease·문서 변환·임베딩·색인, 기본 1초 idle polling
- OpenSearch 3.8.0: BM25 키워드 검색 + Lucene HNSW 벡터 검색, RRF 순위 결합
- PostgreSQL 16 + pgvector: 문서, 청크, 1536차원 임베딩 저장
- OpenAI `text-embedding-3-small`: 문서와 질문 임베딩
- OpenAI 또는 OpenAI 호환 LLM: 최종 답변 생성
- Kordoc 4.21.23: PDF, HWP/HWPX/HWPML, XLS/XLSX, DOCX, PPTX, PNG/JPEG/WebP를 GFM Markdown과 이미지 자산으로 변환
- Kordoc 로컬 OCR: 스캔 이미지와 텍스트 품질이 낮은 PDF를 자동 인식

## Kordoc 문서 변환

Python Worker 프로세스는 시작할 때 protocol 2 Kordoc 워커 하나를 실행하고 문서 작업에서 재사용한 뒤 종료 시 닫습니다. API는 Node.js 프로세스를 시작하지 않습니다. 표는 GFM으로 변환하고 반복 머리글·바닥글은 제거하며, 추출 이미지는 문서별 자산 디렉터리에 저장합니다. PDF는 먼저 일반 파싱한 뒤 품질 판정이 OCR 필요일 때 한 번 재시도하고, PNG/JPEG/WebP는 처음부터 OCR을 사용합니다.

지원 확장자는 `.pdf`, `.hwp`, `.hwpx`, `.hml`, `.hwpml`, `.xls`, `.xlsx`, `.docx`, `.pptx`, `.png`, `.jpg`, `.jpeg`, `.webp`입니다. FAQ용 `.csv`는 기존 행 단위 importer로 별도 처리합니다. 업로드 시 확장자, MIME 형식, 파일 시그니처가 모두 확인되며 `.txt`와 `.md`는 Kordoc 경로에서 지원하지 않습니다.

Kordoc 실행 파일·버전·타임아웃과 페이지/Markdown/이미지 한도는 `.env.example`의 `RAG_KORDOC_*` 변수로 조정할 수 있습니다. 기본 설치 위치는 `runtime/kordoc/node_modules/kordoc`이며 Node.js 20 이상이 필요합니다.

## 준비

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env`에 강력한 로컬 DB 비밀번호를 `RAG_DB_PASSWORD`로 입력한 뒤, `OPENAI_API_KEY`와 사용할 LLM 설정을 입력합니다. 빈 DB 비밀번호에서는 Docker Compose가 시작되지 않고, 로컬 서버의 RAG DB API 요청도 실패합니다. `RAG_DB_PASSWORD`는 PostgreSQL 볼륨의 첫 실행 전에 정해야 합니다. 이미 초기화된 로컬 DB의 비밀번호를 바꾸려면 PostgreSQL 역할 비밀번호를 별도로 변경하거나, 개발 데이터 삭제를 허용할 때만 볼륨을 새로 만들어야 합니다.

이 프로젝트는 인증과 권한 검증이 없는 로컬 전용 데모입니다. API와 PostgreSQL 포트는 기본적으로 `127.0.0.1`에만 바인딩하며, 공개 네트워크에 노출하거나 운영 서비스로 사용하면 안 됩니다.

## LLM 설정

`LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_REASONING_EFFORT`를 설정합니다. URL의 스킴이 `https`이고 호스트가 정확히 `api.openai.com`일 때만, 비어 있는 `LLM_API_KEY`를 `OPENAI_API_KEY`로 대체하고 `max_completion_tokens`를 사용합니다. 그 밖의 OpenAI 호환 서버는 자체 `LLM_API_KEY` 또는 초기화용 기본값 `vllm`을 사용하며 `max_tokens`를 사용합니다.

`gpt-6-luna`는 reasoning effort 기본값을 `medium`, `gpt-5.4`와 `gpt-5.4-mini`는 `none`으로 기록합니다. `LLM_REASONING_EFFORT=none`일 때만 `temperature`를 요청에 포함하고, `low` 이상에서는 호환 오류를 피하기 위해 생략합니다. 모델 비교 시 추론 강도까지 같은 조건으로 맞추려면 두 모델 모두 `LLM_REASONING_EFFORT=none`을 명시하세요.

## 구조화 멀티모달 검색과 채팅

Kordoc이 반환한 문단, GFM 표, 그림을 `chunk_type`이 있는 구조화 청크로 저장합니다. 일반 텍스트와 OCR 결과는 문장 경계에서 나누고, `RAG_CHUNK_OVERLAP_SENTENCES=1`의 기본 문장 단위 overlap은 이전 청크의 마지막 한 문장입니다. 청크 크기보다 긴 한 문장은 안전한 공백에서 나누고, 공백이 없는 긴 토큰은 청크 크기로 제한해 나눕니다. 표의 `content`는 읽을 수 있는 Markdown을 유지하지만 `embedding_text`는 구분선과 파이프가 없는 행 중심 일반 텍스트입니다. 그림 청크의 `embedding_text`에는 Kordoc이 추출한 캡션이나 파일명과 같은 페이지의 주변 문맥을 사용합니다.

Kordoc이 제공한 그림·표 캡션과 페이지 정보는 해당 요소의 메타데이터로 보존합니다. 그림은 SHA-256으로 중복을 제거하므로 반복 머리글·바닥글에 포함된 같은 로고가 페이지마다 별도 자산으로 쌓이지 않습니다. 별도의 업로드 단계 Vision 분석은 수행하지 않으며, 캡션이 없을 때는 안전한 그림 순번과 파일명을 사용합니다.

저장되는 `content`와 `embedding_text`에서는 Markdown 이미지 목적지, 참조 정의, 내부 자산 URL과 `<!-- ... -->` HTML 메타데이터를 제거하고 의미 있는 대체 텍스트, 캡션, OCR 결과는 유지합니다. 같은 정제는 DB 저장, 검색 API `sources`, LLM 텍스트 문맥 경계에서 반복 적용되므로 이미지 URL이나 접근 토큰이 DB, API 출처, 텍스트 프롬프트에 포함되지 않습니다. `sources`는 `chunk_type`, 페이지, 이미지 순번, `asset_filename`을 유지하므로 UI가 허용된 자산 경로를 별도로 구성할 수 있습니다. 구조화 청크와 `embedding_text`는 새 업로드부터 생성됩니다. 이전 형식으로 저장한 기존 문서는 다시 업로드해야 새 검색 동작을 사용합니다.

기본 검색은 OpenSearch의 BM25와 코사인 기반 kNN 결과를 각각 최대 50개까지 가져와 RRF(k=60)로 결합합니다. 두 검색 모두 같은 사용자/컬렉션 범위 필터를 사용합니다. 반환되는 `similarity`는 호환 필드명이며 현재 값은 RRF 순위 점수이므로 코사인 유사도나 확률로 해석하면 안 됩니다. PostgreSQL에는 문서·청크·임베딩을 원본 데이터로 유지하여 실패 재시도와 재색인에 사용합니다. 이전 pgvector 정확 검색 어댑터는 호환/회귀 테스트용으로 유지합니다.

검색된 그림을 채팅 모델에 첨부하는 기능은 다음 환경 변수로 제어합니다.

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `RAG_CHAT_ATTACH_IMAGES` | `true` | 검색된 그림 첨부 활성화 여부 |
| `RAG_CHAT_MAX_IMAGES` | `3` | 채팅 한 요청에 첨부할 최대 그림 수 |
| `RAG_CHAT_MAX_IMAGE_SIDE` | `2048` | 첨부 전에 축소하는 최대 긴 변(px) |
| `RAG_CHAT_ALLOW_CUSTOM_VISION` | `false` | OpenAI가 아닌 호환 LLM에 그림 전송을 명시적으로 허용 |

기본 구성에서는 OpenAI의 정확한 HTTPS 호스트에만 그림을 보냅니다. 허용된 경우에도 선택된 검색 그림만 LLM에 전송하며, 검색되지 않은 자산이나 원본 문서 전체를 전송하지 않습니다. 선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있습니다. 그림은 모델 요청의 data URL로 전달되므로, 민감한 문서의 외부 전송 정책과 모델 제공자의 데이터 처리 조건을 먼저 확인해야 합니다.

## FAQ CSV 등록

기존 문서 업로드 API에 `.csv` 파일을 전달하면 FAQ 행 단위로 등록합니다. CSV는 UTF-8 또는 UTF-8 BOM 형식이어야 하며, 인용부호 안의 쉼표와 줄바꿈을 지원합니다. 열 매핑은 업로드 요청마다 받지 않고 다음 환경변수로 고정합니다.

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `RAG_FAQ_ID_COLUMN` | 빈 값 | 원본 FAQ ID 열. 비어 있으면 질문과 답변의 SHA-256 해시를 사용합니다. |
| `RAG_FAQ_QUESTION_COLUMN` | `question` | 필수 질문 열 |
| `RAG_FAQ_ANSWER_COLUMN` | `answer` | 필수 답변 열 |
| `RAG_FAQ_TITLE_COLUMN` | 빈 값 | 선택 제목 열. 비어 있거나 셀 값이 없으면 업로드 제목을 사용합니다. |

ID와 제목 열은 빈 값으로 두어도 됩니다. 질문·답변 열 이름은 비어 있거나 서로 같을 수 없으며, 선택한 ID·제목 열도 질문·답변 열과 겹칠 수 없습니다. 헤더 오류나 잘못된 인코딩은 저장 전에 파일 전체를 거부합니다. 빈 질문·답변 등 입력 문제는 행 단위 부분 실패로 기록하고 다른 정상 행은 계속 저장합니다. 일시적인 임베딩·DB·색인 오류는 작업 단위로 재시도하며, 이미 저장된 행은 고정 문서 ID로 재사용합니다. 작업 결과에는 전체 행 수, 성공·실패 수, 성공 문서 ID와 실패 행 번호·이유가 포함됩니다.

## 로컬 Kordoc 설치

Python 가상환경 외에 Node.js 20 이상이 필요합니다. 로컬 실행 전에 다음을 실행합니다. 첫 모델 준비에는 네트워크와 디스크 공간이 필요합니다. Docker 빌드에서는 같은 의존성과 OCR 모델 준비를 이미지 안에서 수행합니다.

```powershell
Push-Location runtime/kordoc
npm ci --omit=dev
node node_modules/kordoc/dist/cli.js check-ocr-models
Pop-Location
```

## 로컬 실행

```powershell
docker compose up -d rag-postgres rag-opensearch
.\.venv\Scripts\Activate.ps1
python -m uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

다른 터미널에서 같은 가상환경과 .env를 사용해 Worker를 실행합니다.

```powershell
python -m rag_pipeline.worker
```

브라우저에서 `http://127.0.0.1:8000/demo/rag`를 엽니다.

## 기존 PostgreSQL DB migration

이미 생성된 PostgreSQL 볼륨은 init 스크립트를 자동으로 다시 실행하지 않습니다. 기존 DB에 구조화 청크 열을 추가하려면 현재 `rag-postgres` 컨테이너에서 다음 명령을 한 번 실행합니다.

```powershell
docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -f /docker-entrypoint-initdb.d/002_structured_chunks.sql
docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -f /docker-entrypoint-initdb.d/003_generalized_documents.sql

docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -f /docker-entrypoint-initdb.d/004_jobs.sql
```

기본값과 다른 DB 사용자나 이름을 사용하면 명령의 `rag_demo` 값을 `.env`의 `RAG_DB_USER`, `RAG_DB_NAME` 값으로 바꿉니다. 이 migration은 열을 추가하는 DDL이지만, 실행 전 백업과 대상 확인은 운영 절차에 따라 별도로 수행해야 합니다. `003`은 기존 행의 `user_uuid`를 같은 `collection_id`로 유지하고, `source_type=legacy`, `source_id=문서 UUID`, `version=1`, `status=completed`, 빈 `metadata`로 보강합니다. migration 뒤에도 기존 문서는 다시 업로드해야 `embedding_text`, `chunk_type`, 페이지와 그림 메타데이터가 채워집니다.

기존 DB에 소규모 데이터에 맞지 않는 IVFFlat 인덱스가 이미 생성되어 있다면 다음 명령으로 검색용 보조 인덱스만 한 번 제거합니다. 문서, 청크와 임베딩 행은 삭제되지 않습니다.

```powershell
docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -c "DROP INDEX IF EXISTS idx_rag_chunks_embedding_cosine;"
```

## 전체 Docker 실행

기본 서비스는 `rag-api`, `rag-worker`, `rag-postgres`, `rag-opensearch` 4개입니다. API와 Worker는 동일한 Python 3.12 + Node.js 20.19.5 + Kordoc 4.21.23 이미지를 재사용하되 서로 다른 명령으로 실행합니다. Kordoc 프로세스는 Worker에서만 실행합니다.

API와 Worker는 `rag_assets_data`(추출 이미지)와 `rag_jobs_data`(원본 업로드)를 공유합니다. DB는 `rag_postgres_data`, 검색 색인은 `rag_opensearch_data`에 보관합니다. named volume은 Docker 호스트가 관리하며 별도 미디어 서버가 아닙니다. 기존 자산/DB 볼륨 이름은 유지합니다.

```powershell
docker compose up -d --build
docker compose ps
```

## 작업 접수·상태·재시도

`POST /rags/documents`는 크기(기본 20MiB), 파일 형식 또는 CSV 헤더를 검증한 뒤 HTTP 202와 `job.job_id`, `document_id`, `status=waiting`을 반환합니다. 파일은 공유 볼륨에, 작업 메타데이터는 PostgreSQL에 저장하며 API 요청 중에 변환/임베딩을 실행하지 않습니다.

`GET /rags/jobs?user_uuid=...`는 최근 작업 100개를, `GET /rags/jobs/{job_id}?user_uuid=...`는 해당 범위의 상태와 결과를 반환합니다. 완료 결과는 `job.result.document`/`processing` 또는 `job.result.import`에서 확인합니다. 상태는 `waiting → processing → completed / partially_completed / failed`입니다. 데모 UI도 접수 후 완료까지 상태를 조회합니다.

Worker는 할 일이 없을 때 `RAG_WORKER_POLL_SECONDS=1`만큼 대기합니다. `FOR UPDATE SKIP LOCKED`로 한 작업을 한 Worker에 할당하고, 기본 120초 lease를 처리 중 갱신합니다. 만료 작업은 재접수하며 최대 3회 재시도 후 실패합니다. 문서 오류는 즉시 실패 처리하고 DB/네트워크/색인 오류는 지수 backoff로 재시도합니다. 소유권 token을 잃은 Worker의 저장·상태 갱신은 차단합니다. 처리 의미는 at-least-once이며 DB에 이미 저장된 문서와 고정 청크 ID를 재사용해 중복을 방지합니다.

```powershell
# Worker 2개로 확장 (각 프로세스에 Kordoc 하나씩)
docker compose up -d --scale rag-worker=2
# 선택 운영 화면
docker compose --profile monitoring up -d rag-opensearch-dashboards
# 기존 DB 문서를 OpenSearch에 재색인 (외부 AI 호출 없음)
docker compose run --rm rag-worker python -m rag_pipeline.reindex
```

Dashboards는 선택 서비스이며 기본 4개에 포함되지 않습니다. 기존 DB 사용자는 먼저 `004_jobs.sql` migration을 실행하고 재색인해야 합니다. 이전 형식에 구조화 청크가 없다면 기존 문서는 다시 업로드해야 합니다. OpenSearch를 사용할 수 없으면 검색은 503으로 응답하며 자동으로 다른 검색 방식으로 전환하지 않습니다.

## 테스트

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
```

PostgreSQL을 실제로 사용하는 통합 테스트는 기본 단위 테스트와 분리되어 있다. 사용 중인 개발 DB와 8000/15432 서비스를 건드리지 않도록 아래 전용 프로젝트, 26432 포트, DB 사용자와 DB 이름을 모두 명시한다.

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

`COMPOSE_DISABLE_ENV_FILE=true`는 이 격리 실행에서 프로젝트 `.env`를 읽지 않게 합니다. `RAG_RUN_INTEGRATION=1`만으로는 충분하지 않습니다. 설정이 하나라도 없거나 프로젝트/DB 식별자가 다르거나 포트가 15432이면 테스트는 DB 연결 전에 실패합니다.

통합 테스트는 OpenAI에 요청하지 않습니다. 임베딩과 채팅 완료는 입력을 검증하는 결정적 fake 구현으로 대체하며, 테스트가 만든 DB 행과 이미지 자산은 종료 전에 삭제합니다.

## 종료

```powershell
docker compose down
```

DB 데이터까지 제거하려는 경우에만 `docker compose down -v`를 사용합니다.

## 현재 제한

- 사용자 인증과 권한 검증은 데모 범위에 포함하지 않습니다.
- 원본 업로드 바이너리는 DB에 넣지 않고 작업 파일 볼륨에 보관합니다. 완료/실패 원본을 자동 삭제하는 보관 정책은 아직 없으므로 저장 공간을 별도로 관리해야 합니다.
- Worker 프로세스당 한 작업을 순차 처리합니다. 작업 취소·원본 자동 보관기한은 아직 지원하지 않습니다.
