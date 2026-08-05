# pgvector RAG Demo

PDF, Markdown, TXT 문서를 업로드하고 OpenAI Embedding과 PostgreSQL pgvector로 관련 청크를 검색한 뒤 LLM 답변을 생성하는 데모 프로젝트입니다.

## 구성

- FastAPI: 문서 업로드, 검색, 채팅 API와 데모 UI
- PostgreSQL 16 + pgvector: 문서, 청크, 1536차원 임베딩 저장
- OpenAI `text-embedding-3-small`: 문서와 질문 임베딩
- OpenAI 또는 OpenAI 호환 LLM: 최종 답변 생성
- PyMuPDF + pdfplumber: PDF 텍스트, 표, 이미지 추출
- OpenAI `gpt-5.4-mini`: 선별된 스캔 페이지 OCR과 이미지 Vision 분석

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

`LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`를 설정합니다. URL의 스킴이 `https`이고 호스트가 정확히 `api.openai.com`일 때만, 비어 있는 `LLM_API_KEY`를 `OPENAI_API_KEY`로 대체하고 `max_completion_tokens`를 사용합니다. 그 밖의 OpenAI 호환 서버는 자체 `LLM_API_KEY` 또는 초기화용 기본값 `vllm`을 사용하며 `max_tokens`를 사용합니다.

## 구조화 멀티모달 검색과 채팅

PDF는 본문, 표, OCR 결과, 그림을 각각 `chunk_type`이 있는 구조화 청크로 저장합니다. 본문과 OCR은 문장 경계에서 나누고, `RAG_CHUNK_OVERLAP_SENTENCES=1`의 기본 문장 단위 overlap은 이전 청크의 마지막 한 문장입니다. 표 청크는 표의 머리글을 유지하고, 그림 청크는 같은 페이지의 주변 본문, 그림 설명, Vision 결과를 함께 사용해 검색용 `embedding_text`를 만듭니다.

`embedding_text`에서는 화면 표시용 Markdown 이미지 링크의 URL, `<!-- ... -->` 형식의 URL, HTML 메타데이터와 일반적인 그림 제목을 제거합니다. 반면 검색 API와 채팅 응답의 `sources`는 `chunk_type`, 페이지, 이미지 순번, `asset_filename`을 유지하므로 UI가 원본 그림을 다시 찾을 수 있습니다. 구조화 청크와 `embedding_text`는 새 업로드부터 생성됩니다. 이전 형식으로 저장한 기존 문서는 다시 업로드해야 새 검색 동작을 사용합니다.

검색된 그림을 채팅 모델에 첨부하는 기능은 다음 환경 변수로 제어합니다.

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `RAG_CHAT_ATTACH_IMAGES` | `true` | 검색된 그림 첨부 활성화 여부 |
| `RAG_CHAT_MAX_IMAGES` | `3` | 채팅 한 요청에 첨부할 최대 그림 수 |
| `RAG_CHAT_MAX_IMAGE_SIDE` | `2048` | 첨부 전에 축소하는 최대 긴 변(px) |
| `RAG_CHAT_ALLOW_CUSTOM_VISION` | `false` | OpenAI가 아닌 호환 LLM에 그림 전송을 명시적으로 허용 |

기본 구성에서는 OpenAI의 정확한 HTTPS 호스트에만 그림을 보냅니다. 허용된 경우에도 선택된 검색 그림만 LLM에 전송하며, 검색되지 않은 자산이나 원본 PDF 전체를 전송하지 않습니다. 선택된 검색 그림은 구성된 LLM 제공자에게 외부 전송될 수 있습니다. 그림은 모델 요청의 data URL로 전달되므로, 민감한 문서의 외부 전송 정책과 모델 제공자의 데이터 처리 조건을 먼저 확인해야 합니다.

## PDF OCR 및 Vision 설정

PDF는 먼저 로컬에서 텍스트, 표, 내장 이미지를 추출합니다. 정규화된 페이지 텍스트가 기본 `80자 미만`인 페이지를 OCR 후보로 자동 선별해 `150` DPI PNG로 렌더링하고, 앞에서부터 최대 `30`페이지만 처리합니다. 내장 이미지는 짧은 변 `100`px와 면적 `40000`px² 기준으로 작은 이미지를 제외하고, SHA-256이 같은 중복 이미지를 제외한 뒤 앞에서부터 최대 `40`개를 Vision으로 분석합니다. 전송할 이미지의 긴 변은 최대 `2048`px로 줄입니다.

각 페이지에서 정규화된 텍스트가 80자 이상이고 크기·중복·개수 필터를 통과해 선별된 이미지가 없는 텍스트 전용 PDF는 OCR 또는 Vision API를 호출하지 않습니다. 이 조건은 OCR/Vision 추가 호출에만 해당하며, 저장할 청크의 OpenAI 임베딩 호출은 기존과 같이 실행됩니다. 반대로 저텍스트 OCR 후보나 선별된 이미지가 있으면 `gpt-5.4-mini` 호출이 순차 실행되므로 대상 수에 따라 API 비용과 업로드 지연이 증가합니다.

OCR과 Vision은 독립적으로 끌 수 있습니다. `RAG_OCR_ENABLED=false`는 저텍스트 페이지 렌더링과 OCR 호출을 비활성화하고, `RAG_VISION_ENABLED=false`는 이미지 선별과 Vision 호출을 비활성화합니다. 작은 이미지와 중복 이미지는 기능이 활성화되어도 호출 대상에서 제외됩니다.

개별 OCR 또는 Vision 호출 실패와 처리 한도 초과는 부분 성공으로 처리합니다. 성공한 보강 결과와 문서는 계속 저장되며, UI에는 OCR·이미지 성공 수, 제외 수, 경고 수가 요약됩니다. 인증·권한 또는 클라이언트 구성처럼 이후 호출도 실패할 `fatal` 오류는 현재 문서의 남은 원격 분석을 중단하지만, 로컬 추출과 이후 저장이 가능하면 업로드 자체는 부분 성공으로 끝납니다.

## 로컬 실행

```powershell
docker compose up -d rag-postgres
.\.venv\Scripts\Activate.ps1
python -m uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

브라우저에서 `http://127.0.0.1:8000/demo/rag`를 엽니다.

## 기존 PostgreSQL DB migration

이미 생성된 PostgreSQL 볼륨은 init 스크립트를 자동으로 다시 실행하지 않습니다. 기존 DB에 구조화 청크 열을 추가하려면 현재 `rag-postgres` 컨테이너에서 다음 명령을 한 번 실행합니다.

```powershell
docker compose exec -T rag-postgres psql -U rag_demo -d rag_demo -f /docker-entrypoint-initdb.d/002_structured_chunks.sql
```

기본값과 다른 DB 사용자나 이름을 사용하면 명령의 `rag_demo` 값을 `.env`의 `RAG_DB_USER`, `RAG_DB_NAME` 값으로 바꿉니다. 이 migration은 열을 추가하는 DDL이지만, 실행 전 백업과 대상 확인은 운영 절차에 따라 별도로 수행해야 합니다. migration 뒤에도 기존 문서는 다시 업로드해야 `embedding_text`, `chunk_type`, 페이지와 그림 메타데이터가 채워집니다.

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

PostgreSQL을 실제로 사용하는 통합 테스트는 기본 단위 테스트와 분리되어 있다. 사용 중인 개발 DB와 8000/15432 서비스를 건드리지 않도록 26432 포트와 별도 Compose 프로젝트를 사용한다.

```powershell
$env:RAG_DB_PORT = "26432"
$env:RAG_DB_PASSWORD = "rag-structured-integration-password"
$env:RAG_RUN_INTEGRATION = "1"
docker compose -p rag-structured-integration up -d rag-postgres
.\.venv\Scripts\python.exe -m unittest tests.test_rag_integration.RagPostgresqlIntegrationTest -v
docker compose -p rag-structured-integration down -v --remove-orphans
Remove-Item Env:RAG_RUN_INTEGRATION
Remove-Item Env:RAG_DB_PASSWORD
Remove-Item Env:RAG_DB_PORT
```

위 PowerShell 설정은 `RAG_RUN_INTEGRATION=1`로 opt-in 하는 것과 같다.

통합 테스트는 OpenAI에 요청하지 않는다. 임베딩은 결정적인 fake embedding으로, Vision 분석과 채팅 완료는 입력을 검증하는 fake Vision/chat으로 대체한다. 테스트가 만든 DB 행과 이미지 자산은 종료 전에 삭제한다.

실제 OpenAI Vision 테스트는 기본 테스트 실행에서 건너뛰며 `RAG_RUN_VISION_INTEGRATION=1`을 명시한 경우에만 실행합니다. 이 opt-in live test는 실제 API를 한 번 호출해 소액의 비용과 네트워크 지연이 발생하므로 사용자가 비용 발생에 동의한 경우에만 별도로 실행합니다.

```powershell
$env:RAG_RUN_VISION_INTEGRATION = "1"
python -m unittest tests.test_rag_vision_live -v
Remove-Item Env:RAG_RUN_VISION_INTEGRATION
```

## 종료

```powershell
docker compose down
```

DB 데이터까지 제거하려는 경우에만 `docker compose down -v`를 사용합니다.

## 현재 제한

- 사용자 인증과 권한 검증은 데모 범위에 포함하지 않습니다.
- 원본 PDF 바이너리는 DB에 저장하지 않습니다.
- OCR과 Vision은 업로드 요청의 threadpool 안에서 순차 실행하며, 비동기 작업 큐나 작업 취소 기능은 없습니다.
