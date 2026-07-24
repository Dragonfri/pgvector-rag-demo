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

`.env`에 강력한 로컬 DB 비밀번호를 `RAG_DB_PASSWORD`로 입력한 뒤, `OPENAI_API_KEY`와 사용할 LLM 설정을 입력합니다. 빈 DB 비밀번호에서는 Docker Compose가 시작되지 않고, 로컬 서버의 RAG DB API 요청도 실패합니다. `RAG_DB_PASSWORD`는 PostgreSQL 볼륨의 첫 실행 전에 정해야 합니다. 이미 초기화된 로컬 DB의 비밀번호를 바꾸려면 PostgreSQL 역할 비밀번호를 별도로 변경하거나, 개발 데이터 삭제를 허용할 때만 볼륨을 새로 만들어야 합니다.

이 프로젝트는 인증과 권한 검증이 없는 로컬 전용 데모입니다. API와 PostgreSQL 포트는 기본적으로 `127.0.0.1`에만 바인딩하며, 공개 네트워크에 노출하거나 운영 서비스로 사용하면 안 됩니다.

## LLM 설정

`LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`를 설정합니다. URL의 스킴이 `https`이고 호스트가 정확히 `api.openai.com`일 때만, 비어 있는 `LLM_API_KEY`를 `OPENAI_API_KEY`로 대체하고 `max_completion_tokens`를 사용합니다. 그 밖의 OpenAI 호환 서버는 자체 `LLM_API_KEY` 또는 초기화용 기본값 `vllm`을 사용하며 `max_tokens`를 사용합니다.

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

PostgreSQL을 실제로 사용하는 통합 테스트는 기본 단위 테스트와 분리되어 있다. 먼저 `docker compose up -d rag-postgres`로 DB를 실행한 뒤, `RAG_RUN_INTEGRATION=1` 상태에서 다음 명령을 실행한다.

```powershell
$env:RAG_RUN_INTEGRATION = "1"
python -m unittest tests.test_rag_integration -v
Remove-Item Env:RAG_RUN_INTEGRATION
```

통합 테스트는 OpenAI에 요청하지 않는다. 임베딩과 채팅 함수는 테스트 안에서 결정적인 가짜 함수로 대체하고, 테스트가 만든 DB 행과 이미지 자산은 종료 전에 삭제한다.

## 종료

```powershell
docker compose down
```

DB 데이터까지 제거하려는 경우에만 `docker compose down -v`를 사용합니다.

## 현재 제한

- OCR과 Vision 이미지 설명은 아직 구현하지 않았습니다.
- 사용자 인증과 권한 검증은 데모 범위에 포함하지 않습니다.
- 원본 PDF 바이너리는 DB에 저장하지 않습니다.
