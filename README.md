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

## LLM 설정

`LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`를 설정합니다. `LLM_BASE_URL`이 OpenAI 주소이면 비어 있는 `LLM_API_KEY`는 `OPENAI_API_KEY`로 대체합니다. 사용자 지정 OpenAI 호환 서버는 자체 `LLM_API_KEY`를 사용할 수 있습니다.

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

DB 데이터까지 제거하려는 경우에만 `docker compose down -v`를 사용합니다.

## 현재 제한

- OCR과 Vision 이미지 설명은 아직 구현하지 않았습니다.
- 사용자 인증과 권한 검증은 데모 범위에 포함하지 않습니다.
- 원본 PDF 바이너리는 DB에 저장하지 않습니다.
