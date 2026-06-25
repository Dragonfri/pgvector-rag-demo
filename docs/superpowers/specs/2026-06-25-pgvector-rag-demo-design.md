# pgvector RAG 데모 설계

## 목표

기존 FastAPI 서버 위에 작은 RAG 데모를 만든다. 사용자는 문서를 업로드하거나 등록하고, 서버는 문서를 검색 가능한 청크로 나누어 로컬 PostgreSQL + pgvector DB에 저장한다. 이후 사용자가 간단한 UI에서 질문을 보내면, 서버는 관련 문서 청크를 검색해 기존 LLM 서버 프롬프트에 참고 문맥으로 넣고 답변을 생성한다.

기존 원격 DB는 건드리지 않는다. RAG 실험 데이터는 새로 띄우는 로컬 Docker PostgreSQL DB에만 저장한다.

## 주요 결정

- Docker Compose로 pgvector가 포함된 로컬 PostgreSQL DB를 실행한다.
- 임베딩은 OpenAI `text-embedding-3-small` 모델을 사용한다.
- `text-embedding-3-small`의 기본 차원에 맞춰 임베딩 컬럼은 `vector(1536)`으로 저장한다.
- 임베딩 호출은 기존 채팅 LLM 서버와 분리한다.
- 답변 생성은 현재 코드의 OpenAI 호환 채팅 호출 방식과 `CHAT_BASE_URL`을 계속 사용한다.
- 첫 데모 범위는 문서 등록, 청크 검색, RAG 채팅, 단순 브라우저 UI로 제한한다.

## 환경변수

기존 원격 DB 설정을 유지하기 위해 RAG 전용 DB 환경변수를 따로 추가한다.

```env
RAG_DB_HOST=rag-postgres
RAG_DB_PORT=5432
RAG_DB_NAME=rag_demo
RAG_DB_USER=rag_demo
RAG_DB_PASSWORD=rag_demo_password

OPENAI_API_KEY=
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_DIMENSIONS=1536

RAG_TOP_K=5
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
```

FastAPI를 Docker 밖에서 직접 실행할 때는 `RAG_DB_HOST=127.0.0.1`로 바꿔서 접속한다.

## Docker와 데이터베이스

`docker-compose.yml`에 `rag-postgres` 서비스를 추가한다. 이미 pgvector가 포함된 PostgreSQL 이미지를 사용하고, 로컬에서 확인할 수 있도록 포트를 열며, 데이터 유지를 위해 named volume을 사용한다.

초기화 SQL은 다음 요소를 만든다.

- `vector` extension
- `rag_documents` 테이블
- `rag_chunks` 테이블
- cosine similarity 검색용 벡터 인덱스

초안 스키마는 다음과 같다.

```sql
CREATE TABLE rag_documents (
    id uuid PRIMARY KEY,
    user_uuid text NOT NULL,
    title text NOT NULL,
    filename text,
    content_type text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE rag_chunks (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    content text NOT NULL,
    embedding vector(1536) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
```

## 백엔드 구성

### RAG DB 모듈

RAG 전용 DB 모듈을 추가한다. 이 모듈은 다음 역할만 맡는다.

- `RAG_DB_*` 환경변수로 DB 연결
- 문서와 청크 저장
- 벡터 거리 기반 청크 검색
- 등록된 문서 목록 조회

기존 chatbot DB 코드는 변경하지 않는다.

### 임베딩 유틸리티

OpenAI API로 임베딩을 생성하는 유틸리티를 추가한다.

- `OPENAI_API_KEY`를 사용한다.
- 기본 모델은 `text-embedding-3-small`이다.
- 응답 벡터 길이가 `OPENAI_EMBEDDING_DIMENSIONS`와 일치하는지 검증한다.

### 텍스트 추출과 청킹

첫 데모에서는 다음 범위만 지원한다.

- `.txt`, `.md` 파일은 직접 읽는다.
- PDF 처리는 기본 RAG 흐름이 동작한 뒤 추가한다.
- 텍스트는 단순 문자 수 기준으로 overlap이 있는 청크로 나눈다.

이렇게 하면 RAG의 핵심 흐름을 빠르고 명확하게 검증할 수 있다.

### RAG 라우트

`/rags` 아래 라우트를 추가하거나 기존 골격을 완성한다.

- `GET /rags/documents`: 등록된 문서 목록
- `POST /rags/documents`: 문서 업로드 및 청크 저장
- `POST /rags/search`: 질문과 가까운 상위 청크 조회
- `POST /rags/chat`: 청크 검색 후 기존 LLM 서버를 호출해 RAG 답변 반환

기존 `/chat` 엔드포인트는 일반 채팅용으로 유지한다.

## RAG 채팅 흐름

1. 사용자가 질문을 보낸다.
2. 서버가 질문 임베딩을 생성한다.
3. 서버가 `rag_chunks`에서 가까운 청크를 검색한다.
4. 서버가 다음 내용을 포함한 프롬프트를 만든다.
   - chatbot system prompt가 있으면 포함
   - 검색된 참고 문맥
   - 사용자 질문
5. 서버가 기존 LLM 서버에 채팅 요청을 보낸다.
6. 응답에는 다음 값을 포함한다.
   - 생성된 답변
   - 검색에 사용된 source chunk
   - 문서 제목과 유사도 점수

프롬프트에는 검색된 문맥에 근거해 답하되, 문맥에 없는 내용은 없다고 말하라는 지시를 넣는다.

## 최소 UI

FastAPI에서 정적 페이지를 하나 제공한다. 예시는 `/demo/rag`이다.

페이지에는 다음 요소를 둔다.

- 문서 업로드 폼
- 등록된 문서 목록
- 채팅 입력창
- 답변 표시 영역
- 검색된 참고 문맥/source 표시 영역

첫 구현에서는 프론트엔드 프레임워크를 쓰지 않는다.

## 오류 처리

다음 상황은 명확한 JSON 오류로 반환하고, UI에도 그대로 표시한다.

- `OPENAI_API_KEY`가 없는 경우
- 로컬 RAG DB에 접속할 수 없는 경우
- pgvector extension이 없는 경우
- 지원하지 않는 파일 형식이거나 문서 내용이 비어 있는 경우
- OpenAI 임베딩 API 호출 실패
- 질문에 대해 검색된 청크가 없는 경우
- 기존 LLM 서버 호출 실패

## 검증

수동 검증 흐름은 다음과 같다.

1. Docker Compose를 실행한다.
2. FastAPI 서버가 정상 기동하는지 확인한다.
3. 고유한 사실이 들어 있는 작은 텍스트 문서를 업로드한다.
4. 그 사실을 알아야 답할 수 있는 질문을 한다.
5. `/rags/chat`이 답변과 source chunk를 반환하는지 확인한다.
6. 문서와 무관한 질문을 했을 때, 문맥에 없는 내용을 아는 척하지 않는지 확인한다.

자동화 검증은 다음 항목을 우선한다.

- 청크 분할
- mock 응답 기반 임베딩 차원 검증
- RAG 프롬프트 조립
- 가능한 범위의 벡터 검색 SQL 형태

## 제외 범위

- 인증
- 운영용 접근 제어
- 원격 DB 마이그레이션
- 고급 PDF 파싱
- reranking
- streaming chat
- multi-tenant cleanup 정책
- 관리자 대시보드
