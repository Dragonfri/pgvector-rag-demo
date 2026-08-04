# 구조 인식 청킹과 멀티모달 검색 설계

## 1. 목표

현재의 고정 글자 수 청킹은 PDF 본문, 표, 이미지 링크, 메타데이터, Vision 설명을 하나의 문자열로 합친 뒤 1000자 단위로 자른다. 이 때문에 문장과 이미지 URL이 중간에서 끊기고, 하나의 청크에 서로 다른 그림이 섞이며, Markdown 문법과 내부 메타데이터가 임베딩 노이즈로 들어간다.

이번 변경의 목표는 다음과 같다.

- 본문, 표, OCR, 그림을 구조 단위로 분리한다.
- 임베딩에는 검색에 필요한 정제 텍스트만 사용한다.
- LLM에는 사람이 읽을 수 있는 정리된 문맥을 전달한다.
- 검색된 그림의 원본 이미지만 답변 생성 LLM에 다시 첨부한다.
- 기존 DB와 기존 문서는 계속 조회할 수 있게 한다.

## 2. 선택한 접근법

구조 인식 청킹과 선택적 이미지 재첨부를 함께 적용한다.

이미지 자체를 별도 멀티모달 임베딩 모델로 벡터화하지는 않는다. 현재 규모에서는 캡션, 주변 본문, OCR, Vision 설명을 합친 텍스트 표현으로 먼저 검색하고, 검색 결과가 그림 청크인 경우에만 실제 이미지를 답변 LLM에 전달하는 방식이 비용과 복잡도 면에서 적절하다.

## 3. 청크 데이터 계약

문서 수집 단계에서 다음 구조의 청크 초안을 만든다.

```python
@dataclass(frozen=True)
class RagChunkDraft:
    content: str
    embedding_text: str
    chunk_type: str
    page: int | None = None
    image_index: int | None = None
    asset_filename: str | None = None
```

필드의 역할은 다음과 같다.

- `content`: 검색 후 LLM 문맥과 출처 화면에 사용할 정리된 텍스트
- `embedding_text`: OpenAI 임베딩에 전달할 검색용 텍스트
- `chunk_type`: `text`, `table`, `ocr`, `figure` 중 하나
- `page`: PDF 페이지 번호
- `image_index`: 페이지 안의 이미지 순번
- `asset_filename`: 실제 이미지 재첨부에 사용할 저장 파일명

`embedding_text`에는 HTML 주석, Markdown 이미지 URL, 내부 API 경로, 반복되는 Page/Figure 제목을 넣지 않는다. `content`에도 원본 Markdown 전체를 복사하지 않고 출처를 이해하는 데 필요한 최소 라벨만 넣는다.

## 4. 유형별 청킹 규칙

### 4.1 일반 본문

- PDF 페이지 텍스트 또는 TXT/Markdown 본문을 문단과 문장 경계로 분리한다.
- 기본 목표 길이는 기존 `RAG_CHUNK_SIZE=1000`자를 유지한다.
- 목표 길이를 넘기기 전까지 완전한 문장을 묶는다.
- 문장 하나가 목표 길이보다 긴 경우에만 안전한 공백 경계에서 분할한다.
- overlap은 글자 수가 아니라 직전 청크의 마지막 완전한 문장 1개를 다음 청크에 포함하는 방식으로 바꾼다.
- Markdown 제목은 다음 본문 청크의 검색 텍스트에 섹션 문맥으로 포함하되 독립 노이즈 청크로 만들지 않는다.

### 4.2 표

- 표 하나를 기본적으로 하나의 청크로 유지한다.
- 목표 길이를 초과하면 행 단위로 나누고 각 청크에 헤더 행을 반복한다.
- `content`는 Markdown 표를 유지할 수 있다.
- `embedding_text`는 셀 값을 행 단위 일반 텍스트로 변환해 `|`, `---` 같은 문법 노이즈를 줄인다.

### 4.3 OCR

- OCR 페이지 하나를 독립 청크로 만든다.
- 같은 페이지의 정상 텍스트를 OCR 청크에 중복 복사하지 않는다.
- OCR 결과가 빈 문자열이면 청크를 만들지 않는다.

### 4.4 그림

- 실제 이미지 하나당 정확히 하나의 그림 청크를 만든다.
- 같은 `page + image_index`의 원본 figure 요소와 Vision 요소를 결합한다.
- `embedding_text`에는 다음 정보를 순서대로 넣는다.
  1. PDF에서 추출된 실제 캡션 또는 주변 본문에 포함된 Figure 문장
  2. Vision 설명
  3. 이미지 내부 OCR 텍스트
  4. 표와 수식 정보
  5. 같은 페이지의 인접 본문 일부
- generic `Figure 1 on page 6` 문구만 있는 경우 검색 핵심 문장으로 사용하지 않는다.
- `content`에는 `[그림, 6페이지, 이미지 2]` 같은 짧은 출처 라벨과 위 정보를 사람이 읽기 좋은 형태로 넣는다.
- 이미지 URL과 `<!-- source_type=... -->` 주석은 청크에 넣지 않는다.

## 5. DB 변경

기존 `rag_chunks` 테이블에 다음 nullable/default 컬럼을 추가한다.

```sql
ALTER TABLE rag_chunks
    ADD COLUMN IF NOT EXISTS embedding_text text,
    ADD COLUMN IF NOT EXISTS chunk_type text NOT NULL DEFAULT 'text',
    ADD COLUMN IF NOT EXISTS page integer,
    ADD COLUMN IF NOT EXISTS image_index integer,
    ADD COLUMN IF NOT EXISTS asset_filename text;
```

새 문서는 `embedding_text`로 임베딩을 생성하고 해당 값을 함께 저장한다. 기존 행은 `embedding_text IS NULL`, `chunk_type='text'` 상태로 유지하며 기존 `content`와 embedding으로 계속 검색된다.

초기 DB 생성 SQL과 기존 볼륨용 additive migration SQL을 모두 제공한다. 애플리케이션이 시작할 때 임의로 DDL을 실행하지 않는다. 기존 로컬 볼륨에는 명시적인 migration 명령을 한 번 실행한다.

## 6. 검색과 중복 제어

pgvector 유사도 검색 방식은 유지한다. 검색 결과에는 새 메타데이터 컬럼을 포함한다.

- 그림 청크는 `document_id + page + image_index`를 고유 이미지 키로 사용한다.
- 같은 이미지의 중복 검색 결과는 하나만 유지한다.
- 텍스트 청크의 문장 overlap으로 사실상 같은 내용이 반복되면 높은 순위 결과를 남긴다.
- 최종 LLM 문맥은 정제된 `content`만 사용한다.
- 내부 이미지 URL, HTML 주석, Base64 데이터는 텍스트 문맥에 넣지 않는다.

별도 reranker나 하이브리드 BM25 검색은 이번 범위에 포함하지 않는다. 구조 청킹 적용 후 검색 품질을 측정한 다음 필요할 때 추가한다.

## 7. 관련 이미지 재첨부

채팅 검색 결과 중 `chunk_type='figure'`이고 유효한 `asset_filename`이 있는 결과만 이미지 후보가 된다.

1. 유사도 순서대로 고유 이미지를 선택한다.
2. 기본 최대 3개까지만 선택한다.
3. 자산 경로 검증을 통과한 파일만 읽는다.
4. 긴 변이 기본 2048px를 넘으면 비율을 유지해 축소한다.
5. 투명 이미지는 PNG, 불투명 이미지는 JPEG로 변환한다.
6. 텍스트 문맥 뒤에 `detail=high` 이미지 입력으로 LLM에 전달한다.

환경 변수는 다음을 추가한다.

```dotenv
RAG_CHAT_ATTACH_IMAGES=true
RAG_CHAT_MAX_IMAGES=3
RAG_CHAT_MAX_IMAGE_SIDE=2048
```

이미지 첨부 기능이 꺼져 있거나, 파일이 없거나, 이미지 변환에 실패하면 해당 이미지만 건너뛰고 텍스트 문맥으로 답변을 계속 생성한다. 인증·권한 오류는 기존 LLM 오류 정책을 따른다.

## 8. 프롬프트와 출처

텍스트 문맥은 다음처럼 출처 ID를 붙인다.

```text
[S1] 문서=..., 유형=figure, 페이지=6, 이미지=2, 유사도=0.591
[그림, 6페이지, 이미지 2]
캡션: ...
설명: ...
주변 본문: ...
```

첨부 이미지에는 `[IMG1]`부터 번호를 부여하고, 텍스트 문맥에 `[IMG1]은 S1의 원본 이미지`라는 대응 관계를 넣는다. 시스템 프롬프트에는 첨부 이미지와 검색 문맥에서 직접 확인되는 정보만 사용하고, 불명확한 축·수치·라벨은 추측하지 말라는 규칙을 추가한다.

API의 `sources` 응답에는 `chunk_type`, `page`, `image_index`, `asset_filename`을 포함한다. 이번 범위에서는 UI에 원본 이미지를 새로 렌더링하지 않고, 기존 출처 텍스트 표시를 유지한다.

## 9. 데이터 흐름

```text
PDF 업로드
-> 로컬 텍스트/표/이미지 추출
-> OCR/Vision 보강
-> 구조형 청크 초안 생성
-> 정제 embedding_text 임베딩
-> content + metadata + vector 저장

사용자 질문
-> 질문 임베딩
-> pgvector 청크 검색
-> 중복 이미지 제거
-> 정제 content로 RAG 문맥 구성
-> 검색된 그림 자산 최대 3개 로드/축소
-> 텍스트 문맥 + 이미지 입력으로 LLM 답변 생성
```

## 10. 실패 처리와 보안

- 이미지 파일 하나를 읽지 못해도 전체 채팅을 실패시키지 않는다.
- 이미지 바이트와 Base64 데이터는 로그, DB, API `sources` 응답에 넣지 않는다.
- DB의 `document_id`, `asset_filename`은 기존 경로 검증 함수를 거쳐야 한다.
- 사용자 검색은 기존처럼 `user_uuid`로 제한하고, 검색 결과에 포함되지 않은 문서 이미지는 첨부하지 않는다.
- OpenAI 또는 외부 호환 서버를 사용하면 검색된 원문과 관련 이미지가 외부로 전송될 수 있음을 문서화한다.

## 11. 기존 문서 호환성과 재처리

기존 문서와 청크는 스키마 migration 후에도 검색 가능하다. 다만 기존 청크는 이미 고정 글자 수로 생성되었으므로 구조형 청킹 품질 개선과 이미지 재첨부를 완전히 적용하려면 문서를 다시 업로드해야 한다.

기존 문서 자동 재처리와 중복 문서 교체 기능은 이번 범위에 포함하지 않는다.

## 12. 검증 기준

- 청크가 이미지 URL, HTML 메타데이터, Vision 설명 중간에서 시작하거나 끝나지 않는다.
- 그림 하나가 두 개 이상의 청크로 분리되지 않는다.
- 그림 청크의 임베딩 입력에 URL과 HTML 주석이 없다.
- 표 분할 시 모든 조각에 헤더가 존재한다.
- 일반 본문은 가능한 한 완전한 문장 경계에서 분리된다.
- 이미지 관련 질문에서 검색된 그림만 최대 설정 개수까지 LLM에 첨부된다.
- 동일 이미지가 중복 첨부되지 않는다.
- 이미지 파일 누락 시 텍스트 기반 답변은 계속 생성된다.
- 기존 텍스트 문서와 기존 DB 행 검색이 회귀하지 않는다.
- 단위 테스트는 실제 OpenAI 호출 없이 fake LLM과 임베딩으로 실행한다.
- 실제 PostgreSQL 통합 테스트는 opt-in으로 migration, 업로드, 검색, 이미지 선택까지 확인한다.
