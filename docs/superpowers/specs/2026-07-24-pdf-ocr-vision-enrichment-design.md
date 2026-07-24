# PDF OCR 및 Vision 보강 설계

## 1. 목적

현재 PDF 업로드는 PyMuPDF로 텍스트와 내장 이미지를 추출하고, pdfplumber로 표를 Markdown으로 변환한다. 이 방식은 텍스트 레이어가 있는 일반 PDF에는 적합하지만 다음 정보는 충분히 복원하지 못한다.

- 스캔 이미지로만 구성된 페이지의 본문
- 그래프, 다이어그램, 실험 결과 이미지의 의미
- 이미지 안에 포함된 표와 문자
- 이미지로 표현된 수식

이번 기능은 기존 로컬 추출을 우선 사용하면서 필요한 페이지만 OCR하고, 의미 있는 이미지만 Vision으로 분석하는 자동 선별 파이프라인을 추가한다. OCR 및 Vision 모델은 `gpt-5.4-mini`를 사용한다. 해당 모델은 이미지 입력, Chat Completions, Structured Outputs를 지원한다.

## 2. 범위

### 포함

- 텍스트가 거의 없는 PDF 페이지 자동 판별
- OCR 대상 페이지를 이미지로 렌더링
- 작은 이미지와 중복 이미지 제외
- 이미지에서 설명, 문자, 표, 수식 추출
- 기존 PDF Markdown에 분석 결과 삽입
- 개별 OCR 및 Vision 실패 시 부분 성공
- 업로드 UI에 처리 요약 표시
- 환경 변수로 처리 기준과 호출 제한 조정
- 단위 테스트와 opt-in 실제 OpenAI 테스트

### 제외

- 모든 PDF 페이지에 대한 무조건적인 Vision 처리
- Tesseract, PaddleOCR 등 로컬 OCR 엔진 설치
- 비동기 작업 큐 및 백그라운드 작업
- OCR 및 Vision 결과의 별도 DB 테이블 저장
- 운영 환경용 사용자 인증, 사용량 과금, 작업 취소
- 기존 문서의 일괄 재처리

## 3. 설계 원칙

1. 정상적으로 추출되는 PDF 텍스트는 모델을 거치지 않는다.
2. OCR과 Vision은 기존 추출 결과를 보강하며 원문을 임의로 대체하지 않는다.
3. 모델은 이미지에서 직접 확인할 수 있는 정보만 반환한다.
4. 개별 분석 실패가 전체 문서 업로드를 중단시키지 않는다.
5. OpenAI 연동은 별도 모듈에 격리해 추후 로컬 모델로 교체할 수 있게 한다.
6. 성공한 보강 내용은 기존 Markdown, 청크화, 임베딩 흐름을 그대로 이용한다.
7. 이미지 원본, API 키, 전체 Base64 데이터는 로그에 기록하지 않는다.

## 4. 전체 흐름

```text
PDF 업로드
  -> PyMuPDF 텍스트 및 내장 이미지 추출
  -> pdfplumber 표 추출
  -> 페이지별 텍스트 길이 측정
  -> OCR 후보 페이지 렌더링
  -> 이미지 크기 및 중복 필터
  -> gpt-5.4-mini OCR/Vision 요청
  -> 구조화 결과 검증
  -> 기존 PDF 요소와 분석 결과 병합
  -> Markdown 렌더링
  -> 청크화
  -> OpenAI Embedding
  -> PostgreSQL + pgvector 저장
  -> 처리 요약 응답
```

## 5. 모듈 구조

### `util/rag_vision.py`

OpenAI 이미지 요청만 담당한다.

- OpenAI 클라이언트 생성
- 이미지 Base64 데이터 URL 생성
- OCR 페이지 분석
- 일반 이미지 분석
- Structured Output 스키마 적용
- 응답 JSON 검증 및 내부 결과 객체 변환
- 인증, 요청 형식, 응답 형식 오류를 명확한 예외로 변환

답변 생성용 `util/rag_llm.py`와 분리한다. 두 기능이 같은 모델과 API 키를 사용하더라도 프롬프트, 입출력 형식, 실패 정책이 다르기 때문이다.

### `util/rag_pdf.py`

PDF의 로컬 구조 분석을 담당한다.

- 기존 텍스트, 표, 이미지 추출 유지
- 페이지별 정규화된 텍스트 길이 계산
- OCR 후보 페이지 선택
- OCR용 페이지 이미지 렌더링
- 이미지 크기 메타데이터 제공

OpenAI 클라이언트를 직접 호출하지 않는다.

### `util/rag_ingestion.py`

로컬 추출과 원격 분석을 조합한다.

- OCR 및 Vision 사용 여부 결정
- 문서당 최대 처리 개수 적용
- 이미지 SHA-256 중복 제거
- 개별 분석 예외를 경고로 수집
- 성공한 결과를 PDF 요소에 병합
- UI용 처리 요약 생성

### `routers/rags.py`

업로드 요청과 응답만 조정한다.

- 기존 threadpool 내부에서 전체 동기 수집 파이프라인 실행
- 문서 저장 응답에 `processing` 필드 추가
- API 전체 실패와 부분 성공을 구분

### `static/rag-demo.html`

업로드 성공 후 처리 요약을 한 줄로 표시한다.

```text
OCR 3/4페이지 · 이미지 분석 8/10개 · 작은 이미지 제외 5개 · 경고 2개
```

세부 페이지별 로그나 프롬프트 내용은 UI에 표시하지 않는다.

## 6. 자동 선별 규칙

### OCR 페이지

- 정규화된 페이지 텍스트가 `RAG_OCR_MIN_TEXT_CHARS`보다 적으면 OCR 후보로 선택한다.
- 기본값은 `80`자다.
- PDF 파싱 오류로 페이지를 읽을 수 없는 경우는 OCR 후보가 아니라 문서 추출 실패로 처리한다.
- 후보 페이지는 기본 `150 DPI`로 PNG 렌더링한다.
- 문서당 최대 `RAG_OCR_MAX_PAGES`까지만 요청한다. 기본값은 `30`이다.
- 한도를 초과한 후보는 처리 요약의 경고 및 제외 개수에 반영한다.

### Vision 이미지

- 이미지의 짧은 변이 `RAG_VISION_MIN_IMAGE_SIDE`보다 작으면 제외한다. 기본값은 `100`px이다.
- 이미지 면적이 `RAG_VISION_MIN_IMAGE_AREA`보다 작으면 제외한다. 기본값은 `40000`px²이다.
- 이미지 바이트의 SHA-256이 같으면 최초 이미지 한 개만 처리한다.
- Vision 전송 전 긴 변을 최대 `RAG_VISION_MAX_IMAGE_SIDE`로 축소한다. 기본값은 `2048`px이다.
- 문서당 최대 `RAG_VISION_MAX_IMAGES`까지만 요청한다. 기본값은 `40`이다.
- 작은 이미지, 중복 이미지, 한도 초과 이미지는 각각 처리 요약에 집계한다.

### 활성화

- `RAG_OCR_ENABLED=true`일 때 OCR을 실행한다.
- `RAG_VISION_ENABLED=true`일 때 이미지 분석을 실행한다.
- 두 기능은 독립적으로 끌 수 있다.

## 7. Vision 결과 계약

내부 결과 객체는 다음 필드를 가진다.

```json
{
  "kind": "scanned_page | figure | chart | diagram | table | formula | photo | other",
  "ocr_text": "이미지에서 확인한 문자",
  "description": "검색에 필요한 객관적인 설명",
  "table_markdown": "| 열 | 열 |",
  "formulas_latex": ["E = mc^2"],
  "warnings": ["일부 축 레이블을 읽을 수 없음"]
}
```

모든 필드는 빈 값을 허용하지만 임의의 추가 필드는 허용하지 않는다. 모델 출력은 저장 전에 애플리케이션에서 다시 검증한다.

프롬프트에는 다음 조건을 포함한다.

- 이미지에서 직접 확인되는 사실만 작성
- 읽을 수 없는 문자를 추측하지 않음
- OCR 본문의 읽기 순서를 최대한 유지
- 표의 행과 열 관계를 유지
- 수식은 가능한 경우 LaTeX로 기록
- 일반 사진은 검색에 필요한 객관적인 내용만 설명
- 동일 내용을 여러 필드에 불필요하게 반복하지 않음
- 한국어 설명을 사용하되 원문의 전문 용어와 기호는 보존

## 8. Markdown 병합 규칙

### OCR 페이지

기존 페이지 텍스트가 기준보다 짧고 OCR이 성공한 경우 해당 페이지 섹션에 OCR 결과를 추가한다.

```markdown
## Page 3

<!-- source_type=ocr; page=3 -->
OCR로 복원한 본문...
```

기존에 추출된 짧은 텍스트가 있으면 삭제하지 않고 OCR 본문 앞에 유지한다.

### 이미지

기존 이미지 링크 바로 뒤에 Vision 분석 내용을 추가한다.

```markdown
### Figure 2 분석

<!-- source_type=vision; page=3; image_index=2; kind=chart -->
- 설명: 두 모델의 정확도와 추론 시간을 비교한 그래프다.
- 이미지 내 텍스트: Accuracy, Latency, Model A, Model B

| Model | Accuracy |
|---|---|
| Model A | 91.2% |

- 수식: $E = mc^2$
```

빈 항목은 Markdown에 출력하지 않는다. 분석 실패 메시지와 API 예외 내용은 Markdown 본문에 삽입하지 않는다.

## 9. 처리 요약 계약

업로드 응답의 `processing` 필드는 다음 형태를 사용한다.

```json
{
  "ocr_candidates": 4,
  "ocr_succeeded": 3,
  "vision_candidates": 10,
  "vision_succeeded": 8,
  "skipped_small_images": 5,
  "skipped_duplicate_images": 2,
  "skipped_by_limit": 1,
  "warning_count": 2,
  "warnings": [
    "4페이지 OCR 분석에 실패했습니다.",
    "3페이지 이미지 2 분석에 실패했습니다."
  ]
}
```

`warnings`는 UI 상세 로그로 펼치지 않고 서버 응답과 테스트 검증에 사용한다. UI는 집계 숫자만 한 줄로 보여준다. 처리 요약은 DB 스키마를 변경하지 않고 업로드 응답에서만 제공한다.

## 10. 실패 처리

### 전체 업로드 실패

- PDF 바이트가 손상돼 열 수 없음
- 기본 텍스트 및 이미지 추출 파이프라인 자체가 실패
- 청크가 한 개도 생성되지 않음
- 임베딩 또는 DB 저장 실패

### 부분 성공

- 개별 OCR 요청 실패
- 개별 이미지 Vision 요청 실패
- 모델 JSON 응답 검증 실패
- 문서당 처리 한도 초과

부분 성공 오류는 처리 요약의 경고로 변환하고 다음 대상 처리를 계속한다. 인증 실패처럼 이후 모든 호출도 실패할 가능성이 높은 오류는 첫 실패 후 해당 문서의 남은 OCR 또는 Vision 호출을 중단하고, 남은 대상을 경고와 제외 개수로 집계한다.

OpenAI SDK의 기본 재시도 정책을 사용한다. 애플리케이션에서 별도의 무제한 재시도나 중첩 재시도를 추가하지 않는다.

## 11. 환경 변수

| 이름 | 기본값 | 설명 |
|---|---:|---|
| `RAG_OCR_ENABLED` | `true` | 스캔 페이지 OCR 활성화 |
| `RAG_VISION_ENABLED` | `true` | 이미지 Vision 분석 활성화 |
| `RAG_VISION_MODEL` | `gpt-5.4-mini` | OCR 및 Vision 모델 |
| `RAG_OCR_MIN_TEXT_CHARS` | `80` | OCR 후보 판별 문자 수 |
| `RAG_OCR_RENDER_DPI` | `150` | OCR 페이지 렌더링 DPI |
| `RAG_OCR_MAX_PAGES` | `30` | 문서당 OCR 최대 페이지 |
| `RAG_VISION_MIN_IMAGE_SIDE` | `100` | 처리할 이미지의 최소 짧은 변 |
| `RAG_VISION_MIN_IMAGE_AREA` | `40000` | 처리할 이미지의 최소 면적 |
| `RAG_VISION_MAX_IMAGE_SIDE` | `2048` | 전송 이미지의 최대 긴 변 |
| `RAG_VISION_MAX_IMAGES` | `40` | 문서당 Vision 최대 이미지 |
| `RAG_VISION_MAX_TOKENS` | `1200` | 요청당 최대 출력 토큰 |

OpenAI Vision 인증은 `LLM_API_KEY`를 우선 사용하고, 정확한 `https://api.openai.com` 엔드포인트일 때만 `OPENAI_API_KEY`를 대체 키로 사용한다. 기존 URL 검증 규칙을 재사용해 API 키가 유사 도메인으로 전송되지 않게 한다.

## 12. 성능과 비용

- OCR 및 Vision 호출은 문서 업로드 threadpool 안에서 순차 실행한다.
- 첫 구현에서는 병렬 호출을 도입하지 않는다. 호출량, rate limit, 오류 처리 순서를 예측하기 쉽게 유지하기 위해서다.
- 로컬 텍스트 추출만 필요한 PDF에는 추가 API 비용이 발생하지 않는다.
- OCR 페이지와 Vision 이미지 수를 각각 제한해 비정상적으로 큰 문서의 비용을 제한한다.
- 이미지 축소는 작은 글자를 훼손하지 않는 범위에서 입력 토큰과 전송량을 줄이기 위한 것이다.
- 처리 요약을 통해 실제 호출량을 확인할 수 있게 한다.

## 13. 테스트

### 단위 테스트

- 페이지 텍스트 길이에 따른 OCR 후보 판별
- OCR 최대 페이지 제한
- 이미지 최소 크기와 면적 필터
- SHA-256 중복 제거
- 이미지 최대 크기 축소
- Structured Output 정상 및 비정상 응답 검증
- OCR, 표, 수식 Markdown 조립
- 개별 호출 실패 후 다음 대상 처리
- 인증 실패 후 남은 호출 중단
- 처리 요약 집계
- 기존 PDF 이미지 저장과 Markdown 링크 회귀
- 업로드 응답 및 UI 처리 요약 표시

단위 테스트는 OpenAI 클라이언트를 가짜 객체로 교체하며 외부 API를 호출하지 않는다.

### 통합 테스트

- 실제 PostgreSQL을 사용하는 기존 opt-in 통합 테스트 유지
- OCR 후보 페이지와 의미 있는 이미지가 포함된 합성 PDF 사용
- OpenAI 호출은 결정적인 가짜 Vision 결과로 교체
- 업로드, Markdown 미리보기, 검색, 채팅 흐름 확인

### 실제 OpenAI 테스트

- `RAG_RUN_VISION_INTEGRATION=1`일 때만 실행
- 한 페이지와 한 이미지로 호출량 제한
- 결과의 특정 자연어 문장을 고정 비교하지 않고 필수 필드와 비어 있지 않은 내용만 검증
- 실행 전 사용자의 명시적 동의를 받음

## 14. 문서와 운영

- `.env.example`에 새 환경 변수와 기본값 추가
- `README.md`에 자동 선별 방식, 예상 비용 증가, 비활성화 방법 추가
- `docs/rag-demo-spec.md`에 OCR/Vision 처리 규칙과 부분 실패 정책 추가
- 현재 프로젝트는 로컬 전용 데모이며 OCR/Vision 추가 후에도 공개 네트워크에 노출하지 않는다.
- 추후 로컬 OCR 또는 Vision 모델을 도입할 때 `util/rag_vision.py`의 구현체를 교체하고 수집 파이프라인의 결과 계약은 유지한다.

## 15. 완료 조건

1. 텍스트 레이어가 충분한 페이지는 OpenAI Vision을 호출하지 않는다.
2. 텍스트가 거의 없는 페이지는 OCR 결과가 Markdown에 추가된다.
3. 작은 이미지와 중복 이미지는 Vision 호출에서 제외된다.
4. 의미 있는 이미지의 설명, 문자, 표, 수식이 Markdown에 추가된다.
5. 개별 OCR 또는 Vision 실패에도 문서가 저장된다.
6. UI에 OCR, Vision, 제외, 경고 집계가 표시된다.
7. 기존 TXT, Markdown, 일반 PDF 업로드와 RAG 검색·채팅이 회귀하지 않는다.
8. 전체 단위 테스트와 가짜 Vision 기반 PostgreSQL 통합 테스트가 통과한다.
