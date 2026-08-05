# PDF 이미지·표 CAPTION 우선 처리 설계

## 1. 목표

PDF에서 이미지와 표에 연결된 CAPTION을 가능한 범위에서 추출해 해당 객체의 구조화 청크에 함께 저장한다. 검색 및 답변 생성에서는 문서 작성자가 제공한 CAPTION을 AI Vision 분석보다 우선한다. CAPTION을 신뢰성 있게 찾지 못한 경우에는 현재의 페이지·이미지/표 순번 기반 설명을 유지한다.

## 2. 범위

이번 변경은 다음 항목만 포함한다.

- Tagged PDF의 `Figure` 또는 `Table`에 직접 연결된 `Caption` 구조 요소 추출
- 구조 연결이 없을 때 객체 주변 텍스트의 보수적인 좌표 기반 CAPTION 매칭
- 이미지 및 표 청크의 `content`와 `embedding_text`에 CAPTION 우선 배치
- CAPTION과 AI 분석이 충돌할 때 CAPTION을 우선하도록 기본 RAG 프롬프트 보강
- 이번 변경에 직접 관련된 단위 테스트 실행

다음 항목은 포함하지 않는다.

- 벡터 그래픽을 새로운 이미지 자산으로 렌더링하거나 추출하는 기능
- 모든 문서 형식에 대한 범용 레이아웃 분석
- 기존에 저장된 문서의 자동 재처리 또는 DB migration
- CAPTION을 원래 페이지 본문 청크에서 제거하는 중복 제거
- 별도 머신러닝 모델을 이용한 CAPTION 분류

## 3. 기존 구조와 변경 지점

`PdfElement`에는 이미 nullable `caption` 필드가 있다. 따라서 DB 스키마와 저장 계약은 변경하지 않는다. 현재 이미지와 표 추출 시 넣는 `Figure N on page P`, `Table N on page P`는 실제 CAPTION이 아니라 fallback이다.

변경은 두 경계에서 이뤄진다.

1. `util/rag_pdf.py`는 실제 CAPTION을 찾아 `PdfElement.caption`에 넣는다.
2. `util/rag_chunks.py`는 실제 CAPTION을 객체 청크의 가장 앞에 배치한다.

`util/rag_prompt.py`의 기본 시스템 프롬프트에는 문서 CAPTION과 AI Vision 분석이 충돌할 때 CAPTION을 우선하라는 규칙을 추가한다.

## 4. CAPTION 추출 전략

### 4.1 Tagged PDF 우선

pdfplumber의 구조 트리를 best-effort로 읽는다. `Figure` 또는 `Table` 구조 요소의 직접 자식 중 `Caption` 요소가 있으면 해당 텍스트를 CAPTION으로 취급한다.

CAPTION 텍스트는 다음 순서로 얻는다.

1. 구조 요소의 `actual_text`
2. CAPTION 요소에 속한 MCID 문자 객체의 텍스트
3. CAPTION 구조 요소의 bounding box 안에서 추출한 텍스트

구조 요소와 현재 파이프라인이 추출한 이미지 또는 표는 같은 페이지의 bounding box 겹침으로 연결한다. 구조 요소에 usable bounding box가 없거나 하나의 구조 요소가 여러 객체와 모호하게 겹치면 구조 기반 연결을 사용하지 않고 좌표 fallback으로 넘긴다.

태그 파싱 오류, 누락된 MCID, 잘못된 페이지 번호, 손상된 bounding box는 문서 업로드 실패 사유가 아니다.

### 4.2 좌표 기반 fallback

이미지는 PyMuPDF에서 이미지 rect와 텍스트 block을 함께 얻는다. 표는 pdfplumber의 `find_tables()`에서 표 bbox와 추출 결과를 얻고, 같은 페이지의 단어를 줄·블록 단위로 묶어 후보를 만든다. 각 라이브러리 안에서 얻은 좌표끼리 비교해 좌표계 변환 오차를 피한다.

후보는 다음 조건을 모두 만족해야 한다.

- 객체와 같은 페이지에 있다.
- 객체 위 또는 아래에 있고 객체 내부와 겹치지 않는다.
- 객체와 후보 사이의 세로 간격이 제한 범위 안이다.
- 후보와 객체의 가로 영역이 충분히 겹친다.
- 공백을 제거한 텍스트가 비어 있지 않고 지나치게 긴 본문 블록이 아니다.

위와 아래는 동등하게 허용한다. 이미지 아래, 표 위와 같은 관례를 판정 조건이나 방향 가산점으로 사용하지 않는다.

적격 후보는 다음 신호로 점수화한다.

- 세로 거리가 가까울수록 높은 점수
- 가로 겹침 비율이 클수록 높은 점수
- 짧고 독립된 텍스트 블록일수록 높은 점수
- `Figure`, `Fig.`, `그림`, `도`, `Table`, `표` 및 번호 표현이 있으면 추가 점수

CAPTION 단어와 번호는 필수 조건이 아니다. 최고 후보가 최소 신뢰 기준에 미달하거나 차순위 후보와 점수 차이가 충분하지 않으면 CAPTION을 연결하지 않는다. 한 텍스트 후보는 한 객체에만 연결한다. 여러 객체가 같은 후보를 요구하면 더 높은 점수의 객체에만 할당하고 동점이면 어느 쪽에도 할당하지 않는다.

같은 페이지에 번호가 명시된 Figure 또는 Table CAPTION이 연속으로 있고 해당 유형의 객체 수와 CAPTION 수가 같으면, 각 순서쌍이 최소 신뢰 기준을 통과하는 경우 객체와 CAPTION을 페이지의 위에서 아래 순서로 일대일 연결한다. PDF 내부 이미지 순번은 문서의 Figure 번호와 다를 수 있으므로 내부 순번 숫자를 CAPTION 번호와 직접 비교하지 않는다. `Figure/Table 번호`가 명시된 후보에는 짧은 블록 가산점을 적용하지 않아 앞선 Figure의 짧은 CAPTION이 다음 Figure보다 유리해지지 않게 한다.

### 4.3 fallback

실제 CAPTION을 찾지 못하면 기존 표현을 유지한다.

- 이미지: `Figure N on page P`
- 표: `Table N on page P`

이 fallback은 실제 CAPTION으로 오인하지 않도록 내부 판정에서 구분한다.

## 5. 청크 조립과 우선순위

### 5.1 이미지 청크

실제 CAPTION이 있으면 `content`와 `embedding_text`를 다음 순서로 조립한다.

```text
Caption: <문서 CAPTION>
<이미지 대체 텍스트>
<AI Vision 분석>
<같은 페이지 주변 본문>
```

CAPTION을 맨 앞에 두므로 길이 제한으로 뒤쪽이 잘려도 CAPTION이 먼저 보존된다. 이미지 대체 텍스트, Vision 분석, 주변 본문은 기존처럼 보조 검색 증거로 유지한다.

실제 CAPTION이 없으면 페이지와 이미지 순번 fallback을 맨 앞의 식별 정보로 사용한다.

### 5.2 표 청크

표의 Markdown 표시 형식과 행 중심 embedding 형식은 유지한다. 실제 CAPTION이 있으면 `content`와 `embedding_text`의 맨 앞에 `Caption: <문서 CAPTION>`을 추가한다. 표가 여러 청크로 분할되면 모든 조각에 CAPTION을 반복해 어느 행 조각이 검색되어도 표의 의미를 알 수 있게 한다.

CAPTION까지 포함한 각 `content`와 `embedding_text`는 기존 `chunk_size` 제한을 지켜야 한다. CAPTION이 공간을 사용하므로 행 분할 예산은 CAPTION 길이를 제외한 나머지로 계산한다. CAPTION 자체가 제한보다 길면 안전한 공백 경계에서 앞부분을 보존한다.

실제 CAPTION이 없으면 표 순번과 페이지 fallback을 맨 앞의 식별 정보로 사용한다.

### 5.3 답변 프롬프트

기본 RAG 시스템 프롬프트에 다음 의미의 규칙을 추가한다.

> 문서 작성자가 제공한 CAPTION과 AI 이미지 분석이 충돌하면 CAPTION을 우선한다.

사용자가 별도 시스템 프롬프트를 전달하는 기존 동작은 변경하지 않는다.

## 6. 실패 처리와 데이터 보존

- Tagged PDF 구조 해석 실패는 좌표 매칭으로 복구한다.
- 좌표 매칭이 불확실하면 잘못된 본문을 붙이지 않고 fallback을 사용한다.
- CAPTION 추출 실패는 OCR 또는 Vision 호출 여부에 영향을 주지 않는다.
- CAPTION은 원래 페이지 본문에서도 유지한다. 이번 변경에서는 중복보다 원문 손실 방지를 우선한다.
- 새 CAPTION 동작은 새로 업로드하는 문서부터 적용된다. 기존 문서는 다시 업로드해야 한다.

## 7. 테스트 범위

외부 AI 호출 없이 이번 변경에 직접 관련된 테스트만 실행한다.

- 구조 태그 CAPTION이 좌표 후보보다 우선하는지 확인
- 이미지와 표 모두 위·아래의 번호 없는 CAPTION을 매칭할 수 있는지 확인
- 먼 본문, 긴 본문 블록, 점수가 비슷한 복수 후보를 거부하는지 확인
- 하나의 후보가 여러 객체에 중복 연결되지 않는지 확인
- 실제 CAPTION이 이미지 `content`와 `embedding_text` 맨 앞에 오는지 확인
- 분할된 모든 표 청크가 CAPTION을 맨 앞에 유지하고 길이 제한을 지키는지 확인
- CAPTION이 없을 때 이미지 및 표 fallback이 유지되는지 확인
- 기본 RAG 프롬프트에 CAPTION 우선 규칙이 포함되는지 확인

검증 명령은 관련 테스트 모듈로 한정한다.

```powershell
python -m unittest tests.test_rag_pdf tests.test_rag_chunks tests.test_rag_prompt -v
```

## 8. 완료 기준

- 실제 CAPTION이 발견되면 이미지와 표 청크에 함께 저장된다.
- 검색용 텍스트와 LLM 문맥에서 CAPTION이 AI Vision 설명보다 앞에 위치한다.
- CAPTION과 AI 분석이 충돌하면 기본 프롬프트가 CAPTION 우선을 지시한다.
- 불확실한 후보는 연결하지 않으며 CAPTION이 없을 때 기존 페이지·순번 fallback을 사용한다.
- 관련 단위 테스트가 통과한다.
