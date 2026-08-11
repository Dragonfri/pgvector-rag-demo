# HOW TO START 실행 가이드 설계

## 목적

처음 프로젝트를 실행하는 사용자가 PowerShell에서 명령을 순서대로 실행해 로컬 RAG 데모를 열 수 있도록 루트 경로에 `HOW TO START.md`를 제공한다.

## 독자와 범위

- Windows PowerShell과 Docker Desktop을 사용하는 로컬 개발자
- Python 가상환경 생성부터 PostgreSQL과 FastAPI 실행까지 포함
- 테스트, 통합 테스트, DB 마이그레이션, 배포 절차는 제외

## 문서 구성

1. 프로젝트 폴더 이동
2. 최초 1회 설정
   - Python 3.12 확인
   - `.venv` 생성 및 활성화
   - 의존성 설치
   - `.env.example`을 `.env`로 복사
   - DB 비밀번호와 OpenAI 키 입력
3. 평소 실행
   - Docker Desktop 확인
   - `rag-postgres`를 health 상태까지 시작
   - `.venv` 활성화
   - FastAPI를 `127.0.0.1:8000`에서 실행
4. 브라우저 접속 주소
5. 종료 방법
6. 포트 충돌, PowerShell 실행 정책, DB 비밀번호 오류의 짧은 해결 방법

## 명령 기준

- 프로젝트 경로는 `C:\Users\kimyo\pgvector-rag-demo`를 사용한다.
- DB 실행은 `docker compose up -d --wait rag-postgres`를 사용한다.
- 서버 실행은 활성화된 `.venv`에서 `python -m uvicorn server:app --reload --host 127.0.0.1 --port 8000`을 사용한다.
- UI 주소는 `http://127.0.0.1:8000/demo/rag`이다.
- DB 데이터 보존을 위해 일반 종료는 `docker compose down`만 안내하고 `-v`는 경고와 함께 별도로 설명한다.

## 검증

- 문서의 명령이 README, `.env.example`, `docker-compose.yml`, `server.py`와 일치하는지 확인한다.
- 실제 비밀값을 문서에 넣지 않는다.
- Markdown 코드 블록과 단계 번호가 깨지지 않는지 확인한다.
