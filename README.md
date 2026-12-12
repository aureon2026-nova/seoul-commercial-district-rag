# Seoul Commercial District RAG

서울시 소상공인 상권 통계를 활용해 지역별·업종별 매출과 점포 수를 분석하고, RAG(Retrieval-Augmented Generation) 기반 AI 질의응답을 제공하는 서비스입니다.

Streamlit 대시보드를 통해 상권 통계를 시각적으로 확인하고, AI 채팅을 통해 자연어로 통계 정보를 질문할 수 있습니다.

## 주요 기능

### 1. 상권 통계 대시보드
- 공덕동과 대흥동의 상권 통계 조회
- 2025년 1분기부터 4분기까지 분기별 데이터 확인
- 지역 및 분기별 추정 매출과 점포 수 확인
- 업종별 매출 추이 및 점포 수 비교
- 동일 업종·동일 분기 기준 지역 간 비교

### 2. RAG 기반 AI 질의응답
- 자연어 질문을 통한 상권 통계 검색
- 검색된 통계 문서를 근거로 답변 생성
- 답변에 활용된 근거 정보 확인
- 데이터에 근거가 없는 질문은 임의로 수치를 생성하지 않고 답변을 유보

### 3. RAG 검색 방식 비교 실험
- Basic RAG: 개별 행 중심 검색
- Multilevel RAG: 개별 행과 집계 문서를 활용한 검색
- 동일 질문을 대상으로 검색 성능과 답변 결과 비교
- 검색 정확도, 수치 답변 결과, 답변 유보 성능 평가

## 기술 스택

- Python
- Streamlit
- Pinecone
- Google Gemini API
- Gemini Embedding
- Retrieval-Augmented Generation (RAG)

## 분석 범위 및 데이터 해석

- 분석 지역: 서울특별시 공덕동, 대흥동
- 분석 기간: 2025년 1분기~4분기
- 주요 지표: 추정 매출, 점포 수
- 분석 단위: 행정동 및 업종별 집계

**데이터 해석 시 유의사항**
- 추정 매출은 행정동·업종 단위의 집계 추정치이며, 개별 점포의 실제 매출이나 순이익을 의미하지 않습니다.
- 점포 수는 분기별 집계 스냅샷입니다.
- 통계 원본에 존재하지 않는 지역·업종 조합은 0으로 간주하지 않습니다.
- 데이터 근거가 부족한 질문에는 답변을 유보할 수 있습니다.
- 통계 분석 결과는 창업 성공률이나 개별 점포의 사업 성과를 보장하지 않습니다.

## 실행 환경

- Python 3.11 또는 3.12
- Pinecone API 계정
- Google AI Studio API 키

## 설치 및 실행

### 1. 프로젝트 내려받기

```bash
git clone https://github.com/aureon2026-nova/seoul-commercial-district-rag.git
cd seoul-commercial-district-rag
```

### 2. 가상환경 생성 및 활성화

Windows PowerShell 기준:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. 패키지 설치

```bash
python -m pip install -r requirements.txt
```

### 4. 환경변수 설정

`.env.example` 파일을 복사해 `.env` 파일을 생성합니다.

`.env`에 필요한 Pinecone 및 Google AI Studio API 키를 설정합니다.

API 키와 같은 비밀정보는 GitHub에 업로드하지 마세요.

### 5. 애플리케이션 실행

```bash
streamlit run app.py
```

브라우저에서 Streamlit이 안내하는 로컬 주소로 접속합니다.

## 프로젝트 구조

```text
seoul-commercial-district-rag/
├── app.py
├── config/
├── scripts/
├── src/
├── data/
│   └── reduction_v2/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 보안 및 운영 유의사항

- API 키는 `.env` 또는 배포 환경의 Secrets에 보관합니다.
- `.env`, 가상환경, 캐시 및 비밀정보가 포함된 파일은 저장소에 업로드하지 않습니다.
- API 사용량 및 무료 등급 한도는 각 제공자의 정책과 계정 상태에 따라 달라질 수 있습니다.

## 프로젝트 목적

본 프로젝트는 서울시 소상공인 상권 통계를 활용해 RAG 기반 통계 분석 및 질의응답 서비스를 구현하고, 검색 문서 구성 방식에 따른 검색 성능과 답변 신뢰성을 비교하는 것을 목적으로 합니다.

## 웹사이트 주소(error 수정중)
https://seoul-commercial-district-rag-1209.streamlit.app/
