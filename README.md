# RAG_Final_Project

서울시 소상공인 상권 통계로 일반 LLM(A), 개별 행 기본 RAG(B), 집계문서 추가 RAG(C)를 비교하는 연구용 앱입니다.

## 무료 서비스 제한

- Pinecone Starter 무료 플랜과 Google AI Studio Gemini API 무료 등급만 사용하도록 제한합니다.
- 허용 모델은 `gemini-embedding-001`(임베딩)과 `gemini-3.5-flash-lite`(생성)입니다. 코드의 allowlist에 없는 모델은 거부합니다.
- Batch API, Pinecone Inference, 유료 모델, OpenAI 등 다른 LLM/임베딩 제공자, 자동 대체 모델은 사용하지 않습니다.
- 429/쿼터 오류가 발생하면 사용량 로그를 남기고 중단합니다. 유료 플랜 전환, 결제수단 설정, 자동 유료 전환을 하지 않습니다.
- Google 무료 요청은 제품 개선에 이용될 수 있으며 한도는 계정·모델별로 다릅니다. 실행 전에 AI Studio에서 프로젝트가 무료 등급이며 결제가 연결되지 않았는지 확인하세요.
- Pinecone Starter는 현재 공개 가격표 기준 최대 5개 인덱스, AWS `us-east-1`, 저장 2GB, 월 2M write units 및 1M read units입니다. 계정 콘솔에서 Starter 상태를 확인하세요.

## 설정

1. Python 3.11/3.12 환경을 활성화합니다.
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. `python -m pip install -r requirements.txt`
3. `.env.example`을 `.env`로 복사합니다.
4. `.env`에 Pinecone API 키와 Google AI Studio API 키를 직접 입력합니다. 키를 채팅, 로그, 보고서에 붙여넣지 마세요.
5. 두 계정의 무료 등급을 직접 확인한 뒤 `.env`의 `PINECONE_FREE_STARTER_ACK`, `GEMINI_FREE_TIER_ACK` 확인값을 유지합니다. 확인하지 못한 경우 API 명령을 실행하지 마세요.

## 실행 순서

```powershell
python scripts/build_documents.py
python scripts/preflight_capacity.py
python scripts/create_indexes.py
python scripts/upload_vectors.py
python scripts/run_query.py --mode basic --question "2025년 4분기 공덕동 한식음식점 추정매출은?"
python scripts/run_query.py --mode multilevel --question "2025년 4분기 공덕동 한식음식점 추정매출은?"
python scripts/run_query.py --mode vanilla --question "공덕동 한식음식점 창업을 판단할 때 어떤 통계가 필요합니까?"
python scripts/run_experiments.py
python scripts/evaluate_results.py data/results/answers/<run-id>/answers.jsonl
```

인덱스 생성 스크립트는 없으면 생성하고, 기존 인덱스의 차원/metric이 다르면 중단합니다. 인덱스 삭제나 재생성은 하지 않습니다. 문서 생성 파일이 이미 있으면 기본적으로 보존하며, 생성물 교체가 필요할 때만 `python scripts/build_documents.py --force`를 사용하세요.

## 데이터와 결과

- 입력: 변경하지 않는 `data/raw/seoul_sales_admin_2025.zip`, `data/raw/seoul_stores_admin_latest.zip`
- 검색문서: `data/processed/rag_corpus_basic.jsonl`, `data/processed/rag_corpus_multilevel.jsonl`
- 로컬 임베딩 재개 캐시: `data/cache/embedding_shards/`
- API 호출/토큰 로그 및 실험: `data/results/` (비밀정보는 기록하지 않음)
- Pinecone에는 필터 메타데이터와 벡터만 저장합니다. 원문/수치는 프로젝트 로컬 corpus에서 조회합니다.

모든 수치는 서울시 행정동·업종 집계 기준입니다. 점포별 매출/순이익이나 창업 성공률이 아닙니다. 원본에 없는 조합은 0으로 보정하지 않습니다. A 기준선은 검색 없이 답하므로 데이터 기반 수치 정확도를 보장하지 않습니다.
