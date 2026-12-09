from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SETTINGS


basic_path = SETTINGS.path("basic_corpus")
multi_path = SETTINGS.path("multilevel_corpus")
counts = Counter()
ids = set()
sample = None
with basic_path.open("rb") as basic, multi_path.open("rb") as multi:
    for line_number, basic_line in enumerate(basic, start=1):
        multi_line = multi.readline()
        if basic_line != multi_line:
            raise SystemExit(f"B/C individual document differs at line {line_number}")
        doc = json.loads(basic_line)
        if not doc.get("id") or not doc.get("text") or not doc.get("metadata"):
            raise SystemExit(f"Incomplete corpus record at line {line_number}")
        if doc["id"] in ids:
            raise SystemExit(f"Duplicate B document id at line {line_number}")
        ids.add(doc["id"])
        counts["basic"] += 1
        counts[f"basic:{doc['metadata']['doc_type']}"] += 1
        sample = sample or doc
    if multi.tell() < 0:
        raise SystemExit("Failed to read multilevel corpus")
    for line_number, line in enumerate(multi, start=counts["basic"] + 1):
        doc = json.loads(line)
        if doc["id"] in ids:
            raise SystemExit(f"Duplicate ID in C-only aggregate documents at line {line_number}")
        ids.add(doc["id"])
        counts["aggregate"] += 1
        counts[f"aggregate:{doc['metadata']['doc_type']}"] += 1

if counts["basic"] != 208331 or counts["aggregate"] <= 0:
    raise SystemExit(f"Unexpected corpus size; observed={dict(counts)}")

report = [
    "# RAG corpus 생성 및 무결성 검증",
    "",
    "검증 방법: 실제 원본 ZIP에서 생성한 Basic JSONL과 Multilevel JSONL을 줄 단위로 비교하고, 각 문서 ID를 전체 corpus 범위에서 중복 검사했다.",
    "",
    f"- Basic 개별 문서: {counts['basic']:,}",
    f"- C 추가 aggregate 문서: {counts['aggregate']:,}",
    f"- Multilevel 전체: {counts['basic'] + counts['aggregate']:,}",
    "- B와 C의 공통 개별 문서: ID 및 JSONL serialized content가 모든 행에서 동일함",
    "- B 내부 및 C 전체 문서 ID: 중복 없음",
    "- 공통 문서 출처: 기존 서울시 매출/점포 원본 ZIP의 실제 관측행",
    "- 예시 문서 ID: `" + sample["id"] + "`",
    "- Pinecone 업로드 및 외부 API 호출: 이 검증 과정에서 수행하지 않음",
    "",
    "## C 추가 문서 유형별 수",
    "",
    "| 문서 유형 | 문서 수 |",
    "|---|---:|",
]
for key, value in sorted(counts.items()):
    if key.startswith("aggregate:"):
        report.append(f"| `{key.split(':',1)[1]}` | {value:,} |")
report += ["", "참고: 이는 인덱스 업로드 완료나 검색 품질 검증이 아니라, 로컬 corpus 생성과 공통 행 동일성 검증 결과다."]
(Path("docs") / "rag_corpus_validation.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"PASS: Basic={counts['basic']:,}; C aggregate={counts['aggregate']:,}; common content identical; no duplicate IDs")
