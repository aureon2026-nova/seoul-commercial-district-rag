from __future__ import annotations

import sys
import re
import json
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.query_multilevel_v2 import _evaluate, _generation_evidence
from src.answer_generator import GeminiAnswerer
from src.config import SETTINGS
from src.retriever import Retriever, classify_query_intent
from src.usage import FreeTierQuotaExceeded, usage_context

logger = logging.getLogger(__name__)


st.set_page_config(page_title="서울시 상권 통계 AI 분석 서비스", page_icon="📊", layout="wide")

st.title("서울시 상권 통계 AI 분석 서비스")
st.subheader("데이터 기반 상권 현황 및 AI 분석")
st.markdown(
    "분석 범위: **공덕동 · 대흥동**　|　**2025년 1분기~4분기**　|　**분기 추정매출 · 점포 통계**"
)
st.info(
    "**이용 전 알아두세요**\n\n"
    "- 매출 금액은 동네와 업종별 통계를 바탕으로 추정한 값입니다. 개별 가게의 실제 매출이나 순이익과는 다를 수 있습니다.\n"
    "- 가게 수는 해당 분기를 기준으로 집계한 수치입니다.\n"
    "- 자료에 없는 항목이 반드시 매출이나 가게 수가 0이라는 뜻은 아닙니다.\n"
    "- 확인할 수 있는 자료가 부족한 경우에는 정확하지 않은 답변을 피하기 위해 답변을 제공하지 않을 수 있습니다."
)


def _display_answer(answer: str) -> str:
    """Hide inline raw source IDs in the chat while retaining stored evidence."""
    answer = re.sub(r"\s*\[출처:\s*[^\]]+\]", "", answer)
    return answer.replace("당월 매출 금액", "분기 추정매출").replace("당월_매출_금액", "분기 추정매출")


def _missing_file_path(exc: FileNotFoundError) -> str | None:
    """Return an absolute missing path when the exception exposes one."""
    candidate = getattr(exc, "filename", None) or getattr(exc, "filename2", None)
    if not isinstance(candidate, (str, bytes, Path)):
        return None
    try:
        return str(Path(candidate).expanduser().resolve(strict=False))
    except (OSError, RuntimeError, TypeError, ValueError):
        try:
            return str(candidate)
        except Exception:
            return None


def _log_request_exception(exc: Exception) -> None:
    """Log traceback frames without exception text that could contain credentials."""
    try:
        if isinstance(exc, FileNotFoundError):
            # FileNotFoundError contains only the missing filesystem path here.
            logger.exception("RAG request failed; missing_file=%s", _missing_file_path(exc) or "unknown")
            return
        frames = "".join(traceback.format_tb(exc.__traceback__))
        logger.error(
            "RAG request failed (%s). Traceback frames follow:\n%s",
            type(exc).__name__, frames or "<no traceback frames>",
        )
    except Exception:
        # Diagnostics must never replace the original request error.
        try:
            logger.error("RAG request failed (%s); safe traceback logging failed.", type(exc).__name__)
        except Exception:
            pass


def _safe_ack_status(name: str, expected: str) -> str:
    """Describe ACK configuration without returning or logging its value."""
    try:
        status = SETTINGS.env_status(name, expected)
        if status.get("matches_expected"):
            return f"확인 문자열 일치 ({status.get('source', 'unknown')})"
        if status.get("present"):
            return f"값은 있으나 확인 문자열 불일치 ({status.get('source', 'unknown')})"
        return f"값을 읽지 못함 ({status.get('source', 'unknown')})"
    except Exception:
        return "진단할 수 없음"


def _request_error_message(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        path = _missing_file_path(exc)
        if path:
            return f"필요한 파일을 찾지 못했습니다.\n확인할 경로: `{path}`"
        try:
            diagnostic = str(exc)
            if diagnostic:
                return f"필요한 파일을 찾지 못했습니다.\n{diagnostic}"
        except Exception:
            pass
        return "필요한 파일을 찾지 못했습니다. Streamlit Cloud 로그에서 traceback을 확인해 주세요."
    return f"요청 처리 중 오류가 발생했습니다 ({type(exc).__name__}). 설정과 연결 상태를 확인해 주세요."


REGIONS = {"공덕동": "11440565", "대흥동": "11440600"}
REGION_LABELS = {code: name for name, code in REGIONS.items()}
QUARTERS = {f"2025년 {quarter}분기": f"2025{quarter}" for quarter in range(1, 5)}
CORPUS_PATH = ROOT / "data/reduction_v2/rag_corpus_multilevel_v2.jsonl"


@st.cache_data(show_spinner=False)
def _load_dashboard_rows() -> list[dict]:
    rows = []
    metric_fields = {"sales_row": "당월_매출_금액", "stores_row": "점포_수"}
    with CORPUS_PATH.open(encoding="utf-8") as corpus:
        for line in corpus:
            doc = json.loads(line)
            metadata = doc.get("metadata", {})
            doc_type = metadata.get("doc_type")
            field = metric_fields.get(doc_type)
            if not field:
                continue
            match = re.search(rf"{re.escape(field)}=(-?\d+)", doc.get("text", ""))
            if not match:
                continue
            rows.append({
                "doc_type": doc_type,
                "region_code": metadata.get("region_code"),
                "region_name": metadata.get("region_name"),
                "industry_code": metadata.get("industry_code"),
                "industry_name": metadata.get("industry_name"),
                "quarter_code": metadata.get("quarter_code"),
                "value": int(match.group(1)),
                "document_id": doc["id"],
                "source_file": metadata.get("source_file"),
                "source_key": metadata.get("source_key"),
            })
    return rows


def _one_observation(rows: list[dict], doc_type: str, region_code: str,
                     industry_code: str, quarter_code: str) -> dict | None:
    found = [row for row in rows if row["doc_type"] == doc_type
             and row["region_code"] == region_code
             and row["industry_code"] == industry_code
             and row["quarter_code"] == quarter_code]
    return found[0] if len(found) == 1 else None


def _format_won(value: int) -> str:
    return f"{value:,}원"


def _sales_trend(rows: list[dict], region_codes: list[str], industry_code: str) -> pd.DataFrame:
    observations = []
    quarter_order = {code: index for index, code in enumerate(QUARTERS.values())}
    for region_code in region_codes:
        for quarter_code in QUARTERS.values():
            row = _one_observation(rows, "sales_row", region_code, industry_code, quarter_code)
            if row:
                observations.append({"분기": f"{int(quarter_code[-1])}분기", REGION_LABELS[region_code]: row["value"] / 100_000_000,
                                     "_order": quarter_order[quarter_code]})
    if not observations:
        return pd.DataFrame()
    frame = pd.DataFrame(observations).sort_values("_order")
    values = [column for column in frame.columns if column not in {"분기", "_order"}]
    return frame.groupby("분기", sort=False)[values].first().reset_index()


def _stores_trend(rows: list[dict], region_codes: list[str], industry_code: str) -> pd.DataFrame:
    observations = []
    quarter_order = {code: index for index, code in enumerate(QUARTERS.values())}
    for region_code in region_codes:
        for quarter_code in QUARTERS.values():
            row = _one_observation(rows, "stores_row", region_code, industry_code, quarter_code)
            if row:
                observations.append({"분기": f"{int(quarter_code[-1])}분기", REGION_LABELS[region_code]: row["value"],
                                     "_order": quarter_order[quarter_code]})
    if not observations:
        return pd.DataFrame()
    frame = pd.DataFrame(observations).sort_values("_order")
    values = [column for column in frame.columns if column not in {"분기", "_order"}]
    return frame.groupby("분기", sort=False)[values].first().reset_index()


st.markdown("### 주요 통계")
corpus_rows = _load_dashboard_rows()
with st.sidebar:
    st.markdown("### 통계 조건")
    region_choice = st.selectbox("지역", ["공덕동", "대흥동", "두 지역 비교"])
    quarter_label = st.selectbox("기준 분기", list(QUARTERS))

quarter_code = QUARTERS[quarter_label]
selected_regions = list(REGIONS.values()) if region_choice == "두 지역 비교" else [REGIONS[region_choice]]
if region_choice == "두 지역 비교":
    sales_codes_by_region = [
        {row["industry_code"] for row in corpus_rows if row["doc_type"] == "sales_row"
         and row["region_code"] == code and row["quarter_code"] == quarter_code}
        for code in selected_regions
    ]
    industry_codes = set.intersection(*sales_codes_by_region) if sales_codes_by_region else set()
else:
    industry_codes = {row["industry_code"] for row in corpus_rows
                      if row["region_code"] == selected_regions[0] and row["quarter_code"] == quarter_code
                      and row["doc_type"] in {"sales_row", "stores_row"}}
industry_names = {}
for row in corpus_rows:
    if row["industry_code"] in industry_codes and row["industry_name"]:
        industry_names.setdefault(row["industry_code"], row["industry_name"])
industry_options = sorted(industry_names, key=lambda code: (industry_names[code], code))
with st.sidebar:
    if industry_options:
        default_industry = "CS100001" if "CS100001" in industry_options else industry_options[0]
        industry_code = st.selectbox("업종", industry_options, index=industry_options.index(default_industry),
                                     format_func=lambda code: f"{industry_names[code]} ({code})")
    else:
        industry_code = None
        st.warning("이 지역·분기에는 선택할 수 있는 업종 자료가 없습니다.")

if industry_code:
    single_region = selected_regions[0] if len(selected_regions) == 1 else None
    if single_region:
        other_region = next(code for code in REGIONS.values() if code != single_region)
        sales = _one_observation(corpus_rows, "sales_row", single_region, industry_code, quarter_code)
        stores = _one_observation(corpus_rows, "stores_row", single_region, industry_code, quarter_code)
        other_sales = _one_observation(corpus_rows, "sales_row", other_region, industry_code, quarter_code)
        gap = sales["value"] - other_sales["value"] if sales and other_sales else None
        kpi_cols = st.columns(3)
        with kpi_cols[0]:
            st.metric("분기 추정매출", _format_won(sales["value"]) if sales else "자료 없음")
            st.caption(f"출처: {sales['source_file']}" if sales else "선택한 조건의 고유 매출 행이 없습니다.")
        with kpi_cols[1]:
            st.metric("분기 점포 수 스냅샷", f"{stores['value']:,}개" if stores else "자료 없음")
            st.caption(f"출처: {stores['source_file']}" if stores else "선택한 조건의 고유 점포 행이 없습니다.")
        with kpi_cols[2]:
            st.metric(f"{REGION_LABELS[single_region]} - {REGION_LABELS[other_region]} 추정매출 차이",
                      _format_won(gap) if gap is not None else "비교 불가")
            st.caption("동일 업종·분기 원본 행의 차이" if gap is not None else "두 지역 모두에 같은 조건의 매출 행이 필요합니다.")
    else:
        gongdeok = _one_observation(corpus_rows, "sales_row", REGIONS["공덕동"], industry_code, quarter_code)
        daeheung = _one_observation(corpus_rows, "sales_row", REGIONS["대흥동"], industry_code, quarter_code)
        gap = daeheung["value"] - gongdeok["value"] if gongdeok and daeheung else None
        gongdeok_stores = _one_observation(corpus_rows, "stores_row", REGIONS["공덕동"], industry_code, quarter_code)
        daeheung_stores = _one_observation(corpus_rows, "stores_row", REGIONS["대흥동"], industry_code, quarter_code)
        kpi_cols = st.columns(5)
        for col, title, row in [
            (kpi_cols[0], "공덕동 분기 추정매출", gongdeok),
            (kpi_cols[1], "대흥동 분기 추정매출", daeheung),
        ]:
            with col:
                st.metric(title, _format_won(row["value"]) if row else "자료 없음")
                st.caption(f"출처: {row['source_file']}" if row else "동일 조건의 원본 행이 없습니다.")
        with kpi_cols[2]:
            st.metric("대흥동 - 공덕동 차이", _format_won(gap) if gap is not None else "비교 불가")
            st.caption("두 지역의 동일 업종·분기 매출 차이" if gap is not None else "같은 조건의 두 매출 행이 필요합니다.")
        for col, title, row in [
            (kpi_cols[3], "공덕동 분기 점포 수", gongdeok_stores),
            (kpi_cols[4], "대흥동 분기 점포 수", daeheung_stores),
        ]:
            with col:
                st.metric(title, f"{row['value']:,}개" if row else "자료 없음")
                st.caption(f"분기 스냅샷 · {row['source_file']}" if row else "동일 조건의 원본 행이 없습니다.")
    st.caption("매출 원본: 서울시 추정매출 행정동 자료 · 점포 원본: 서울시 점포 행정동 자료. 매출 차이는 각 원본 행의 단순 차이입니다.")

    st.markdown("### 분기별 통계 추이")
    chart_cols = st.columns(2)
    sales_chart = _sales_trend(corpus_rows, selected_regions, industry_code)
    with chart_cols[0]:
        st.markdown("#### 분기 추정매출 추이")
        if sales_chart.empty:
            st.info("선택한 업종에서 확인 가능한 분기 추정매출 자료가 없습니다.")
        else:
            sales_series = [column for column in sales_chart.columns if column != "분기"]
            st.line_chart(sales_chart, x="분기", y=sales_series, x_label="기준 분기", y_label="추정매출 (억원)")
            st.caption("실제 관측 행만 표시합니다. 빠진 분기는 0으로 채우지 않습니다.")
    stores_chart = _stores_trend(corpus_rows, selected_regions, industry_code)
    with chart_cols[1]:
        st.markdown("#### 분기별 점포 수 스냅샷")
        if stores_chart.empty:
            st.info("선택한 업종에서 확인 가능한 분기 점포 수 자료가 없습니다.")
        else:
            store_series = [column for column in stores_chart.columns if column != "분기"]
            st.line_chart(stores_chart, x="분기", y=store_series, x_label="기준 분기", y_label="점포 수 (개)")
            st.caption("점포 수는 각 분기의 스냅샷입니다. 빠진 분기는 0으로 채우지 않습니다.")

    st.markdown("### 지역별 추정매출 비교")
    compare_rows = [
        _one_observation(corpus_rows, "sales_row", code, industry_code, quarter_code)
        for code in REGIONS.values()
    ]
    if all(compare_rows):
        compare_chart = pd.DataFrame([
            {"행정동": REGION_LABELS[row["region_code"]], "분기 추정매출 (억원)": row["value"] / 100_000_000}
            for row in compare_rows
        ])
        st.bar_chart(compare_chart, x="행정동", y="분기 추정매출 (억원)", x_label="행정동", y_label="추정매출 (억원)")
        st.caption(f"{quarter_label}의 같은 업종 매출 행만 비교합니다: {industry_names[industry_code]}.")
    else:
        st.info("같은 업종·분기에 두 지역의 매출 원본 행이 모두 있어야 비교 차트를 표시할 수 있습니다.")
else:
    st.info("유효한 업종 자료가 없어 통계와 차트를 표시할 수 없습니다.")

st.markdown("### AI 상권 분석")
st.caption("자연어로 질문하면 Multilevel RAG가 근거를 찾습니다. 확인된 근거 문서와 메타데이터는 답변 아래에서 펼쳐볼 수 있습니다.")

EXAMPLES = [
    "공덕동 2025년 4분기 한식 매출은 얼마야?",
    "대흥동 2025년 4분기 점포 수는 얼마야?",
    "공덕동과 대흥동의 2025년 4분기 매출을 비교해줘.",
]

if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "answerer" not in st.session_state:
    st.session_state.answerer = None


def _run_question(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        if st.session_state.retriever is None:
            st.session_state.retriever = Retriever("multilevel_v2")
        intent = classify_query_intent(question)
        top_k = 5 if intent["intent"] == "single_statistic" else 1000
        matches = st.session_state.retriever.retrieve(question, top_k=top_k)
        assessment = _evaluate(question, intent, matches)
        evidence = _generation_evidence(assessment) if assessment["status"] == "answered" else []

        if assessment["status"] == "answered" and evidence:
            if st.session_state.answerer is None:
                st.session_state.answerer = GeminiAnswerer()
            with usage_context(f"streamlit:{datetime.now(timezone.utc).isoformat()}"):
                answer = st.session_state.answerer.answer(question, evidence)
            status = "answered"
        else:
            answer = "근거가 충분하지 않아 답변을 유보합니다. " + (assessment.get("reason") or "검증된 근거 문서가 없습니다.")
            status = "insufficient_evidence"

        supporting = assessment.get("supporting_documents", [])
        # For abstentions, retrieved candidates are shown as candidates only, never as answer support.
        visible_docs = supporting if supporting else matches[:10]
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "status": status,
            "intent": intent["intent"],
            "assessment": assessment,
            "documents": visible_docs,
            "candidate_only": not bool(supporting),
            "index": st.session_state.retriever.index_name,
        })
    except FreeTierQuotaExceeded:
        st.session_state.messages.append({
            "role": "assistant", "content": "Gemini 무료 사용 한도에 도달해 답변 생성을 중단했습니다. 유료 모델로 전환하지 않았습니다.",
            "status": "quota_stopped", "documents": [], "candidate_only": False,
        })
    except Exception as exc:
        _log_request_exception(exc)
        error_message = _request_error_message(exc)
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                f"{error_message}\n\n"
                "설정 진단 (비밀값은 표시하지 않음): "
                f"Pinecone 무료 확인값 — {_safe_ack_status('PINECONE_FREE_STARTER_ACK', 'I_CONFIRM_STARTER_FREE')}; "
                f"Gemini 무료 확인값 — {_safe_ack_status('GEMINI_FREE_TIER_ACK', 'I_CONFIRM_AI_STUDIO_FREE')}."
            ),
            "status": "error", "documents": [], "candidate_only": False,
        })


question = st.chat_input("상권 통계에 대해 질문해 주세요")
if question and question.strip():
    _run_question(question.strip())

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("status") == "insufficient_evidence":
            st.warning(_display_answer(message["content"]))
        elif message["role"] == "assistant" and message.get("status") in {"error", "quota_stopped"}:
            st.error(message["content"])
        else:
            displayed_content = _display_answer(message["content"]) if message["role"] == "assistant" else message["content"]
            st.markdown(displayed_content)

        if message["role"] == "assistant" and message.get("documents"):
            label = "검색 후보 문서 (답변 근거로 사용하지 않음)" if message.get("candidate_only") else "근거 문서 및 메타데이터"
            with st.expander(label):
                assessment = message.get("assessment", {})
                if assessment.get("calculation"):
                    st.markdown("**결과 유형:** 검증된 계산 결과" if assessment["calculation"].get("formula") else "**결과 유형:** 원본 통계 직접 조회")
                    st.json(assessment["calculation"])
                for doc in message["documents"]:
                    metadata = doc.get("metadata", {})
                    st.markdown(f"**문서 ID:** `{doc['id']}`  ·  **유사도:** {doc.get('score', 0):.4f}")
                    st.json({
                        "행정동": metadata.get("region_name"),
                        "행정동 코드": metadata.get("region_code"),
                        "업종": metadata.get("industry_name"),
                        "업종 코드": metadata.get("industry_code"),
                        "기준 분기": metadata.get("quarter_code"),
                        "문서 유형": metadata.get("doc_type"),
                        "출처 파일": metadata.get("source_file"),
                        "원본 키": metadata.get("source_key"),
                    })
                    st.caption(doc.get("text", ""))
                    st.divider()
                if message.get("index"):
                    st.caption(f"Pinecone index: {message['index']}")

st.markdown("#### 예시 질문")
example_cols = st.columns(len(EXAMPLES))
for col, example in zip(example_cols, EXAMPLES):
    if col.button(example, key=f"example-{EXAMPLES.index(example)}", use_container_width=True):
        _run_question(example)
        st.rerun()

