from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from src.config import ROOT, SETTINGS
from src.data_loader import load_sources
from src.embedding import GeminiEmbedder
from src.pinecone_manager import call_pinecone, open_existing_indexes, open_existing_v2_index


def _multilevel_v2_corpus_path(root=ROOT):
    """Resolve the v2 corpus from the local analysis layout or deployed repo root."""
    candidates = (
        root / "data" / "reduction_v2" / "rag_corpus_multilevel_v2.jsonl",
        root / "rag_corpus_multilevel_v2.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "; ".join(str(path.resolve(strict=False)) for path in candidates)
    raise FileNotFoundError(f"Multilevel v2 corpus not found. Checked paths: {checked}")


@lru_cache(maxsize=1)
def _name_maps():
    sales, stores = load_sources()
    regions = dict(zip(sales["행정동_코드_명"].astype(str), sales["행정동_코드"].astype(str)))
    industries = dict(zip(sales["서비스_업종_코드_명"].astype(str), sales["서비스_업종_코드"].astype(str)))
    industries.update(dict(zip(stores["서비스_업종_코드_명"].astype(str), stores["서비스_업종_코드"].astype(str))))
    return regions, industries


def _query_entities(question: str) -> dict:
    regions, industries = _name_maps()
    region_matches = sorted(
        ((question.find(name), code) for name, code in regions.items() if name and name in question),
        key=lambda item: item[0],
    )
    region_codes = list(dict.fromkeys(code for _, code in region_matches))
    industry_names = [name for name in industries if name and name in question]
    if "한식" in question and "한식음식점" in industries:
        industry_names.append("한식음식점")
    industry_codes = list(dict.fromkeys(industries[name] for name in industry_names))

    year_match = re.search(r"(20\d{2})\s*년", question)
    year = year_match.group(1) if year_match else "2025"
    range_match = re.search(r"([1-4])\s*~\s*([1-4])\s*분기", question)
    q_nums = sorted({int(n) for n in re.findall(r"([1-4])\s*분기", question)})
    if range_match:
        start_q, end_q = map(int, range_match.groups())
        q_nums = list(range(min(start_q, end_q), max(start_q, end_q) + 1))
    elif len(q_nums) == 2 and ("부터" in question or "까지" in question):
        q_nums = list(range(q_nums[0], q_nums[-1] + 1))

    sales_question = any(word in question for word in ("매출", "매출액", "매출금액"))
    stores_question = any(word in question for word in ("점포", "개업", "폐업", "점포 수"))
    comparison_question = any(word in question for word in ("비교", "대비", "차이")) and len(region_codes) >= 2
    if comparison_question:
        intent = "regional_comparison"
    elif stores_question and not industry_codes:
        intent = "total_aggregation"
    else:
        intent = "single_statistic"

    metric = "당월_매출_금액" if sales_question else "점포_수" if stores_question else None
    return {
        "intent": intent,
        "region_codes": region_codes,
        "industry_codes": industry_codes,
        "quarter_codes": [f"{year}{n}" for n in q_nums],
        "metric": metric,
    }


def classify_query_intent(question: str) -> dict:
    """Lightweight v2 intent/entity parser; it does not infer missing dimensions."""
    return _query_entities(question)


def parse_filters(question: str, mode: str) -> dict:
    entities = _query_entities(question)
    filters = {}
    if entities["region_codes"]:
        filters["region_code"] = {"$in": entities["region_codes"]}
    if entities["industry_codes"]:
        filters["industry_code"] = {"$in": entities["industry_codes"]}
    # Keep full time-series questions unfiltered; filtering to the first quarter would
    # hide the other observations needed for a comparison.
    if entities["quarter_codes"] and not any(term in question for term in ("분기별", "분기마다", "시계열")):
        codes = entities["quarter_codes"]
        filters["quarter_code"] = {"$eq": codes[0]} if len(codes) == 1 else {"$in": codes}
    doc_types = []
    sales_question = any(word in question for word in ("매출", "매출액", "매출금액"))
    stores_question = any(word in question for word in ("점포", "개업", "폐업", "점포 수"))
    ranking_question = any(word in question for word in ("순위", "상위", "가장 높은", "가장 많은", "랭킹", "최고", "최다"))
    if sales_question:
        doc_types.extend(["sales_row", "sales_time_series"])
        if ranking_question:
            doc_types.extend(["sales_industry_ranking", "sales_region_ranking"])
    if stores_question:
        doc_types.extend(["stores_row", "stores_time_series"])
        if ranking_question:
            doc_types.extend(["stores_industry_ranking", "stores_region_ranking"])
    if mode == "multilevel_v2" and entities["intent"] == "total_aggregation":
        # Only source rows are eligible; do not treat a top-k subset as an aggregate.
        doc_types = ["stores_row"]
    elif mode == "multilevel_v2" and entities["intent"] == "regional_comparison":
        # A single industry (when specified) and quarter are applied uniformly to both regions.
        doc_types = ["sales_row"] if sales_question else ["stores_row"] if stores_question else []
    elif mode in {"multilevel", "multilevel_v2"}:
        doc_types.append("matched_sales_store_comparison")
        if any(word in question for word in ("비교", "차이", "함께")):
            doc_types.extend(["sales_row", "stores_row"])
    if doc_types:
        filters["doc_type"] = {"$in": sorted(set(doc_types))}
    return filters


class Retriever:
    def __init__(self, mode: str):
        if mode not in {"basic", "multilevel", "multilevel_v2"}:
            raise ValueError(mode)
        self.mode = mode
        if mode == "multilevel_v2":
            self.index, self.index_name = open_existing_v2_index()
            self.corpus_path = _multilevel_v2_corpus_path(ROOT)
        else:
            self.index = open_existing_indexes()[mode]
            self.index_name = SETTINGS.raw["pinecone"]["indexes"][mode]
            path_key = "basic_corpus" if mode == "basic" else "multilevel_corpus"
            self.corpus_path = SETTINGS.path(path_key)
        self.embedder = GeminiEmbedder()
        self.doc_offsets = {}
        with self.corpus_path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                doc_id = json.loads(line).get("id")
                if doc_id:
                    self.doc_offsets[doc_id] = (offset, len(line))

    def retrieve(self, question: str, top_k: int | None = None):
        vector = self.embedder.embed_query(question)
        kwargs = {"vector": vector.tolist(), "top_k": top_k or SETTINGS.raw["pinecone"]["query_top_k"],
                  "include_metadata": True}
        filter_ = parse_filters(question, self.mode)
        if filter_:
            kwargs["filter"] = filter_
        result = call_pinecone("query", lambda: self.index.query(**kwargs))
        matches = []
        for item in result.matches:
            location = self.doc_offsets.get(item.id)
            if location is None:
                continue
            with self.corpus_path.open("rb") as f:
                f.seek(location[0])
                doc = json.loads(f.read(location[1]))
            local_metadata = doc["metadata"]
            remote_metadata = dict(getattr(item, "metadata", {}) or {})
            if self.mode == "multilevel_v2":
                mismatches = [
                    key for key, value in local_metadata.items()
                    if value is not None and remote_metadata.get(key) != value
                ]
                if mismatches:
                    raise RuntimeError(
                        f"Pinecone metadata mismatch for {item.id}: {', '.join(mismatches)}"
                    )
            matches.append({"id": item.id, "score": float(item.score),
                            "metadata": remote_metadata if self.mode == "multilevel_v2" else local_metadata,
                            "text": doc["text"],
                            "source_values": doc.get("source_values"), "key": doc.get("key")})
        return matches
