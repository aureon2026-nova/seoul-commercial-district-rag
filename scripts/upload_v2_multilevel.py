#!/usr/bin/env python3
"""
Upload pre-computed Multilevel v2 embeddings to Pinecone index `seoul-smallbiz-multilevel-v2`.

- Reuses validated vectors from data/cache/v2_embedding_shards/ (ZERO Gemini calls).
- Creates `seoul-smallbiz-multilevel-v2` (dim=512, cosine, serverless aws/us-east-1) if absent.
- Upserts in batches of 100 using original IDs for idempotency.
- Tracks progress in data/cache/v2_checkpoints/completed_upserts_multilevel_v2.txt.
- Verifies final vector count and runs a sample similarity search using a cached vector.
- Never touches v1 indexes, v1 corpora, v1 caches, or regenerates v2 embeddings.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import SETTINGS
from src.embedding import text_fingerprint
from src.pinecone_manager import _validate_index_config, call_pinecone, connect_pinecone
from src.usage import FreeTierQuotaExceeded

CORPUS_V2 = ROOT / "data/reduction_v2/rag_corpus_multilevel_v2.jsonl"
V2_CACHE_DIR = ROOT / "data/cache/v2_embedding_shards"
V2_CHECKPOINT_DIR = ROOT / "data/cache/v2_checkpoints"
UPERT_CK_FILE = V2_CHECKPOINT_DIR / "completed_upserts_multilevel_v2.txt"
UPLOAD_STATUS_FILE = V2_CHECKPOINT_DIR / "upload_checkpoint.json"
REPORT_JSON = ROOT / "data/reduction_v2/v2_pinecone_ingestion_report.json"
REPORT_MD = ROOT / "data/reduction_v2/PINECONE_INGESTION_REPORT.md"

TARGET_INDEX = "seoul-smallbiz-multilevel-v2"
EXPECTED_COUNT = 1468


def load_v2_corpus() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    docs = []
    by_id: dict[str, dict[str, Any]] = {}
    with CORPUS_V2.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_id = doc["id"]
            if doc_id in by_id:
                raise ValueError(f"Duplicate doc_id in v2 corpus: {doc_id}")
            docs.append(doc)
            by_id[doc_id] = doc
    if len(docs) != EXPECTED_COUNT:
        raise ValueError(f"Expected {EXPECTED_COUNT} docs, got {len(docs)}")
    return docs, by_id


def load_v2_vectors(docs_by_id: dict[str, dict[str, Any]], model: str, dimension: int, task_type: str) -> dict[str, np.ndarray]:
    vectors: dict[str, np.ndarray] = {}
    for path in sorted(V2_CACHE_DIR.glob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as arc:
            ids = arc["ids"].astype(str).tolist()
            fps = arc["fingerprints"].astype(str).tolist()
            models = arc["models"].astype(str).tolist()
            dims = arc["dimensions"].astype(int).tolist()
            tasks = arc["task_types"].astype(str).tolist()
            vecs = arc["vectors"].astype(np.float32)
            for i, doc_id in enumerate(ids):
                doc = docs_by_id.get(doc_id)
                if doc is None:
                    raise ValueError(f"Cached ID {doc_id} not in v2 corpus")
                expected_fp = text_fingerprint(doc["text"], model, dimension)
                if models[i] != model or dims[i] != dimension or tasks[i] != task_type or fps[i] != expected_fp:
                    raise ValueError(f"Cache compatibility mismatch for {doc_id} in {path.name}")
                vec = vecs[i]
                if vec.shape != (dimension,) or not bool(np.all(np.isfinite(vec))):
                    raise ValueError(f"Invalid vector for {doc_id} in {path.name}")
                vectors[doc_id] = vec
    if len(vectors) != EXPECTED_COUNT:
        raise ValueError(f"Expected {EXPECTED_COUNT} cached vectors, loaded {len(vectors)}")
    return vectors


def load_id_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def append_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for doc_id in ids:
            f.write(doc_id + "\n")


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def ensure_v2_index(pc, dimension: int, metric: str, cloud: str, region: str) -> tuple[Any, dict[str, Any]]:
    from pinecone import ServerlessSpec

    existing_list = call_pinecone("list_indexes", pc.list_indexes)
    existing_names = {item.name for item in existing_list}
    created = False

    if TARGET_INDEX not in existing_names:
        if len(existing_names | {TARGET_INDEX}) > 5:
            raise RuntimeError(
                f"Pinecone Starter allows at most 5 indexes; existing={sorted(existing_names)}."
            )
        call_pinecone(
            "create_index",
            lambda: pc.create_index(
                name=TARGET_INDEX,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(cloud=cloud, region=region),
            ),
        )
        created = True

    desc = call_pinecone("describe_index", lambda: pc.describe_index(TARGET_INDEX))
    started = time.monotonic()
    while not bool(getattr(getattr(desc, "status", None), "ready", False)):
        if time.monotonic() - started > 90:
            raise RuntimeError(f"Pinecone index {TARGET_INDEX} did not become ready within 90 seconds.")
        time.sleep(2)
        desc = call_pinecone("describe_index", lambda: pc.describe_index(TARGET_INDEX))

    _validate_index_config(desc, TARGET_INDEX)
    host = getattr(desc, "host", None)
    if not host:
        raise RuntimeError(f"Index {TARGET_INDEX} did not return a host.")

    serverless = getattr(getattr(desc, "spec", None), "serverless", None)
    info = {
        "index_name": TARGET_INDEX,
        "created_this_run": created,
        "dimension": int(desc.dimension),
        "metric": getattr(desc, "metric", None),
        "cloud": getattr(serverless, "cloud", None),
        "region": getattr(serverless, "region", None),
        "host": host,
    }
    return pc.index(host=host, grpc=True), info


def main() -> None:
    model = SETTINGS.model("EMBEDDING_MODEL", "embedding", "model")
    dimension = int(SETTINGS.raw["embedding"]["dimension"])
    task_type = str(SETTINGS.raw["embedding"]["task_document"])
    metric = str(SETTINGS.raw["pinecone"]["metric"])
    cloud = str(SETTINGS.raw["pinecone"]["cloud"])
    region = str(SETTINGS.raw["pinecone"]["region"])
    batch_size = int(SETTINGS.raw["pinecone"]["upsert_batch_size"])

    docs, docs_by_id = load_v2_corpus()
    vectors = load_v2_vectors(docs_by_id, model, dimension, task_type)

    # Prepare metadata per document (strip None, add content_sha256, embedding_model, embedding_dimension)
    metadata_by_id: dict[str, dict[str, Any]] = {}
    all_metadata_keys: set[str] = set()
    for d in docs:
        doc_id = d["id"]
        meta = {k: v for k, v in d["metadata"].items() if v is not None}
        meta["content_sha256"] = hashlib.sha256(d["text"].encode("utf-8")).hexdigest()
        meta["embedding_model"] = model
        meta["embedding_dimension"] = dimension
        metadata_by_id[doc_id] = meta
        all_metadata_keys.update(meta.keys())

    pc = connect_pinecone()
    index, index_info = ensure_v2_index(pc, dimension, metric, cloud, region)

    completed_upserts = load_id_set(UPERT_CK_FILE)
    pending_ids = [d["id"] for d in docs if d["id"] not in completed_upserts]

    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    newly_upserted = 0
    upsert_batches = 0
    stopped_reason = "completed"

    try:
        for start in range(0, len(pending_ids), batch_size):
            part = pending_ids[start : start + batch_size]
            records = [
                {"id": doc_id, "values": vectors[doc_id].tolist(), "metadata": metadata_by_id[doc_id]}
                for doc_id in part
            ]
            call_pinecone("upsert", lambda records=records: index.upsert(vectors=records), items=len(records))
            append_ids(UPERT_CK_FILE, part)
            completed_upserts.update(part)
            newly_upserted += len(part)
            upsert_batches += 1
            save_json_atomic(UPLOAD_STATUS_FILE, {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "index_name": TARGET_INDEX,
                "status": "running",
                "total_upserted": len(completed_upserts),
                "newly_upserted_this_run": newly_upserted,
                "upsert_batches_this_run": upsert_batches,
            })
            print(f"[Batch {upsert_batches}] Upserted {len(part)} vectors ({len(completed_upserts)}/{EXPECTED_COUNT})", flush=True)
    except FreeTierQuotaExceeded as exc:
        stopped_reason = f"quota_exceeded: {exc}"
        print(f"STOPPED (quota): {exc}", flush=True)
    except Exception as exc:
        stopped_reason = f"error: {type(exc).__name__}: {exc}"
        print(f"STOPPED (error): {stopped_reason}", flush=True)

    # Verify index vector count (allow brief eventual consistency wait up to 15s)
    final_vector_count = None
    namespace_counts = {}
    if stopped_reason == "completed":
        for _ in range(8):
            stats = call_pinecone("describe_index_stats", lambda: index.describe_index_stats())
            final_vector_count = int(getattr(stats, "total_vector_count", 0))
            namespaces = getattr(stats, "namespaces", {}) or {}
            namespace_counts = {str(k): int(getattr(v, "vector_count", 0)) for k, v in namespaces.items()}
            if final_vector_count == EXPECTED_COUNT:
                break
            time.sleep(2)

    # Sample similarity search using existing cached vector (zero Gemini calls!)
    # Query vector: Q001 source doc (20254 Gongdeok 한식음식점 sales_row)
    sample_query_id = "sales-c67f979ff883d426ef4536bc8cc6c2e2f9fb1ab2d8d49b179a947f253fe6972f"
    sample_search = None
    if stopped_reason == "completed" and sample_query_id in vectors:
        q_vec = vectors[sample_query_id].tolist()
        res = call_pinecone(
            "query",
            lambda: index.query(vector=q_vec, top_k=5, include_metadata=True),
            items=1,
        )
        matches_out = []
        for m in getattr(res, "matches", []) or []:
            md = dict(getattr(m, "metadata", {}) or {})
            matches_out.append({
                "id": m.id,
                "score": round(float(m.score), 6),
                "doc_type": md.get("doc_type"),
                "region_code": md.get("region_code"),
                "region_name": md.get("region_name"),
                "industry_code": md.get("industry_code"),
                "industry_name": md.get("industry_name"),
                "quarter_code": md.get("quarter_code"),
                "representation": md.get("representation"),
            })
        sample_search = {
            "query_mode": "cached_document_vector_no_gemini_call",
            "query_doc_id": sample_query_id,
            "query_doc_description": "20254 공덕동(11440565) 한식음식점(CS100001) sales_row",
            "top_k": 5,
            "matches": matches_out,
        }

    elapsed = round(time.monotonic() - t0, 2)
    report = {
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "status": stopped_reason,
        "index": index_info,
        "expected_vectors": EXPECTED_COUNT,
        "previously_upserted": len(completed_upserts) - newly_upserted,
        "newly_upserted_this_run": newly_upserted,
        "upsert_batches_this_run": upsert_batches,
        "total_checkpointed_upserts": len(completed_upserts),
        "final_pinecone_vector_count": final_vector_count,
        "namespace_counts": namespace_counts,
        "vector_count_verified": final_vector_count == EXPECTED_COUNT,
        "metadata_fields_stored": sorted(all_metadata_keys),
        "sample_similarity_search": sample_search,
    }

    save_json_atomic(UPLOAD_STATUS_FILE, report)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Multilevel v2 Pinecone Ingestion Report",
        "",
        f"- **Status:** `{stopped_reason}`",
        f"- **Index:** `{index_info['index_name']}` (`dimension={index_info['dimension']}`, `metric={index_info['metric']}`, `{index_info['cloud']}/{index_info['region']}`, created this run: `{index_info['created_this_run']}`)",
        f"- **Upserted Vectors:** `{newly_upserted:,}` newly upserted (`{upsert_batches}` batches of up to `{batch_size}`); total checkpointed: `{len(completed_upserts):,}`",
        f"- **Final Pinecone Vector Count:** `{final_vector_count}` (matches expected `{EXPECTED_COUNT}`: `{final_vector_count == EXPECTED_COUNT}`)",
        f"- **Gemini API Calls Made:** `0` (reused validated `v2_embedding_shards`)",
        f"- **Metadata Fields Stored ({len(all_metadata_keys)}):** `{', '.join(sorted(all_metadata_keys))}`",
        "",
        "## Sample Similarity Search (`top_k=5`, cached query vector)",
        f"- Query doc: `{sample_query_id}` (`20254 공덕동 한식음식점 sales_row`)",
        "",
        "| Rank | ID | Score | Doc Type | Region | Industry | Quarter |",
        "|---:|---|---:|---|---|---|---|",
    ]
    if sample_search:
        for rank, m in enumerate(sample_search["matches"], start=1):
            md.append(
                f"| {rank} | `{m['id']}` | {m['score']} | `{m['doc_type']}` | {m['region_name']}({m['region_code']}) | {m['industry_name']}({m['industry_code']}) | {m['quarter_code']} |"
            )
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\nIngestion complete: status={stopped_reason}, final_pinecone_vector_count={final_vector_count}, elapsed={elapsed}s")
    if stopped_reason != "completed" or final_vector_count != EXPECTED_COUNT:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
