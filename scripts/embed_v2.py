#!/usr/bin/env python3
"""
Minimal v2-specific embedding runner and validator for data/reduction_v2/rag_corpus_multilevel_v2.jsonl.

- Reuses GeminiEmbedder, estimate_tokens, and text_fingerprint from src/embedding.py.
- Uses strictly isolated storage:
    - Cache:       data/cache/v2_embedding_shards/
    - Checkpoints: data/cache/v2_checkpoints/
- Reuses cached vectors ONLY when doc_id, text_fingerprint, model, dimension,
  and task_type all match (and vector is finite & unit-normed).
- Never touches v1 corpora, v1 caches/checkpoints, or Pinecone.
"""

from __future__ import annotations

import argparse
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
from src.embedding import GeminiEmbedder, estimate_tokens, text_fingerprint
from src.usage import FreeTierQuotaExceeded

CORPUS_V2 = ROOT / "data/reduction_v2/rag_corpus_multilevel_v2.jsonl"
V2_CACHE_DIR = ROOT / "data/cache/v2_embedding_shards"
V2_CHECKPOINT_DIR = ROOT / "data/cache/v2_checkpoints"
V2_REPORT_JSON = ROOT / "data/reduction_v2/v2_embedding_report.json"
V2_REPORT_MD = ROOT / "data/reduction_v2/EMBEDDING_REPORT.md"
USAGE_LOG = SETTINGS.path("usage_log")

EXPECTED_DOC_COUNT = 1468


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_v2_corpus() -> list[dict[str, Any]]:
    docs = []
    seen: set[str] = set()
    with CORPUS_V2.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_id = doc["id"]
            if doc_id in seen:
                raise ValueError(f"Duplicate document ID in v2 corpus: {doc_id}")
            seen.add(doc_id)
            docs.append(doc)
    if len(docs) != EXPECTED_DOC_COUNT:
        raise ValueError(f"Expected {EXPECTED_DOC_COUNT} docs in {CORPUS_V2}, found {len(docs)}")
    return docs


def load_v2_cache(model: str, dimension: int, task_type: str) -> tuple[dict[str, tuple[str, np.ndarray]], int, int]:
    """Load compatible cached vectors matching model, dimension, and task_type."""
    V2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    compatible: dict[str, tuple[str, np.ndarray]] = {}
    next_shard_num = 0
    total_shard_entries = 0

    for path in sorted(V2_CACHE_DIR.glob("shard-*.npz")):
        shard_idx = int(path.stem.split("-")[-1])
        next_shard_num = max(next_shard_num, shard_idx + 1)
        with np.load(path, allow_pickle=False) as arc:
            ids = arc["ids"].astype(str).tolist()
            fps = arc["fingerprints"].astype(str).tolist()
            models = arc["models"].astype(str).tolist() if "models" in arc.files else []
            dims = arc["dimensions"].astype(int).tolist() if "dimensions" in arc.files else []
            tasks = arc["task_types"].astype(str).tolist() if "task_types" in arc.files else []
            vecs = arc["vectors"].astype(np.float32)

            total_shard_entries += len(ids)
            if not (len(ids) == len(fps) == len(models) == len(dims) == len(tasks) == vecs.shape[0]):
                continue
            for i, doc_id in enumerate(ids):
                vec = vecs[i]
                if (
                    models[i] == model
                    and dims[i] == dimension
                    and tasks[i] == task_type
                    and vec.shape == (dimension,)
                    and bool(np.all(np.isfinite(vec)))
                    and abs(float(np.linalg.norm(vec)) - 1.0) <= 1e-4
                ):
                    compatible[doc_id] = (fps[i], vec)
    return compatible, next_shard_num, total_shard_entries


def save_v2_shard(
    shard_num: int,
    ids: list[str],
    fingerprints: list[str],
    vectors: np.ndarray,
    model: str,
    dimension: int,
    task_type: str,
) -> Path:
    path = V2_CACHE_DIR / f"shard-{shard_num:07d}.npz"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing v2 shard: {path.name}")
    tmp = path.with_suffix(".tmp.npz")
    n = len(ids)
    np.savez_compressed(
        tmp,
        ids=np.asarray(ids, dtype="U80"),
        fingerprints=np.asarray(fingerprints, dtype="U64"),
        models=np.asarray([model] * n, dtype="U64"),
        dimensions=np.asarray([dimension] * n, dtype=np.int32),
        task_types=np.asarray([task_type] * n, dtype="U32"),
        vectors=np.asarray(vectors, dtype=np.float32),
    )
    tmp.replace(path)
    with (V2_CACHE_DIR / "manifest.jsonl").open("a", encoding="utf-8") as mf:
        mf.write(
            json.dumps(
                {
                    "shard": path.name,
                    "items": n,
                    "model": model,
                    "dimension": dimension,
                    "task_type": task_type,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return path


def append_checkpoint_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for doc_id in ids:
            f.write(doc_id + "\n")


def save_checkpoint_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def validate_v2_embeddings(docs: list[dict[str, Any]], model: str, dimension: int, task_type: str) -> dict[str, Any]:
    expected_map = {d["id"]: text_fingerprint(d["text"], model, dimension) for d in docs}
    seen_ids: list[str] = []
    duplicate_ids: list[str] = []
    seen_set: set[str] = set()
    norms: list[float] = []
    non_finite = 0
    bad_dim = 0
    bad_meta = 0
    fp_mismatch = 0
    shards_info: list[dict[str, Any]] = []

    for path in sorted(V2_CACHE_DIR.glob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as arc:
            ids = arc["ids"].astype(str).tolist()
            fps = arc["fingerprints"].astype(str).tolist()
            models = arc["models"].astype(str).tolist()
            dims = arc["dimensions"].astype(int).tolist()
            tasks = arc["task_types"].astype(str).tolist()
            vecs = arc["vectors"].astype(np.float32)

            shards_info.append({"shard": path.name, "items": len(ids), "bytes": path.stat().st_size})
            for i, doc_id in enumerate(ids):
                seen_ids.append(doc_id)
                if doc_id in seen_set:
                    duplicate_ids.append(doc_id)
                seen_set.add(doc_id)

                vec = vecs[i]
                if vec.shape != (dimension,):
                    bad_dim += 1
                if not bool(np.all(np.isfinite(vec))):
                    non_finite += 1
                else:
                    norms.append(float(np.linalg.norm(vec)))
                if models[i] != model or dims[i] != dimension or tasks[i] != task_type:
                    bad_meta += 1
                if expected_map.get(doc_id) != fps[i]:
                    fp_mismatch += 1

    missing_ids = sorted(set(expected_map) - seen_set)
    extra_ids = sorted(seen_set - set(expected_map))
    min_norm = min(norms) if norms else 0.0
    max_norm = max(norms) if norms else 0.0

    passed = (
        len(seen_ids) == EXPECTED_DOC_COUNT
        and len(seen_set) == EXPECTED_DOC_COUNT
        and not duplicate_ids
        and not missing_ids
        and not extra_ids
        and bad_dim == 0
        and non_finite == 0
        and bad_meta == 0
        and fp_mismatch == 0
        and min_norm >= 0.9999
        and max_norm <= 1.0001
    )

    return {
        "validation_passed": passed,
        "expected_doc_count": EXPECTED_DOC_COUNT,
        "total_cached_entries": len(seen_ids),
        "unique_cached_ids": len(seen_set),
        "duplicate_id_count": len(duplicate_ids),
        "missing_id_count": len(missing_ids),
        "extra_id_count": len(extra_ids),
        "bad_dimension_count": bad_dim,
        "non_finite_vector_count": non_finite,
        "metadata_mismatch_count": bad_meta,
        "fingerprint_mismatch_count": fp_mismatch,
        "vector_dimension": dimension,
        "vector_dtype": "float32",
        "min_l2_norm": round(min_norm, 8),
        "max_l2_norm": round(max_norm, 8),
        "shard_count": len(shards_info),
        "total_shard_bytes": sum(s["bytes"] for s in shards_info),
        "shards": shards_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and validate v2 Multilevel embeddings")
    parser.add_argument("--dry-run", action="store_true", help="Plan batches without API calls")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing v2 shards only")
    args = parser.parse_args()

    model = SETTINGS.model("EMBEDDING_MODEL", "embedding", "model")
    dimension = int(SETTINGS.raw["embedding"]["dimension"])
    task_type = str(SETTINGS.raw["embedding"]["task_document"])
    ing_cfg = SETTINGS.raw["ingestion"]
    daily_cap = int(ing_cfg["daily_request_cap"])
    max_batch_tokens = int(ing_cfg["max_batch_tokens"])
    max_batch_docs = int(ing_cfg["max_batch_docs"])
    interval_sec = float(ing_cfg["request_interval_seconds"])

    docs = load_v2_corpus()

    if args.validate_only:
        val = validate_v2_embeddings(docs, model, dimension, task_type)
        print(json.dumps(val, indent=2, ensure_ascii=False))
        if not val["validation_passed"]:
            raise SystemExit(1)
        return

    compatible_cache, next_shard_num, _ = load_v2_cache(model, dimension, task_type)
    V2_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ck_ids_file = V2_CHECKPOINT_DIR / "completed_embeddings.txt"
    ck_status_file = V2_CHECKPOINT_DIR / "embedding_checkpoint.json"

    # Determine docs needing embedding (reuse ONLY when id, fingerprint, model, dim, task_type match)
    cache_hits = 0
    pending_docs: list[dict[str, Any]] = []
    for d in docs:
        doc_id = d["id"]
        fp = text_fingerprint(d["text"], model, dimension)
        if doc_id in compatible_cache and compatible_cache[doc_id][0] == fp:
            cache_hits += 1
        else:
            pending_docs.append(d)

    # Construct adaptive batches
    batches: list[list[dict[str, Any]]] = []
    cur_batch: list[dict[str, Any]] = []
    cur_tokens = 0
    for d in pending_docs:
        tok = estimate_tokens(d["text"])
        if (cur_tokens + tok > max_batch_tokens or len(cur_batch) >= max_batch_docs) and cur_batch:
            batches.append(cur_batch)
            cur_batch = []
            cur_tokens = 0
        cur_batch.append(d)
        cur_tokens += tok
    if cur_batch:
        batches.append(cur_batch)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "corpus": str(CORPUS_V2.relative_to(ROOT)).replace("\\", "/"),
            "total_docs": len(docs),
            "cache_hits": cache_hits,
            "pending_docs": len(pending_docs),
            "batches_required": len(batches),
            "model": model,
            "dimension": dimension,
            "task_type": task_type,
        }, indent=2, ensure_ascii=False))
        return

    usage_lines_before = len(USAGE_LOG.read_text(encoding="utf-8").splitlines()) if USAGE_LOG.exists() else 0
    embedder = GeminiEmbedder()

    t_start = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    last_req_time: float | None = None
    requests_made = 0
    newly_embedded = 0
    est_tokens_total = 0
    stopped_reason = "completed"

    try:
        for idx, batch in enumerate(batches, start=1):
            if requests_made >= daily_cap:
                stopped_reason = "daily_cap_reached"
                break
            if last_req_time is not None:
                wait = interval_sec - (time.monotonic() - last_req_time)
                if wait > 0:
                    time.sleep(wait)

            texts = [d["text"] for d in batch]
            batch_ids = [d["id"] for d in batch]
            batch_fps = [text_fingerprint(d["text"], model, dimension) for d in batch]
            batch_est_toks = sum(estimate_tokens(t) for t in texts)

            print(f"[{idx}/{len(batches)}] Embedding {len(batch)} docs (~{batch_est_toks:,} est tokens)...", flush=True)
            vecs = embedder.embed(texts, task_type)
            last_req_time = time.monotonic()
            requests_made += 1
            est_tokens_total += batch_est_toks

            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)

            save_v2_shard(next_shard_num, batch_ids, batch_fps, vecs, model, dimension, task_type)
            next_shard_num += 1
            append_checkpoint_ids(ck_ids_file, batch_ids)
            newly_embedded += len(batch_ids)

            save_checkpoint_status(ck_status_file, {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "running",
                "model": model,
                "dimension": dimension,
                "task_type": task_type,
                "cache_hits_reused": cache_hits,
                "newly_embedded": newly_embedded,
                "requests_made": requests_made,
                "batches_completed": idx,
                "batches_total": len(batches),
            })

    except FreeTierQuotaExceeded as exc:
        stopped_reason = f"quota_exceeded: {exc}"
        print(f"STOPPED (quota): {exc}", flush=True)
    except Exception as exc:
        stopped_reason = f"error: {type(exc).__name__}: {exc}"
        print(f"STOPPED (error): {stopped_reason}", flush=True)

    elapsed_sec = round(time.monotonic() - t_start, 2)
    finished_utc = datetime.now(timezone.utc).isoformat()

    # Collect usage log entries added during this run
    new_usage_entries = []
    if USAGE_LOG.exists():
        all_lines = USAGE_LOG.read_text(encoding="utf-8").splitlines()
        for line in all_lines[usage_lines_before:]:
            if line.strip():
                new_usage_entries.append(json.loads(line))

    provider_tokens_returned = sum(e["input_tokens"] for e in new_usage_entries if e.get("input_tokens") is not None)
    provider_tokens_missing_count = sum(1 for e in new_usage_entries if e.get("input_tokens") is None)
    rough_est_logged = sum(e.get("input_tokens_estimate") or 0 for e in new_usage_entries)

    validation = validate_v2_embeddings(docs, model, dimension, task_type)

    final_status = {
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "elapsed_seconds": elapsed_sec,
        "status": stopped_reason,
        "corpus_path": str(CORPUS_V2.relative_to(ROOT)).replace("\\", "/"),
        "corpus_sha256": sha256_file(CORPUS_V2),
        "model": model,
        "dimension": dimension,
        "task_type": task_type,
        "cache_hits_reused": cache_hits,
        "newly_embedded_docs": newly_embedded,
        "api_requests_made": requests_made,
        "conservative_est_tokens_0_85": est_tokens_total,
        "logged_rough_est_tokens": rough_est_logged,
        "provider_tokens_returned": provider_tokens_returned if provider_tokens_missing_count == 0 else None,
        "provider_usage_entries_without_token_count": provider_tokens_missing_count,
        "validation": validation,
    }

    save_checkpoint_status(ck_status_file, final_status)
    V2_REPORT_JSON.write_text(json.dumps(final_status, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Multilevel v2 Embedding Execution & Validation Report",
        "",
        f"- **Status:** `{stopped_reason}`",
        f"- **Corpus:** `{final_status['corpus_path']}` (`{len(docs):,}` docs, SHA-256 `{final_status['corpus_sha256']}`)",
        f"- **Config:** `{model}` | `dimension={dimension}` | `task_type={task_type}`",
        f"- **Isolated Cache:** `data/cache/v2_embedding_shards/` (`{validation['shard_count']}` shards, `{validation['total_shard_bytes']:,}` bytes)",
        f"- **Isolated Checkpoints:** `data/cache/v2_checkpoints/`",
        "",
        "## Execution Metrics",
        f"- **Cache hits reused:** `{cache_hits:,}`",
        f"- **Newly embedded documents:** `{newly_embedded:,}`",
        f"- **Actual API requests made:** `{requests_made}`",
        f"- **Estimated tokens (`0.85x` conservative):** `{est_tokens_total:,}` (usage-log rough estimate: `{rough_est_logged:,}`; provider `usage_metadata` missing on `{provider_tokens_missing_count}`/{len(new_usage_entries)} entries)",
        f"- **Processing time:** `{elapsed_sec:.2f}` seconds (~`{elapsed_sec/60:.2f}` minutes)",
        "",
        "## Validation Results",
        f"- **Validation passed:** `{validation['validation_passed']}`",
        f"- **Unique IDs represented:** `{validation['unique_cached_ids']:,} / {validation['expected_doc_count']:,}` (duplicates: `{validation['duplicate_id_count']}`, missing: `{validation['missing_id_count']}`, extra: `{validation['extra_id_count']}`)",
        f"- **Vector dimension / dtype:** `{validation['vector_dimension']}` / `{validation['vector_dtype']}` (dim errors: `{validation['bad_dimension_count']}`)",
        f"- **Non-finite vectors:** `{validation['non_finite_vector_count']}`",
        f"- **Metadata / fingerprint mismatches:** `{validation['metadata_mismatch_count']}` / `{validation['fingerprint_mismatch_count']}`",
        f"- **L2 norm range:** `[{validation['min_l2_norm']}, {validation['max_l2_norm']}]`",
    ]
    V2_REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\nEmbedding run complete:")
    print(f"  Status: {stopped_reason} | Validation passed: {validation['validation_passed']}")
    print(f"  Requests: {requests_made} | Newly embedded: {newly_embedded} | Elapsed: {elapsed_sec:.2f}s")
    if not validation["validation_passed"] or stopped_reason != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
