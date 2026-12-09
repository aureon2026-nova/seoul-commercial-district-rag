from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np

from src.config import SETTINGS
from src.document_builder import build_documents
from src.embedding import (cache_dir, estimate_tokens, save_cache_shard,
                           text_fingerprint)
from src.usage import FreeTierQuotaExceeded


def checkpoint_dir() -> Path:
    path = SETTINGS.path("checkpoint_dir")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_id_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def _append_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for doc_id in ids:
            f.write(doc_id + "\n")


def _load_cache():
    cached = {}
    shard_ids = {}
    for path in sorted(cache_dir().glob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["ids"].astype(str).tolist()
            fingerprints = archive["fingerprints"].astype(str).tolist()
            vectors = archive["vectors"].astype(np.float32)
            for i, doc_id in enumerate(ids):
                cached[doc_id] = (fingerprints[i], vectors[i])
            shard_ids[path] = dict(zip(ids, fingerprints))
    return cached, shard_ids


def _contains(index, ids):
    from src.pinecone_manager import call_pinecone
    present = {}
    for start in range(0, len(ids), 500):
        part = ids[start:start + 500]
        response = call_pinecone("fetch", lambda part=part: index.fetch(ids=part), items=len(part))
        present.update(getattr(response, "vectors", {}) or {})
    return present


def _target_modes(doc):
    if doc["metadata"].get("representation") == "individual_row":
        return ("basic", "multilevel")
    return ("multilevel",)


def _upload_vectors(index, ids, vectors, metadata_by_id):
    from src.pinecone_manager import call_pinecone
    step = int(SETTINGS.raw["pinecone"]["upsert_batch_size"])
    for start in range(0, len(ids), step):
        part = ids[start:start + step]
        records = [{"id": doc_id, "values": vectors[doc_id].tolist(),
                    "metadata": metadata_by_id[doc_id]} for doc_id in part]
        call_pinecone("upsert", lambda records=records: index.upsert(vectors=records), items=len(records))


def save_checkpoint(checkpoint_file: Path, *, total_embedded: int, total_basic: int,
                    total_multilevel: int, requests_today: int, status: str):
    data = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_embedded_docs": total_embedded,
        "total_upserted_basic": total_basic,
        "total_upserted_multilevel": total_multilevel,
        "session_requests": requests_today,
        "status": status
    }
    tmp = checkpoint_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(checkpoint_file)


def _simulate_dry_run(daily_cap: int, max_batch_tokens: int, max_batch_docs: int,
                      interval_sec: float, completed_embeddings: set[str],
                      completed_upserts: dict[str, set[str]]):
    multi_path = SETTINGS.path("multilevel_corpus")
    batches = []
    current_docs = []
    current_tokens = 0
    total_docs = 0
    already_completed_count = 0

    with multi_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total_docs += 1
            doc = json.loads(line)
            doc_id = doc["id"]
            if doc_id in completed_embeddings and all(doc_id in completed_upserts[m] for m in _target_modes(doc)):
                already_completed_count += 1
                continue
            tok = estimate_tokens(doc.get("text", ""))
            if (current_tokens + tok > max_batch_tokens or len(current_docs) >= max_batch_docs) and current_docs:
                batches.append((len(current_docs), current_tokens))
                current_docs = []
                current_tokens = 0
            current_docs.append(doc_id)
            current_tokens += tok

    if current_docs:
        batches.append((len(current_docs), current_tokens))

    total_requests = len(batches)
    total_days = int(np.ceil(total_requests / daily_cap)) if total_requests else 0
    doc_counts = [b[0] for b in batches] if batches else [0]
    token_counts = [b[1] for b in batches] if batches else [0]

    day_breakdown = []
    for day in range(1, total_days + 1):
        day_batches = batches[(day - 1) * daily_cap: day * daily_cap]
        d_docs = sum(b[0] for b in day_batches)
        d_tokens = sum(b[1] for b in day_batches)
        est_hours = (len(day_batches) * interval_sec) / 3600.0
        day_breakdown.append({
            "day": day,
            "requests": len(day_batches),
            "docs": d_docs,
            "est_tokens": d_tokens,
            "est_hours": round(est_hours, 2)
        })

    report = {
        "dry_run": True,
        "total_corpus_docs": total_docs,
        "already_completed_docs": already_completed_count,
        "remaining_docs_to_ingest": total_docs - already_completed_count,
        "total_batches_required": total_requests,
        "daily_request_cap": daily_cap,
        "request_interval_seconds": interval_sec,
        "max_batch_tokens_limit": max_batch_tokens,
        "max_batch_docs_limit": max_batch_docs,
        "docs_per_batch": {
            "min": int(min(doc_counts)),
            "max": int(max(doc_counts)),
            "mean": round(float(np.mean(doc_counts)), 1),
            "median": float(np.median(doc_counts))
        },
        "tokens_per_batch": {
            "min": int(min(token_counts)),
            "max": int(max(token_counts)),
            "mean": round(float(np.mean(token_counts)), 1),
            "median": float(np.median(token_counts))
        },
        "batches_exceeding_20k_tokens": sum(1 for t in token_counts if t > 20000),
        "batches_exceeding_30k_tokens": sum(1 for t in token_counts if t > 30000),
        "total_calendar_days_required": total_days,
        "day_by_day_schedule": day_breakdown
    }

    print(f"Total corpus documents: {total_docs:,}")
    print(f"Remaining documents to process: {report['remaining_docs_to_ingest']:,}")
    print(f"Total embedding API requests required: {total_requests:,}")
    print(f"Docs per batch: min={report['docs_per_batch']['min']}, max={report['docs_per_batch']['max']}, mean={report['docs_per_batch']['mean']}")
    print(f"Tokens per batch: min={report['tokens_per_batch']['min']:,}, max={report['tokens_per_batch']['max']:,}, mean={report['tokens_per_batch']['mean']:,}")
    print(f"Batches exceeding 20,000 tokens: {report['batches_exceeding_20k_tokens']}")
    print(f"Batches exceeding 30,000 tokens (TPM breach): {report['batches_exceeding_30k_tokens']}")
    print(f"Estimated calendar days at {daily_cap} requests/day: {total_days} days")
    print("\nDay-by-Day Schedule:")
    for d in day_breakdown:
        print(f"  Day {d['day']}: {d['requests']} requests | {d['docs']:,} docs | ~{d['est_tokens']:,} tokens | ~{d['est_hours']} hours")

    return report


def upload_all(dry_run: bool = False, daily_cap: int | None = None, interval: float | None = None):
    if not SETTINGS.path("basic_corpus").exists() or not SETTINGS.path("multilevel_corpus").exists():
        build_documents()
    from scripts.preflight_capacity import check_capacity
    check_capacity(raise_on_exceed=True)

    ingestion_cfg = SETTINGS.raw.get("ingestion", {})
    daily_cap = daily_cap if daily_cap is not None else int(ingestion_cfg.get("daily_request_cap", 900))
    max_batch_tokens = int(ingestion_cfg.get("max_batch_tokens", 20000))
    max_batch_docs = int(ingestion_cfg.get("max_batch_docs", 100))
    interval_sec = interval if interval is not None else float(ingestion_cfg.get("request_interval_seconds", 62.0))

    ck_dir = checkpoint_dir()
    emb_ck_file = ck_dir / "completed_embeddings.txt"
    basic_ck_file = ck_dir / "completed_upserts_basic.txt"
    multi_ck_file = ck_dir / "completed_upserts_multilevel.txt"
    status_ck_file = ck_dir / "ingestion_checkpoint.json"

    completed_embeddings = _load_id_set(emb_ck_file)
    completed_upserts = {
        "basic": _load_id_set(basic_ck_file),
        "multilevel": _load_id_set(multi_ck_file),
    }

    print(f"Ingestion checkpoint loaded: {len(completed_embeddings):,} embedded, "
          f"{len(completed_upserts['basic']):,} basic, {len(completed_upserts['multilevel']):,} multilevel.")

    if dry_run:
        print("\n=== DRY-RUN MODE: Simulating Adaptive Batching & Multi-Day Ingestion ===")
        print("Zero external API calls will be made (No Gemini, No Pinecone).\n")
        return _simulate_dry_run(daily_cap=daily_cap, max_batch_tokens=max_batch_tokens,
                                 max_batch_docs=max_batch_docs, interval_sec=interval_sec,
                                 completed_embeddings=completed_embeddings,
                                 completed_upserts=completed_upserts)

    from src.embedding import GeminiEmbedder
    from src.pinecone_manager import open_existing_indexes
    indexes = open_existing_indexes()
    embedder = GeminiEmbedder()

    cached, shard_ids = _load_cache()
    existing_shards = list(cache_dir().glob("shard-*.npz"))
    shard_number = max((int(p.stem.split("-")[-1]) for p in existing_shards), default=-1) + 1

    totals = {"embedded": 0, "basic": 0, "multilevel": 0}
    requests_session = 0
    last_request_time = None
    stopped_reason = "completed"

    current_batch = []
    current_tokens = 0
    total_corpus_docs = 282211

    def process_batch(docs):
        nonlocal shard_number, requests_session, last_request_time, stopped_reason

        if not docs:
            return

        new_docs = [d for d in docs if d["id"] not in completed_embeddings]
        vectors = {}
        for d in docs:
            doc_id = d["id"]
            if doc_id in cached:
                vectors[doc_id] = cached[doc_id][1]

        if new_docs:
            if last_request_time is not None:
                elapsed = time.monotonic() - last_request_time
                sleep_needed = interval_sec - elapsed
                if sleep_needed > 0:
                    time.sleep(sleep_needed)

            texts = [d["text"] for d in new_docs]
            est_batch_tokens = sum(estimate_tokens(t) for t in texts)
            print(f"[{requests_session + 1}/{daily_cap} today | {len(completed_embeddings) + len(new_docs):,}/{total_corpus_docs}] "
                  f"Embedding {len(new_docs)} docs (~{est_batch_tokens:,} est tokens)...")

            generated = embedder.embed(texts, SETTINGS.raw["embedding"]["task_document"])
            last_request_time = time.monotonic()
            requests_session += 1

            norms = np.linalg.norm(generated, axis=1, keepdims=True)
            generated = generated / np.maximum(norms, 1e-12)
            new_ids = [d["id"] for d in new_docs]
            fingerprints = [text_fingerprint(d["text"], embedder.model, embedder.dimension) for d in new_docs]

            # Save to persistent shard cache (NEVER unlinked/deleted)
            save_cache_shard(shard_number, new_ids, fingerprints, generated)
            shard_number += 1

            for i, doc_id in enumerate(new_ids):
                vectors[doc_id] = generated[i]
                cached[doc_id] = (fingerprints[i], generated[i])
                completed_embeddings.add(doc_id)

            _append_ids(emb_ck_file, new_ids)
            totals["embedded"] += len(new_ids)

        metadata_by_id = {
            d["id"]: {k: v for k, v in d["metadata"].items() if v is not None}
            for d in docs
        }
        for doc in docs:
            doc_id = doc["id"]
            metadata_by_id[doc_id]["embedding_model"] = embedder.model
            metadata_by_id[doc_id]["embedding_dimension"] = embedder.dimension

        for mode in indexes:
            to_upsert = [d["id"] for d in docs if mode in _target_modes(d) and d["id"] not in completed_upserts[mode]]
            if to_upsert:
                missing_vecs = [doc_id for doc_id in to_upsert if doc_id not in vectors]
                if missing_vecs:
                    raise RuntimeError(f"Vectors missing for {len(missing_vecs)} docs during upsert to {mode}.")
                _upload_vectors(indexes[mode], to_upsert, vectors, metadata_by_id)
                for doc_id in to_upsert:
                    completed_upserts[mode].add(doc_id)
                target_file = basic_ck_file if mode == "basic" else multi_ck_file
                _append_ids(target_file, to_upsert)
                totals[mode] += len(to_upsert)

        save_checkpoint(status_ck_file,
                        total_embedded=len(completed_embeddings),
                        total_basic=len(completed_upserts["basic"]),
                        total_multilevel=len(completed_upserts["multilevel"]),
                        requests_today=requests_session,
                        status="running")

        if requests_session >= daily_cap:
            stopped_reason = "daily_cap_reached"
            print(f"\n[QUOTA SAFETY] Daily request cap of {daily_cap} reached (leaving safety margin under 1,000 RPD).")
            print("Cleanly stopping for today. All completed shards and vectors are safely persisted.")

    try:
        with SETTINGS.path("multilevel_corpus").open(encoding="utf-8") as corpus:
            for line in corpus:
                if not line.strip():
                    continue
                doc = json.loads(line)
                doc_id = doc["id"]

                target_modes = _target_modes(doc)
                fully_done = (doc_id in completed_embeddings and
                              all(doc_id in completed_upserts[m] for m in target_modes))
                if fully_done:
                    continue

                tok = estimate_tokens(doc.get("text", ""))
                if (current_tokens + tok > max_batch_tokens or len(current_batch) >= max_batch_docs) and current_batch:
                    process_batch(current_batch)
                    current_batch = []
                    current_tokens = 0
                    if stopped_reason == "daily_cap_reached":
                        break

                current_batch.append(doc)
                current_tokens += tok

            if current_batch and stopped_reason != "daily_cap_reached":
                process_batch(current_batch)

    except FreeTierQuotaExceeded as exc:
        stopped_reason = f"quota_exceeded: {exc}"
        print(f"\n[QUOTA STOPPED] Free-tier quota exceeded. Stopping cleanly: {exc}")
    except KeyboardInterrupt:
        stopped_reason = "interrupted_by_user"
        print("\n[INTERRUPTED] Ingestion halted by user. All progress is safely saved.")

    save_checkpoint(status_ck_file,
                    total_embedded=len(completed_embeddings),
                    total_basic=len(completed_upserts["basic"]),
                    total_multilevel=len(completed_upserts["multilevel"]),
                    requests_today=requests_session,
                    status=stopped_reason)

    return {
        "status": stopped_reason,
        "session_requests": requests_session,
        "total_embedded_docs": len(completed_embeddings),
        "total_upserted_basic": len(completed_upserts["basic"]),
        "total_upserted_multilevel": len(completed_upserts["multilevel"]),
        "newly_embedded_this_session": totals["embedded"],
        "newly_upserted_basic": totals["basic"],
        "newly_upserted_multilevel": totals["multilevel"]
    }
