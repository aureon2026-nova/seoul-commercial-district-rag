from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SETTINGS

STARTER_STORAGE_BYTES = 2_000_000_000
SAFE_BUDGET_BYTES = 1_800_000_000
DIMENSION = int(SETTINGS.raw["embedding"]["dimension"])
MODEL = "gemini-embedding-001"
RECORD_OVERHEAD_BYTES = 64


def _count_and_metadata_bytes(path: Path):
    count = 0
    metadata_bytes = 0
    if not path.exists():
        raise FileNotFoundError(f"Build corpus first: {path}")
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                metadata = {k: v for k, v in doc["metadata"].items() if v is not None}
                metadata.update({"content_sha256": "0" * 64, "embedding_model": MODEL,
                                 "embedding_dimension": DIMENSION})
                metadata_bytes += len(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                metadata_bytes += len(doc["id"].encode("utf-8")) + RECORD_OVERHEAD_BYTES
                count += 1
    return count, metadata_bytes


def check_capacity(raise_on_exceed=False):
    basic, basic_metadata = _count_and_metadata_bytes(SETTINGS.path("basic_corpus"))
    multi, multi_metadata = _count_and_metadata_bytes(SETTINGS.path("multilevel_corpus"))
    total_vectors = basic + multi
    vector_bytes = total_vectors * DIMENSION * 4
    metadata_allowance = basic_metadata + multi_metadata
    estimate = vector_bytes + metadata_allowance
    print(f"Basic corpus vectors: {basic:,}")
    print(f"Multilevel corpus vectors: {multi:,}")
    print(f"Both indexes vector bytes (float32): {vector_bytes:,} bytes")
    print(f"Serialized metadata + ID + 64-byte record allowance: {metadata_allowance:,} bytes")
    print(f"Estimated total: {estimate:,} / Starter published {STARTER_STORAGE_BYTES:,} bytes")
    print("This is a conservative local estimate; Pinecone console storage metrics are authoritative.")
    if estimate > SAFE_BUDGET_BYTES:
        msg = "Estimated storage exceeds the 1.8 GB safety budget; stopped before vector generation/upload. Reduce the corpus only after research-scope review."
        if raise_on_exceed:
            raise RuntimeError(msg)
        print("STOP: " + msg)
        return False
    if estimate > SAFE_BUDGET_BYTES * 0.9:
        print("WARNING: close to the safety budget; inspect actual Starter storage after a small verified upload.")
    return True


if __name__ == "__main__":
    check_capacity()
