from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import SETTINGS
from src.usage import FreeTierQuotaExceeded, record_usage


def _is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(s in text for s in ("429", "resource_exhausted", "quota", "rate limit"))


def _rough_token_estimate(texts: list[str]) -> int:
    # Coarse Korean/Latin mixed-text heuristic only; provider usage metadata is preferred.
    return (sum(len(t) for t in texts) + 1) // 2


def estimate_tokens(text: str) -> int:
    """Conservative token estimator for mixed Korean/numeric/alphanumeric text.
    Used to construct adaptive batches that stay safely below the 30,000 TPM limit.
    """
    return max(1, int(len(text) * 0.85) + 4)


class GeminiEmbedder:
    def __init__(self):
        from google import genai
        from google.genai import types
        SETTINGS.require_gemini_provider()
        SETTINGS.require_free_ack("GEMINI_FREE_TIER_ACK", "I_CONFIRM_AI_STUDIO_FREE")
        self.model = SETTINGS.model("EMBEDDING_MODEL", "embedding", "model")
        self.dimension = int(SETTINGS.raw["embedding"]["dimension"])
        self.client = genai.Client(
            api_key=SETTINGS.env("LLM_API_KEY"),
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self.types = types

    def embed_query(self, text: str) -> np.ndarray:
        path = cache_dir() / "query_vectors.npz"
        query_id = hashlib.sha256(f"{self.model}|{self.dimension}|{text}".encode("utf-8")).hexdigest()
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                ids = cache["ids"].astype(str).tolist()
                for i, cached_id in enumerate(ids):
                    if cached_id == query_id:
                        return cache["vectors"][i].astype(np.float32)
                old_ids = ids
                old_vectors = cache["vectors"].astype(np.float32)
        else:
            old_ids, old_vectors = [], np.empty((0, self.dimension), dtype=np.float32)
        vector = self.embed([text], SETTINGS.raw["embedding"]["task_query"])[0]
        vector /= max(float(np.linalg.norm(vector)), 1e-12)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, ids=np.asarray(old_ids + [query_id], dtype="U64"),
                            vectors=np.vstack([old_vectors, vector]))
        temp.replace(path)
        return vector

    def embed(self, texts: list[str], task_type: str) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        try:
            response = self.client.models.embed_content(
                model=self.model,
                contents=texts,
                config=self.types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.dimension
                ),
            )
        except Exception as exc:
            record_usage(provider="google_ai_studio", model=self.model, operation="embedding",
                         items=len(texts), status="quota_stopped" if _is_quota_error(exc) else "error",
                         input_tokens_estimate=_rough_token_estimate(texts), note=type(exc).__name__)
            if _is_quota_error(exc):
                raise FreeTierQuotaExceeded("Gemini free-tier embedding quota/rate limit reached. Stopped without fallback.") from None
            raise RuntimeError(f"Gemini embedding failed ({type(exc).__name__}); details omitted from logs.") from None
        vectors = np.asarray([e.values for e in response.embeddings], dtype=np.float32)
        if vectors.shape != (len(texts), self.dimension):
            raise ValueError(f"Unexpected embedding shape: {vectors.shape}")
        usage = getattr(response, "usage_metadata", None)
        token_count = getattr(usage, "total_token_count", None) if usage else None
        if token_count is None and usage:
            token_count = getattr(usage, "prompt_token_count", None)
        record_usage(provider="google_ai_studio", model=self.model, operation="embedding",
                     items=len(texts), input_tokens=token_count,
                     input_tokens_estimate=_rough_token_estimate(texts),
                     note="provider token count where returned; otherwise rough character-based estimate")
        return vectors


def text_fingerprint(text: str, model: str, dimension: int) -> str:
    return hashlib.sha256(f"{model}|{dimension}|{text}".encode("utf-8")).hexdigest()


def cache_dir() -> Path:
    path = SETTINGS.path("embedding_cache")
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_cached_fingerprints() -> dict[str, str]:
    found = {}
    for path in cache_dir().glob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            if "fingerprints" in archive.files:
                found.update(dict(zip(archive["ids"].astype(str).tolist(), archive["fingerprints"].astype(str).tolist())))
    return found


def save_cache_shard(batch_number: int, ids: list[str], fingerprints: list[str], vectors: np.ndarray):
    path = cache_dir() / f"shard-{batch_number:07d}.npz"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite embedding cache shard: {path.name}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=np.asarray(ids, dtype="U80"),
                        fingerprints=np.asarray(fingerprints, dtype="U64"),
                        vectors=np.asarray(vectors, dtype=np.float32))
    tmp.replace(path)
    with (cache_dir() / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"shard": path.name, "items": len(ids), "dimension": vectors.shape[1]}, ensure_ascii=False) + "\n")


def iter_cache_shards():
    for path in sorted(cache_dir().glob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            fingerprints = archive["fingerprints"].astype(str).tolist() if "fingerprints" in archive.files else []
            yield path.name, archive["ids"].astype(str).tolist(), fingerprints, archive["vectors"].astype(np.float32)
