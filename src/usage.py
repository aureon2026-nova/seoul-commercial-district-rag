from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

from src.config import SETTINGS

_USAGE_CONTEXT = ContextVar("usage_context", default=None)


@contextmanager
def usage_context(context_id: str):
    token = _USAGE_CONTEXT.set(context_id)
    try:
        yield
    finally:
        _USAGE_CONTEXT.reset(token)


def record_usage(*, provider: str, model: str, operation: str, request_count: int = 1,
                 input_tokens: int | None = None, output_tokens: int | None = None,
                 input_tokens_estimate: int | None = None, items: int | None = None,
                 status: str = "success", note: str | None = None) -> None:
    path = SETTINGS.path("usage_log")
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "context_id": _USAGE_CONTEXT.get(),
        "provider": provider, "model": model, "operation": operation,
        "request_count": request_count, "items": items,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "input_tokens_estimate": input_tokens_estimate, "status": status,
        "note": note,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class FreeTierQuotaExceeded(RuntimeError):
    """Raised when a provider reports quota exhaustion; no fallback is attempted."""
