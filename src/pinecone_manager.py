from __future__ import annotations

import re
import time

from src.config import SETTINGS
from src.usage import FreeTierQuotaExceeded, record_usage


def connect_pinecone():
    from pinecone import Pinecone, RetryConfig
    SETTINGS.require_free_ack("PINECONE_FREE_STARTER_ACK", "I_CONFIRM_STARTER_FREE")
    return Pinecone(api_key=SETTINGS.env("PINECONE_API_KEY"),
                    retry_config=RetryConfig(max_retries=0))


def call_pinecone(operation, function, *, items=None):
    try:
        result = function()
    except Exception as exc:
        message = str(exc).lower()
        quota = any(term in message for term in ("429", "quota", "rate limit", "resource exhausted", "limit exceeded", "plan limit"))
        log_pinecone(operation, items, status="quota_stopped" if quota else "error")
        if quota:
            raise FreeTierQuotaExceeded(f"Pinecone free-tier quota/resource limit during {operation}; stopped without plan change.") from None
        raise RuntimeError(f"Pinecone {operation} failed ({type(exc).__name__}); details omitted from logs.") from None
    log_pinecone(operation, items)
    return result


def index_names():
    names = {
        "basic": SETTINGS.env("PINECONE_INDEX_BASIC", required=False) or SETTINGS.raw["pinecone"]["indexes"]["basic"],
        "multilevel": SETTINGS.env("PINECONE_INDEX_MULTILEVEL", required=False) or SETTINGS.raw["pinecone"]["indexes"]["multilevel"],
    }
    if names["basic"] == names["multilevel"]:
        raise RuntimeError("Basic and multilevel indexes must have different names.")
    for name in names.values():
        if not re.fullmatch(r"[a-z0-9-]{1,45}", name):
            raise RuntimeError("Pinecone index names must be 1-45 lowercase letters, numbers, or hyphens.")
    return names


def _validate_index_config(desc, name):
    if int(desc.dimension) != int(SETTINGS.raw["embedding"]["dimension"]):
        raise RuntimeError(f"Index {name} dimension mismatch; refusing to delete/recreate it.")
    if getattr(desc, "metric", None) != SETTINGS.raw["pinecone"]["metric"]:
        raise RuntimeError(f"Index {name} metric mismatch; refusing to modify it.")
    serverless = getattr(getattr(desc, "spec", None), "serverless", None)
    if serverless is None:
        raise RuntimeError(f"Index {name} is not serverless; refusing to use a potentially incompatible plan/configuration.")
    cloud = getattr(serverless, "cloud", None)
    region = getattr(serverless, "region", None)
    if cloud != SETTINGS.raw["pinecone"]["cloud"] or region != SETTINGS.raw["pinecone"]["region"]:
        raise RuntimeError(f"Index {name} location differs from configured Starter location; refusing to modify it.")


def ensure_indexes():
    from pinecone import ServerlessSpec
    pc = connect_pinecone()
    existing = {item.name for item in call_pinecone("list_indexes", pc.list_indexes)}
    requested = set(index_names().values())
    if len(existing | requested) > 5:
        raise RuntimeError("Pinecone Starter allows up to five indexes; refusing to create any index to avoid a partial setup.")
    created = []
    for name in index_names().values():
        if name not in existing:
            call_pinecone("create_index", lambda: pc.create_index(name=name,
                            dimension=int(SETTINGS.raw["embedding"]["dimension"]),
                            metric=SETTINGS.raw["pinecone"]["metric"],
                            spec=ServerlessSpec(cloud=SETTINGS.raw["pinecone"]["cloud"],
                                                region=SETTINGS.raw["pinecone"]["region"])))
            created.append(name)
        desc = call_pinecone("describe_index", lambda: pc.describe_index(name))
        started = time.monotonic()
        while not bool(getattr(getattr(desc, "status", None), "ready", False)):
            if time.monotonic() - started > 90:
                raise RuntimeError(f"Pinecone index {name} did not become ready within 90 seconds.")
            time.sleep(2)
            desc = call_pinecone("describe_index", lambda: pc.describe_index(name))
        _validate_index_config(desc, name)
    return pc, created


def open_existing_indexes():
    pc = connect_pinecone()
    available = {item.name for item in call_pinecone("list_indexes", pc.list_indexes)}
    out = {}
    for mode, name in index_names().items():
        if name not in available:
            raise RuntimeError(f"Pinecone index '{name}' is not present. Run scripts/create_indexes.py first.")
        desc = call_pinecone("describe_index", lambda: pc.describe_index(name))
        _validate_index_config(desc, name)
        host = getattr(desc, "host", None)
        if not host:
            raise RuntimeError(f"Pinecone index {name} did not return a host; refusing to make an implicit lookup.")
        out[mode] = pc.index(host=host, grpc=True)
    return out


def open_existing_v2_index():
    """Open only the configured Multilevel v2 index; never create or alter indexes."""
    pc = connect_pinecone()
    name = SETTINGS.raw["pinecone"]["indexes"]["multilevel_v2"]
    available = {item.name for item in call_pinecone("list_indexes", pc.list_indexes)}
    if name not in available:
        raise RuntimeError(f"Pinecone index '{name}' is not present. Complete v2 ingestion first.")
    desc = call_pinecone("describe_index", lambda: pc.describe_index(name))
    _validate_index_config(desc, name)
    if not bool(getattr(getattr(desc, "status", None), "ready", False)):
        raise RuntimeError(f"Pinecone index '{name}' is not ready.")
    host = getattr(desc, "host", None)
    if not host:
        raise RuntimeError(f"Pinecone index '{name}' did not return a host.")
    return pc.index(host=host, grpc=True), name


def log_pinecone(operation: str, items: int | None = None, status="success"):
    record_usage(provider="pinecone_starter", model="pinecone-serverless", operation=operation,
                 items=items, status=status, note="Pinecone API request; database usage is separate from Gemini token counts")
