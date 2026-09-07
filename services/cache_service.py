"""Short-lived in-memory caching for successful structured extraction calls.

The cache intentionally stays process-local and TTL-bounded. It exists to avoid
duplicate upstream calls during bursts of identical retries, not to create any
durable store of document-derived KYC data.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from typing import Any

from pydantic import BaseModel

from config.runtime import (
    CURRENT_EXTRACTOR_VERSION,
    CURRENT_PIPELINE_VERSION,
    CURRENT_POSTPROCESS_VERSION,
    CURRENT_RESPONSE_SCHEMA_VERSION,
    CURRENT_RESULT_VERSION,
    EXTRACTION_CACHE_MAX_ENTRIES,
    EXTRACTION_CACHE_TTL_SECONDS,
)
from domain.logging_utils import log_event

extraction_result_cache: dict[str, dict[str, Any]] = {}


def estimate_payload_size(input_payload: Any) -> int:
    try:
        return len(json.dumps(input_payload, ensure_ascii=False))
    except Exception:
        return len(str(input_payload))


def purge_expired_extraction_cache() -> None:
    now = time.time()
    expired_keys = [
        key
        for key, entry in extraction_result_cache.items()
        if now - entry.get("created_at", 0.0) > EXTRACTION_CACHE_TTL_SECONDS
    ]
    for key in expired_keys:
        extraction_result_cache.pop(key, None)

    while len(extraction_result_cache) > EXTRACTION_CACHE_MAX_ENTRIES:
        oldest_key = min(
            extraction_result_cache,
            key=lambda cache_key: extraction_result_cache[cache_key].get("created_at", 0.0),
        )
        extraction_result_cache.pop(oldest_key, None)


def normalize_cache_payload(value: Any) -> Any:
    """Normalize prompt inputs before hashing while avoiding raw binary reuse.

    We hash cache keys from stable prompt material, but large image payloads are
    reduced to digests first so the in-memory fingerprinting step does not keep
    copying bulky base64 data around.
    """

    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key in sorted(value):
            nested = value[key]
            if key in {"image_url", "data_url"} and isinstance(nested, str):
                normalized[key] = hashlib.sha256(nested.encode("utf-8")).hexdigest()
            else:
                normalized[key] = normalize_cache_payload(nested)
        return normalized
    if isinstance(value, list):
        return [normalize_cache_payload(item) for item in value]
    return value


def build_extraction_cache_key(*, cache_scope: str, schema_name: str, input_payload: Any) -> str:
    normalized = normalize_cache_payload(input_payload)
    fingerprint = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    # A cache hit must never cross a semantic deployment boundary even when
    # the prompt input itself is byte-identical. These values also guard
    # deployments that override one version independently of the result label.
    runtime_fingerprint = ":".join(
        (
            CURRENT_RESULT_VERSION,
            CURRENT_EXTRACTOR_VERSION,
            CURRENT_RESPONSE_SCHEMA_VERSION,
            CURRENT_PIPELINE_VERSION,
            CURRENT_POSTPROCESS_VERSION,
        )
    )
    return hashlib.sha256(
        f"{runtime_fingerprint}:{cache_scope}:{schema_name}:{fingerprint}".encode("utf-8")
    ).hexdigest()


def get_cached_extraction_result(cache_key: str, schema: type[BaseModel]) -> BaseModel | None:
    purge_expired_extraction_cache()
    entry = extraction_result_cache.get(cache_key)
    if not entry:
        log_event(20, "Extraction cache miss", step="llm_cache", status="miss")
        return None
    try:
        payload = schema.model_validate(entry["payload"])
    except Exception:
        extraction_result_cache.pop(cache_key, None)
        log_event(20, "Extraction cache entry invalidated", step="llm_cache", status="invalid")
        return None
    log_event(20, "Extraction cache hit", step="llm_cache", status="hit")
    return payload


def store_cached_extraction_result(cache_key: str, payload: BaseModel) -> None:
    """Store one validated extraction result for brief retry/locality reuse."""

    purge_expired_extraction_cache()
    extraction_result_cache[cache_key] = {
        "created_at": time.time(),
        "payload": payload.model_dump(mode="json"),
    }
    log_event(20, "Extraction cache stored", step="llm_cache", status="stored")


def extract_base64_bytes_from_data_url(data_url: str) -> int:
    if not data_url.startswith("data:") or "," not in data_url:
        return len(data_url.encode("utf-8"))
    encoded = data_url.split(",", 1)[1]
    try:
        return len(base64.b64decode(encoded, validate=False))
    except Exception:
        return len(encoded.encode("utf-8"))
