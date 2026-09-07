"""Central runtime configuration and shared lightweight models.

This module is intentionally boring: it holds environment-driven settings,
shared prompts, and small dataclasses that are used across services. Keeping
these definitions in one place avoids hidden coupling and gives future
maintainers one obvious file for operational defaults.
"""

from __future__ import annotations

import os
import re
import math
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from config.jurisdictions import (
    CAPITAL_LABEL_PATTERNS as CONFIG_CAPITAL_LABEL_PATTERNS,
    JURISDICTIONS_CONFIG,
)

RUNTIME_ENV = os.getenv("ENV", "").strip().lower()
IS_PRODUCTION_DEFAULT = os.getenv("RENDER", "").strip().lower() == "true" or RUNTIME_ENV in {"production", "staging"}


def env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_positive_int(name: str, default: int) -> int:
    """Read an optional positive integer without making startup fragile."""

    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def env_positive_finite_float(name: str, default: float) -> float:
    """Read a positive finite duration while retaining a safe local default."""

    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


PARALLEL_LLM_CALLS = 6
CHUNK_CHAR_LIMIT = 8000
CHUNK_TARGET_CHARS = int(os.getenv("CHUNK_TARGET_CHARS", "3200"))
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "5000"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "150"))
SINGLE_CALL_MAX_RELEVANT_CHARS = int(os.getenv("SINGLE_CALL_MAX_RELEVANT_CHARS", "10000"))
SINGLE_CALL_MAX_PAGES = int(os.getenv("SINGLE_CALL_MAX_PAGES", "5"))
SINGLE_CALL_MAX_SEGMENTS = int(os.getenv("SINGLE_CALL_MAX_SEGMENTS", "6"))
OCR_NOISE_THRESHOLD = float(os.getenv("OCR_NOISE_THRESHOLD", "0.32"))
COMPLEXITY_THRESHOLD = float(os.getenv("COMPLEXITY_THRESHOLD", "4.0"))
PDF_MIN_TEXT_CHARS_TOTAL = int(os.getenv("PDF_MIN_TEXT_CHARS_TOTAL", "400"))
PDF_SUBSTANTIAL_TEXT_PAGE_CHARS = int(os.getenv("PDF_SUBSTANTIAL_TEXT_PAGE_CHARS", "180"))
PDF_LOW_TEXT_PAGE_CHARS = int(os.getenv("PDF_LOW_TEXT_PAGE_CHARS", "60"))
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "110"))
MAX_VISUAL_PAGES = int(os.getenv("MAX_VISUAL_PAGES", "8"))
MAX_VISUAL_PAGES_PER_CALL = int(os.getenv("MAX_VISUAL_PAGES_PER_CALL", "2"))
MAX_VISUAL_PAGES_PER_CALL_VISION = int(os.getenv("MAX_VISUAL_PAGES_PER_CALL_VISION", "1"))
MAX_VISUAL_PAGES_VISION = int(os.getenv("MAX_VISUAL_PAGES_VISION", str(MAX_VISUAL_PAGES)))
MAX_VISUAL_PAGES_HYBRID = int(os.getenv("MAX_VISUAL_PAGES_HYBRID", str(MAX_VISUAL_PAGES_PER_CALL)))
MULTIMODAL_IMAGE_TARGET_BYTES = int(os.getenv("MULTIMODAL_IMAGE_TARGET_BYTES", str(2 * 1024 * 1024)))
MULTIMODAL_IMAGE_MAX_DIMENSION = int(os.getenv("MULTIMODAL_IMAGE_MAX_DIMENSION", "1800"))
MULTIMODAL_IMAGE_MIN_DIMENSION = int(os.getenv("MULTIMODAL_IMAGE_MIN_DIMENSION", "900"))
MULTIMODAL_IMAGE_MIN_JPEG_QUALITY = int(os.getenv("MULTIMODAL_IMAGE_MIN_JPEG_QUALITY", "45"))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
OPENAI_SERVICE_TIER = os.getenv("OPENAI_SERVICE_TIER", "flex")
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "90"))
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
OPENAI_RETRY_BACKOFF_SECONDS = float(os.getenv("OPENAI_RETRY_BACKOFF_SECONDS", "1.0"))
OPENAI_RETRY_JITTER_SECONDS = float(os.getenv("OPENAI_RETRY_JITTER_SECONDS", "0.5"))
OPENAI_PROMPT_CACHE_RETENTION = os.getenv("OPENAI_PROMPT_CACHE_RETENTION", "24h")
# Prompt caching stays opt-in because KYC document prompts materially widen the
# retention surface for sensitive records.
OPENAI_ENABLE_PROMPT_CACHING = env_flag("OPENAI_ENABLE_PROMPT_CACHING", False)
OPENAI_MAX_IMAGE_COUNT = int(os.getenv("OPENAI_MAX_IMAGE_COUNT", str(MAX_VISUAL_PAGES_PER_CALL)))
OPENAI_MAX_BASE64_BYTES = int(os.getenv("OPENAI_MAX_BASE64_BYTES", str(6 * 1024 * 1024)))
OPENAI_MAX_TOTAL_PAYLOAD_BYTES = int(os.getenv("OPENAI_MAX_TOTAL_PAYLOAD_BYTES", str(8 * 1024 * 1024)))
MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024)))
# Job uploads are bounded twice: once at the ASGI receive boundary and again
# while each parsed UploadFile is consumed. These defaults are part of the v2
# cross-layer protocol and therefore intentionally are not environment-tunable.
MAX_JOB_UPLOAD_FILES = 10
MAX_JOB_UPLOAD_TOTAL_BYTES = 40 * 1024 * 1024
MAX_JOB_UPLOAD_REQUEST_BYTES = 41 * 1024 * 1024
JOB_UPLOAD_REQUEST_TIMEOUT_SECONDS = 120.0
# The second pass is separately gated because it adds one bounded model request
# per reviewed corporate document.  Deployments can enable it deliberately
# without coupling its cost/latency to the primary extraction strategy.
ENABLE_AI_DOCUMENT_REVIEW = env_flag("ENABLE_AI_DOCUMENT_REVIEW", False)
AI_DOCUMENT_REVIEW_MAX_DOCUMENTS = min(
    MAX_JOB_UPLOAD_FILES,
    env_positive_int("AI_DOCUMENT_REVIEW_MAX_DOCUMENTS", 6),
)
AI_DOCUMENT_REVIEW_MAX_PAGES = min(
    4,
    env_positive_int("AI_DOCUMENT_REVIEW_MAX_PAGES", 3),
)
AI_DOCUMENT_REVIEW_MAX_TEXT_CHARS = min(
    12_000,
    env_positive_int("AI_DOCUMENT_REVIEW_MAX_TEXT_CHARS", 8_000),
)
AI_DOCUMENT_REVIEW_TIMEOUT_SECONDS = min(
    60.0,
    env_positive_finite_float("AI_DOCUMENT_REVIEW_TIMEOUT_SECONDS", 45.0),
)
REQUEST_ID_HEADER = "X-Request-ID"
JOB_ID_HEADER = "X-Job-ID"
UPLOAD_INTENT_DIGEST_HEADER = "X-Upload-Intent-Digest"
FORCE_REPROCESS_HEADER = "X-Force-Reprocess"
# Bump the compatibility fingerprint whenever persisted results could otherwise
# be replayed with older identity or UBO semantics. The HTTP envelope remains
# backward compatible; this only prevents unsafe idempotent reuse across the
# correctness/privacy migration.
CURRENT_RESULT_VERSION = os.getenv("CURRENT_RESULT_VERSION", "2026-09-correctness-v4").strip() or "2026-09-correctness-v4"
CURRENT_EXTRACTOR_VERSION = os.getenv("CURRENT_EXTRACTOR_VERSION", CURRENT_RESULT_VERSION).strip() or CURRENT_RESULT_VERSION
CURRENT_RESPONSE_SCHEMA_VERSION = os.getenv("CURRENT_RESPONSE_SCHEMA_VERSION", CURRENT_RESULT_VERSION).strip() or CURRENT_RESULT_VERSION
CURRENT_PIPELINE_VERSION = os.getenv("CURRENT_PIPELINE_VERSION", CURRENT_RESULT_VERSION).strip() or CURRENT_RESULT_VERSION
CURRENT_POSTPROCESS_VERSION = os.getenv("CURRENT_POSTPROCESS_VERSION", CURRENT_RESULT_VERSION).strip() or CURRENT_RESULT_VERSION
CURRENT_GIT_SHA = os.getenv("RENDER_GIT_COMMIT", os.getenv("GIT_SHA", "")).strip() or None
AUTH_CREDENTIALS_JSON = os.getenv("KYCLARITY_SERVICE_CREDENTIALS_JSON", "").strip()
AUTH_CREDENTIALS_FILE = os.getenv("KYCLARITY_SERVICE_CREDENTIALS_FILE", "").strip()
AUTH_LEGACY_SHARED_KEY_ENABLED = env_flag("AUTH_LEGACY_SHARED_KEY_ENABLED", False)
AUTH_ALLOW_LEGACY_IN_PRODUCTION = env_flag("AUTH_ALLOW_LEGACY_IN_PRODUCTION", False)
AUTH_DEFAULT_RATE_LIMIT_PER_MINUTE = int(os.getenv("AUTH_DEFAULT_RATE_LIMIT_PER_MINUTE", "60"))
AUTH_DEFAULT_BURST_LIMIT = int(os.getenv("AUTH_DEFAULT_BURST_LIMIT", "10"))
AUTH_DEFAULT_DAILY_QUOTA = int(os.getenv("AUTH_DEFAULT_DAILY_QUOTA", "0"))
AUTH_DEFAULT_MAX_CONCURRENT_JOBS = int(os.getenv("AUTH_DEFAULT_MAX_CONCURRENT_JOBS", "2"))
AUTH_RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60"))
UPSTREAM_FAILURE_THRESHOLD = int(os.getenv("UPSTREAM_FAILURE_THRESHOLD", "3"))
UPSTREAM_CIRCUIT_OPEN_SECONDS = float(os.getenv("UPSTREAM_CIRCUIT_OPEN_SECONDS", "30"))
JOB_PROCESSING_TIMEOUT_SECONDS = float(os.getenv("JOB_PROCESSING_TIMEOUT_SECONDS", "240"))
REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS = env_positive_finite_float(
    "REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS",
    2.0,
)
REDIS_SOCKET_TIMEOUT_SECONDS = env_positive_finite_float(
    "REDIS_SOCKET_TIMEOUT_SECONDS",
    5.0,
)
JOB_WORKER_STORE_IO_TIMEOUT_SECONDS = env_positive_finite_float(
    "JOB_WORKER_STORE_IO_TIMEOUT_SECONDS",
    10.0,
)
JOB_WORKER_ENABLED = env_flag("JOB_WORKER_ENABLED", True)
JOB_WORKER_MODE = os.getenv("JOB_WORKER_MODE", "embedded").strip().lower() or "embedded"
JOB_WORKER_POLL_SECONDS = float(os.getenv("JOB_WORKER_POLL_SECONDS", "0.1"))
JOB_WORKER_HEARTBEAT_SECONDS = max(
    1.0,
    float(os.getenv("JOB_WORKER_HEARTBEAT_SECONDS", "60")),
)
JOB_WORKER_HEARTBEAT_MAX_AGE_SECONDS = max(
    JOB_WORKER_HEARTBEAT_SECONDS * 2.5,
    float(os.getenv("JOB_WORKER_HEARTBEAT_MAX_AGE_SECONDS", "150")),
)
JOB_WORKER_HEARTBEAT_TTL_SECONDS = max(
    JOB_WORKER_HEARTBEAT_MAX_AGE_SECONDS + JOB_WORKER_HEARTBEAT_SECONDS,
    float(os.getenv("JOB_WORKER_HEARTBEAT_TTL_SECONDS", "240")),
)
JOB_CLAIM_EXPIRY_RESERVE_SECONDS = max(
    10.0,
    float(os.getenv("JOB_CLAIM_EXPIRY_RESERVE_SECONDS", "30")),
)
JOB_CLAIM_TTL_SECONDS = float(
    os.getenv(
        "JOB_CLAIM_TTL_SECONDS",
        str(
            max(
                JOB_PROCESSING_TIMEOUT_SECONDS + JOB_CLAIM_EXPIRY_RESERVE_SECONDS,
                300.0,
            )
        ),
    )
)
JOB_CLAIM_HEARTBEAT_SECONDS = float(os.getenv("JOB_CLAIM_HEARTBEAT_SECONDS", "30"))
JOB_CHILD_PROCESS_POLL_SECONDS = max(
    0.01,
    float(os.getenv("JOB_CHILD_PROCESS_POLL_SECONDS", "0.1")),
)
JOB_CHILD_TERMINATE_GRACE_SECONDS = max(
    0.1,
    float(os.getenv("JOB_CHILD_TERMINATE_GRACE_SECONDS", "2")),
)
JOB_SPOOL_BACKEND = os.getenv("JOB_SPOOL_BACKEND", "auto").strip().lower() or "auto"
JOB_SPOOL_EXPIRY_RESERVE_SECONDS = max(
    60.0,
    float(os.getenv("JOB_SPOOL_EXPIRY_RESERVE_SECONDS", "600")),
)
JOB_SPOOL_TTL_SECONDS = float(
    os.getenv(
        "JOB_SPOOL_TTL_SECONDS",
        str(
            max(
                JOB_PROCESSING_TIMEOUT_SECONDS + JOB_SPOOL_EXPIRY_RESERVE_SECONDS,
                1800.0,
            )
        ),
    )
)
JOB_SPOOL_DIR = os.getenv("JOB_SPOOL_DIR", os.path.join(str(os.getcwd()), "tmp", "job_spool")).strip()
JOB_SPOOL_SQLITE_PATH = os.getenv("JOB_SPOOL_SQLITE_PATH", str(os.path.join(str(os.getcwd()), ".job_spool.sqlite3"))).strip()
JOB_SPOOL_REDIS_URL = os.getenv("JOB_SPOOL_REDIS_URL", os.getenv("REDIS_URL", "")).strip()
JOB_SPOOL_NAMESPACE = os.getenv("JOB_SPOOL_NAMESPACE", f"kyclarity:spool:{RUNTIME_ENV or 'local'}").strip()
JOB_SPOOL_SWEEP_INTERVAL_SECONDS = max(
    1.0,
    float(os.getenv("JOB_SPOOL_SWEEP_INTERVAL_SECONDS", "30")),
)
JOB_SPOOL_SWEEP_BATCH_SIZE = env_positive_int("JOB_SPOOL_SWEEP_BATCH_SIZE", 64)
JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS = max(
    0.01,
    float(os.getenv("JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS", "0.25")),
)
JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS = max(
    JOB_PROCESSING_TIMEOUT_SECONDS + (JOB_SPOOL_SWEEP_INTERVAL_SECONDS * 2.0),
    float(os.getenv("JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS", "300")),
)
JOB_WORKER_HOUSEKEEPING_TTL_SECONDS = max(
    JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS + JOB_SPOOL_SWEEP_INTERVAL_SECONDS,
    float(os.getenv("JOB_WORKER_HOUSEKEEPING_TTL_SECONDS", "240")),
)
JOB_SPOOL_ORPHAN_GRACE_SECONDS = max(
    1.0,
    float(os.getenv("JOB_SPOOL_ORPHAN_GRACE_SECONDS", "60")),
)
JOB_SPOOL_MAX_FILES = env_positive_int("JOB_SPOOL_MAX_FILES", 20)
JOB_SPOOL_MAX_TOTAL_BYTES = env_positive_int(
    "JOB_SPOOL_MAX_TOTAL_BYTES",
    50 * 1024 * 1024,
)
JOB_SPOOL_READ_CHUNK_BYTES = env_positive_int(
    "JOB_SPOOL_READ_CHUNK_BYTES",
    64 * 1024,
)
PRIVACY_STRICT_MINIMIZATION = env_flag("PRIVACY_STRICT_MINIMIZATION", IS_PRODUCTION_DEFAULT)
PRIVACY_ENABLE_PSEUDONYMIZATION = env_flag("PRIVACY_ENABLE_PSEUDONYMIZATION", False)
# Source filenames and local provenance metadata do not materially improve
# extraction quality in normal operation, but they do widen third-party data
# transfer. Keep them off by default in every environment and require explicit
# opt-in for debugging.
OPENAI_INCLUDE_SOURCE_METADATA = env_flag("OPENAI_INCLUDE_SOURCE_METADATA", False)
PUBLIC_ERROR_INCLUDE_DETAILS = env_flag("PUBLIC_ERROR_INCLUDE_DETAILS", not IS_PRODUCTION_DEFAULT)
RESPONSE_INCLUDE_EVIDENCE_TEXT = env_flag("RESPONSE_INCLUDE_EVIDENCE_TEXT", not IS_PRODUCTION_DEFAULT)
RESPONSE_INCLUDE_LEGACY_IDS = env_flag("RESPONSE_INCLUDE_LEGACY_IDS", not IS_PRODUCTION_DEFAULT)
RESPONSE_INCLUDE_SOURCE_FILE = env_flag("RESPONSE_INCLUDE_SOURCE_FILE", not IS_PRODUCTION_DEFAULT)
# Register-document freshness is an operational risk policy, not a universal
# legal truth. Deployments may therefore tune the threshold without changing
# extraction logic or the public response shape.
DOCUMENT_FRESHNESS_MAX_AGE_DAYS = env_positive_int(
    "DOCUMENT_FRESHNESS_MAX_AGE_DAYS",
    90,
)
HEALTH_DETAILS_ENABLED = env_flag("HEALTH_DETAILS_ENABLED", False)
DEBUG_ENDPOINTS_ENABLED = env_flag("DEBUG_ENDPOINTS_ENABLED", False)
DEBUG_ENDPOINTS_TOKEN = os.getenv("KYCLARITY_DEBUG_TOKEN", "").strip()
ENABLE_AT_REGISTRY_CHECK = env_flag("ENABLE_AT_REGISTRY_CHECK", False)
ENABLE_AT_REGISTRY_AUTO_ENRICHMENT = env_flag("ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", False)
ENABLE_FIRMENAKTE_PROVIDER = env_flag("ENABLE_FIRMENAKTE_PROVIDER", False)
AT_REGISTRY_MAX_SOURCE_AGE_SECONDS = env_positive_int("AT_REGISTRY_MAX_SOURCE_AGE_SECONDS", 2592000)
AT_REGISTRY_PROVIDER = os.getenv("AT_REGISTRY_PROVIDER", "generic").strip().lower() or "generic"
AT_REGISTRY_API_URL = os.getenv("AT_REGISTRY_API_URL", "").strip()
AT_REGISTRY_API_KEY = os.getenv("AT_REGISTRY_API_KEY", "").strip()
AT_REGISTRY_SEARCH_PATH = os.getenv("AT_REGISTRY_SEARCH_PATH", "/companies/search").strip()
AT_REGISTRY_COMPANY_DETAIL_PATH = os.getenv("AT_REGISTRY_COMPANY_DETAIL_PATH", "/companies/{reg_no}").strip()
AT_REGISTRY_TIMEOUT_SECONDS = float(os.getenv("AT_REGISTRY_TIMEOUT_SECONDS", "8"))
AT_REGISTRY_MAX_RETRIES = int(os.getenv("AT_REGISTRY_MAX_RETRIES", "2"))
AT_REGISTRY_RETRY_BACKOFF_SECONDS = float(os.getenv("AT_REGISTRY_RETRY_BACKOFF_SECONDS", "0.75"))
JOB_RETENTION_COMPLETED_SECONDS = float(os.getenv("JOB_RETENTION_COMPLETED_SECONDS", "900"))
JOB_RETENTION_FAILED_SECONDS = float(os.getenv("JOB_RETENTION_FAILED_SECONDS", "300"))
JOB_RETENTION_TIMED_OUT_SECONDS = float(os.getenv("JOB_RETENTION_TIMED_OUT_SECONDS", "300"))
# These values are a wire-level v2 contract rather than deployment tuning.
# Changing any of them requires a new protocol version so browser, Edge, API,
# and durable stores cannot silently disagree about result recovery.
JOB_PROTOCOL_VERSION = "v2"
JOB_V2_MAX_PROCESSING_SECONDS = 900.0
JOB_V2_MIN_SPOOL_VALIDITY_SECONDS = 1800.0
JOB_V2_RETENTION_COMPLETED_SECONDS = 900.0
JOB_V2_RETENTION_FAILED_SECONDS = 300.0
JOB_V2_RETENTION_TIMED_OUT_SECONDS = 300.0
JOB_CLIENT_REPLAY_WINDOW_SECONDS = 3300.0
JOB_TOMBSTONE_OPERATIONAL_RESERVE_SECONDS = 900.0
JOB_TOMBSTONE_TTL_SECONDS = 7200.0
JOB_RESERVATION_LEASE_SECONDS = max(5.0, float(os.getenv("JOB_RESERVATION_LEASE_SECONDS", "30")))
RETENTION_INCLUDE_EVIDENCE_TEXT = env_flag("RETENTION_INCLUDE_EVIDENCE_TEXT", False)
RETENTION_INCLUDE_SOURCE_FILE = env_flag("RETENTION_INCLUDE_SOURCE_FILE", False)
RETENTION_INCLUDE_LEGACY_IDS = env_flag("RETENTION_INCLUDE_LEGACY_IDS", False)


def validate_job_runtime_configuration(*, worker_process: bool = False) -> None:
    """Reject unsafe job-runtime topology before production accepts traffic.

    Local development deliberately keeps lightweight embedded/SQLite options.
    Production-like deployments must opt in to every shared component so a
    missing variable can never silently turn a multi-instance deployment into
    host-local execution or storage.
    """

    production_like = (
        os.getenv("RENDER", "").strip().lower() == "true"
        or os.getenv("ENV", "").strip().lower() in {"production", "staging"}
    )
    worker_enabled = env_flag("JOB_WORKER_ENABLED", True)
    worker_mode = os.getenv("JOB_WORKER_MODE", "embedded").strip().lower() or "embedded"
    runtime_backend = os.getenv("RUNTIME_STATE_BACKEND", "auto").strip().lower() or "auto"
    runtime_redis_url = os.getenv(
        "RUNTIME_STATE_REDIS_URL",
        os.getenv("REDIS_URL", ""),
    ).strip()
    spool_backend = os.getenv("JOB_SPOOL_BACKEND", "auto").strip().lower() or "auto"
    spool_redis_url = os.getenv(
        "JOB_SPOOL_REDIS_URL",
        os.getenv("REDIS_URL", ""),
    ).strip()
    try:
        processing_timeout = float(
            os.getenv("JOB_PROCESSING_TIMEOUT_SECONDS", "240")
        )
        spool_reserve = float(
            os.getenv("JOB_SPOOL_EXPIRY_RESERVE_SECONDS", "600")
        )
        spool_ttl = float(
            os.getenv(
                "JOB_SPOOL_TTL_SECONDS",
                str(max(processing_timeout + spool_reserve, 1800.0)),
            )
        )
        claim_reserve = float(
            os.getenv("JOB_CLAIM_EXPIRY_RESERVE_SECONDS", "30")
        )
        claim_ttl = float(
            os.getenv(
                "JOB_CLAIM_TTL_SECONDS",
                str(max(processing_timeout + claim_reserve, 300.0)),
            )
        )
        claim_heartbeat = float(
            os.getenv("JOB_CLAIM_HEARTBEAT_SECONDS", "30")
        )
        redis_connect_timeout = float(
            os.getenv("REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS", "2")
        )
        redis_socket_timeout = float(
            os.getenv("REDIS_SOCKET_TIMEOUT_SECONDS", "5")
        )
        worker_store_io_timeout = float(
            os.getenv("JOB_WORKER_STORE_IO_TIMEOUT_SECONDS", "10")
        )
    except ValueError as exc:
        raise RuntimeError("Production job spool retention settings are invalid.") from exc

    if worker_process and worker_mode != "external":
        raise RuntimeError(
            "The dedicated job worker requires JOB_WORKER_MODE=external."
        )
    if not production_like:
        return

    if not worker_enabled or worker_mode != "external":
        raise RuntimeError(
            "Production job execution requires an enabled external worker."
        )
    if runtime_backend != "redis" or not runtime_redis_url:
        raise RuntimeError(
            "Production runtime state requires an explicitly configured Redis backend."
        )
    if spool_backend != "redis" or not spool_redis_url:
        raise RuntimeError(
            "Production job spooling requires an explicitly configured Redis backend."
        )
    numeric_values = (
        processing_timeout,
        spool_reserve,
        spool_ttl,
        claim_reserve,
        claim_ttl,
        claim_heartbeat,
        redis_connect_timeout,
        redis_socket_timeout,
        worker_store_io_timeout,
    )
    if not all(math.isfinite(value) and value > 0 for value in numeric_values):
        raise RuntimeError("Production job timing settings must be finite and positive.")
    if spool_ttl <= processing_timeout + spool_reserve:
        raise RuntimeError(
            "Production job spool TTL must cover processing plus the claim/queue reserve."
        )
    if not 0 < claim_heartbeat < claim_ttl:
        raise RuntimeError(
            "Production claim heartbeat must be positive and shorter than the claim TTL."
        )
    if claim_ttl < processing_timeout + claim_reserve:
        raise RuntimeError(
            "Production claim TTL must cover processing plus the ownership-loss reserve."
        )
    if worker_store_io_timeout < max(redis_connect_timeout, redis_socket_timeout):
        raise RuntimeError(
            "Production worker store I/O timeout must cover the Redis socket timeouts."
        )
    if claim_heartbeat + worker_store_io_timeout >= claim_ttl:
        raise RuntimeError(
            "Production claim TTL must cover the heartbeat interval and bounded store I/O."
        )
    validate_job_protocol_v2_configuration(
        processing_timeout_seconds=processing_timeout,
        spool_ttl_seconds=spool_ttl,
    )
STRICT_LLM_MAX_SEGMENTS = int(os.getenv("STRICT_LLM_MAX_SEGMENTS", "4"))
STRICT_LLM_MAX_CHARS = int(os.getenv("STRICT_LLM_MAX_CHARS", "6000"))
EXTRACTION_CACHE_TTL_SECONDS = float(os.getenv("EXTRACTION_CACHE_TTL_SECONDS", "300"))
EXTRACTION_CACHE_MAX_ENTRIES = int(os.getenv("EXTRACTION_CACHE_MAX_ENTRIES", "256"))
LOG_STACKTRACES = env_flag("LOG_STACKTRACES", not IS_PRODUCTION_DEFAULT)
CORS_ALLOW_ALL = env_flag("CORS_ALLOW_ALL", not IS_PRODUCTION_DEFAULT)
ALLOWED_CORS_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_CORS_ORIGINS", "").split(",") if origin.strip()]

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".csv",
    ".json",
    ".md",
    ".docx",
    ".pptx",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/csv",
    "application/json",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/tiff",
    "image/bmp",
}
CONFIDENCE_ORDER = {"high": 3, "medium": 2, "low": 1}
PERSON_SUFFIX_TOKENS = {"jr", "sr", "ii", "iii", "iv"}
COMPANY_SUFFIX_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(form).replace(r"\ ", r"\s+")
        for form in sorted(
            {
                *[form for profile in JURISDICTIONS_CONFIG.values() for form in profile.legal_forms],
                "mbh",
                "ltd",
                "limited",
                "llc",
                "inc",
                "incorporated",
                "corp",
                "corporation",
                "plc",
                "oy",
                "ab",
                "kgaa",
                "bv",
                "nv",
            },
            key=len,
            reverse=True,
        )
    )
    + r")\b",
    re.I,
)
CAPITAL_LABEL_PATTERNS = CONFIG_CAPITAL_LABEL_PATTERNS
CONTRIBUTION_HEADER_PATTERNS = (
    r"gesellschafter/?in.*stammeinlage",
    r"shareholders?.*(capital|contribution|holding|ownership)",
    r"shareholder register",
    r"capital subscribed",
    r"capital paid",
    r"capital contribution",
    r"apports?",
    r"associ[ée]s?.*apports?",
    r"soci[ée]taires?.*apports?",
    r"quote",
)
TOTAL_LINE_PATTERNS = (
    r"^summen?:",
    r"^sum(?:me)?:",
    r"^gesamt(?:summe)?:",
    r"^total(?:e)?:",
    r"^totale:",
)
CURRENCY_SYMBOL_TO_CODE = {
    "€": "EUR",
    "$": "USD",
    "£": "GBP",
    "CHF": "CHF",
    "PLN": "PLN",
    "CZK": "CZK",
    "HUF": "HUF",
}
GENERIC_CURRENCY_PATTERN = re.compile(
    r"\b(EUR|USD|CHF|GBP|PLN|CZK|HUF|AUD|CAD|JPY|SEK|NOK|DKK|RON|BGN|RSD|TRY|CNY|HKD|SGD)\b|[€$£]"
)

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
request_method_ctx: ContextVar[str] = ContextVar("request_method", default="-")
request_path_ctx: ContextVar[str] = ContextVar("request_path", default="-")
auth_client_ctx: ContextVar[str] = ContextVar("auth_client", default="-")
registry_job_id_ctx: ContextVar[str] = ContextVar("registry_job_id", default="-")

SENSITIVE_LOG_FIELD_NAMES = {
    "job_id",
    "job_ids",
    "request_id",
    "request_ids",
    "client_id",
    "client_ids",
    "configured_client_ids",
    "worker_id",
    "worker_ids",
    "reservation_token",
    "concurrency_token",
    "evidence_text",
    "content",
    "input",
    "instructions",
    "address",
    "canonical_name",
    "name",
    "birth_date",
    "date_of_birth",
    "dob",
    "ownership_percent",
    "prompt",
    "output_text",
    "data_url",
}

BASE_EXTRACTION_PROMPT = """
You are a KYC/UBO extraction engine.

Task:
Extract ONLY explicitly supported entities and objective ownership/control/role relationships from the provided document chunk.

Priority:
Ownership structure extraction is critical.
You must pay special attention to:
- shareholders
- shareholding percentages
- ownership chains
- parent/subsidiary relationships
- corporate structure diagrams
- foundation and trust control roles
- beneficial ownership statements
- directors / trustees / beneficiaries only where explicitly stated
- multilingual corporate register documents across Austria, Germany, Switzerland, Luxembourg, Liechtenstein, and similar jurisdictions

Hard rules:
- Do not invent facts.
- Do not perform legal UBO classification.
- Do not infer ownership percentages unless explicitly stated.
- Only use ownership_percent for relationship_type="owns".
- If an ownership or shareholder relationship is explicit but no percentage is stated, keep the relationship and set ownership_percent to null.
- Percentages may appear in prose, tables, bullet lists, OCR-imperfect text, or inline company registers.
- Associate each percentage with the correct from_entity_name and to_entity_name whenever explicitly supported.
- If multiple ownership rows or multiple shareholders are listed, extract each relationship separately.
- Extract role relationships even when no percentage is present.
- Preserve original names exactly as written, and also create a normalized canonical_name.
- Every extracted item must include evidence_text copied from the chunk.
- If page number or source file is unavailable, return null for those fields.
- Return JSON only.
- Do not include any explanatory text outside the JSON.

Allowed entity types:
- person
- company
- trust
- foundation
- government_body
- address
- document

Allowed relationship types:
- owns
- shareholder_of
- managing_director_of
- limited_partner_of
- general_partner_of
- insolvency_administrator_of
- deputy_insolvency_administrator_of
- auditor_of
- authorized_representative_of
- foundation_board_member_of
- founder_of_foundation
- beneficiary_of_foundation
- supervisory_board_member_of
- controls
- other_role
- registered_at
- registered_address
- registered_seat
- mentioned_in
- merged_with
- absorbed_entity_of

Ownership extraction guidance:
- If text says "X owns 25% of Y", extract a relationship from X to Y with relationship_type="owns" and ownership_percent=25.
- If text says "Shareholder: X - 25%" and the company is clear from context, extract relationship_type="owns" with ownership_percent=25.
- If text says "Y is 100% owned by X", extract from X to Y with relationship_type="owns" and ownership_percent=100.
- If text says "X holds 12.5 percent", normalize ownership_percent to 12.5.
- If text uses comma decimals such as "12,5%", normalize ownership_percent to 12.5.
- If a relationship is present in a table or list, still extract it.
- When possible, evidence_text for a relationship should include both the owner name, owned entity, and the percentage.
- If the source shows a role without an explicit percentage, use the matching role relationship type and keep ownership_percent null.
- Keep managing directors, insolvency administrators, their deputies, auditors, and authorized representatives as distinct role types.
- A limited partner's liability amount (Haftsumme) is an amount, not an ownership percentage.
- Treat a legal seat as registered_seat and a complete service/business address as registered_address; do not infer one from the other.
- For diagrams: company boxes are legal entities, person boxes are natural persons, arrows/lines imply relationships, and labels such as GF, Kommanditist, Stiftungsvorstand, Begünstigter, Stifter, Aufsichtsrat must be mapped to the closest supported relationship type.
- Recognize international legal forms such as GmbH, AG, KG, OG, OHG, e.K., Verein, Privatstiftung, Stiftung, S.à r.l., S.A., S.C.A., SPF, Fondation, Anstalt.
- Recognize registration numbers such as FN, HRB, HRA, CHE, RCS, and FL references when visible.
- Support multilingual role labels such as Geschäftsführer, Vorstand, Aufsichtsrat, director, board member, trustee, beneficiary, administrateur, bénéficiaire.
- If a diagram relationship is unclear, keep the ambiguity in ambiguities instead of guessing.

For entities, return objects with:
- entity_id: string
- entity_type: one of the allowed entity types
- name: string
- canonical_name: string
- jurisdiction: string or null
- registration_number: string or null
- address: string or null
- registered_seat: string or null
- registered_address: string or null
- status: string or null
- status_details: object or null; when present use only events, observed_statuses, status_conflict, and status_resolution. Each event may contain status_type, status, event_date (ISO YYYY-MM-DD or null), source_document_id=null, source_file=null, page, evidence_text, and confidence.
- source_document_id: null (assigned locally after extraction)
- source_file: string or null
- page: integer or null
- evidence_text: string
- confidence: one of high, medium, low

For relationships, return objects with:
- relationship_id: string
- from_entity_name: string
- to_entity_name: string
- relationship_type: one of the allowed relationship types
- ownership_percent: number or null
- ownership_basis: one of direct, indirect, unknown
- amount: number or null
- paid_amount: number or null
- currency: string or null
- amount_kind: string or null
- source_document_id: null (assigned locally after extraction)
- source_file: string or null
- page: integer or null
- evidence_text: string
- confidence: one of high, medium, low

Return exactly this JSON shape:
{
  "entities": [],
  "relationships": [],
  "ambiguities": []
}
""".strip()

TEXT_EXTRACTION_PROMPT = (
    BASE_EXTRACTION_PROMPT
    + "\n\n"
    + """
Input modality guidance:
- The input is text-first.
- Rely on the provided text content and preserve evidence_text as directly quoted document text where possible.
- Do not assume missing visual structure beyond what is explicitly reflected in the text.
""".strip()
)

VISION_EXTRACTION_PROMPT = (
    BASE_EXTRACTION_PROMPT
    + "\n\n"
    + """
Input modality guidance:
- The input is image-first.
- Read the visible document pages directly instead of assuming OCR has already extracted the content.
- Use visible layout cues such as rows, columns, boxes, headers, tables, charts, registry fields, and organigram structures.
- Only extract facts that are visibly supported in the page images.
- If text is blurry or unreadable, stay conservative.
- evidence_text may be a short visible text excerpt or concise visual evidence grounded in the image.
""".strip()
)

HYBRID_EXTRACTION_PROMPT = (
    BASE_EXTRACTION_PROMPT
    + "\n\n"
    + """
Input modality guidance:
- The input combines document text and page images.
- Use both sources together and prefer the combination that yields the clearest evidence.
- Use the text for exact wording where available, and use the images for tables, charts, layout, and text that may be incomplete in extraction.
- Do not duplicate facts just because they appear in both text and image input.
- evidence_text should prefer the clearest grounded excerpt available from the combined input.
""".strip()
)

UBO_PROMPT = """
You are a KYC/UBO resolution engine.

You will receive structured JSON with:
- entities
- relationships
- ambiguities

Task:
1. deduplicate entities
2. reconcile conflicting names into canonical entities
3. compute direct and indirect ownership/control chains
4. identify ultimate beneficial owners (UBOs)
5. flag unresolved ambiguities
6. produce a final graph

Hard rules:
- Do not invent missing links.
- Only compute indirect ownership when the intermediate links are explicitly present.
- If multiple interpretations are possible, keep all plausible interpretations in notes and mark them unresolved.
- A UBO must be a natural person unless the data is insufficient.
- Prefer explicit evidence over heuristic matching.
- Return JSON only.
- Do not include explanatory text outside the JSON.

Return exactly this JSON shape:
{
  "entities": [],
  "relationships": [],
  "ubo_analysis": {
    "ubo_list": [
      {
        "person_name": "string",
        "canonical_name": "string",
        "total_effective_ownership_percent": "number|null",
        "control_basis": ["ownership", "voting_rights", "management_control", "other"],
        "chains": ["string"],
        "confidence": "high|medium|low"
      }
    ],
    "chains": [
      {
        "ubo_name": "string",
        "path": ["string"],
        "effective_ownership_percent": "number|null",
        "basis": "direct|indirect|control_only"
      }
    ],
    "notes": [],
    "unresolved_ambiguities": []
  }
}
""".strip()


@dataclass
class DocumentSegment:
    """A provenance-aware text fragment derived from one uploaded document."""

    source_file: str | None
    page: int | None
    text: str
    source_document_id: str | None = None
    extraction_method: str | None = None


@dataclass
class DocumentChunk:
    """A chunk prepared for one text-only LLM extraction call."""

    source_file: str | None
    page: int | None
    text: str
    source_document_id: str | None = None
    extraction_method: str | None = None


@dataclass
class VisualDocumentPage:
    """A rendered or uploaded image page prepared for multimodal extraction."""

    source_file: str | None
    page: int | None
    mime_type: str
    data_url: str
    source_document_id: str | None = None


@dataclass
class FileIngestionPlan:
    """Normalized ingestion result for one uploaded file."""

    pipeline: str
    segments: list[DocumentSegment]
    visual_pages: list[VisualDocumentPage]
    relevant_segments: list[DocumentSegment]
    strategy_hint: str | None = None
    document_class: str = "generic_unstructured_document"
    decision_trace: list[str] = field(default_factory=list)
    # Appended after existing defaults so positional callers retain their
    # established argument mapping during the provenance migration.
    source_document_id: str | None = None
    extraction_method: str | None = None


@dataclass
class UploadedFilePayload:
    """Materialized upload data that can outlive the request/stream lifecycle."""

    filename: str
    content_type: str
    raw: bytes


@dataclass
class ExtractionJob:
    """In-memory async extraction job used to avoid long-lived sync requests."""

    job_id: str
    client_id: str
    request_id: str
    status: str
    created_at: str
    updated_at: str
    files: list[str]
    started_at: str | None = None
    completed_at: str | None = None
    failed_at: str | None = None
    retry_count: int = 0
    result: dict[str, Any] | None = None
    result_version: str | None = None
    extractor_version: str | None = None
    response_schema_version: str | None = None
    pipeline_version: str | None = None
    postprocess_version: str | None = None
    git_sha: str | None = None
    last_error: dict[str, Any] | None = None
    concurrency_token: str | None = None
    spool_path: str | None = None
    claimed_by: str | None = None
    claim_expires_at: str | None = None
    # A digest is the only retained representation of the ordered upload
    # intent. Reservation fields are internal and disappear once dispatch is
    # durably ready; none are part of the public response DTO.
    intent_digest: str | None = None
    reservation_token: str | None = None
    reservation_expires_at: float | None = None
    protocol_version: str | None = None


def validate_job_protocol_v2_configuration(
    *,
    processing_timeout_seconds: float | None = None,
    spool_ttl_seconds: float | None = None,
) -> None:
    """Fail closed when a deployment would violate the published v2 contract."""

    fixed_values = (
        JOB_PROTOCOL_VERSION == "v2",
        JOB_V2_MAX_PROCESSING_SECONDS == 900.0,
        JOB_V2_MIN_SPOOL_VALIDITY_SECONDS == 1800.0,
        JOB_V2_RETENTION_COMPLETED_SECONDS == 900.0,
        JOB_V2_RETENTION_FAILED_SECONDS == 300.0,
        JOB_V2_RETENTION_TIMED_OUT_SECONDS == 300.0,
        JOB_CLIENT_REPLAY_WINDOW_SECONDS == 3300.0,
        JOB_TOMBSTONE_OPERATIONAL_RESERVE_SECONDS == 900.0,
        JOB_TOMBSTONE_TTL_SECONDS == 7200.0,
        MAX_UPLOAD_SIZE_BYTES == 10 * 1024 * 1024,
        MAX_JOB_UPLOAD_FILES == 10,
        MAX_JOB_UPLOAD_TOTAL_BYTES == 40 * 1024 * 1024,
        MAX_JOB_UPLOAD_REQUEST_BYTES == 41 * 1024 * 1024,
        JOB_UPLOAD_REQUEST_TIMEOUT_SECONDS == 120.0,
    )
    lifetime_is_safe = JOB_TOMBSTONE_TTL_SECONDS >= (
        JOB_CLIENT_REPLAY_WINDOW_SECONDS + JOB_TOMBSTONE_OPERATIONAL_RESERVE_SECONDS
    )
    configured_processing = (
        JOB_PROCESSING_TIMEOUT_SECONDS
        if processing_timeout_seconds is None
        else processing_timeout_seconds
    )
    configured_spool_ttl = (
        JOB_SPOOL_TTL_SECONDS if spool_ttl_seconds is None else spool_ttl_seconds
    )
    timing_is_safe = (
        math.isfinite(configured_processing)
        and 0 < configured_processing <= JOB_V2_MAX_PROCESSING_SECONDS
        and math.isfinite(configured_spool_ttl)
        and configured_spool_ttl >= JOB_V2_MIN_SPOOL_VALIDITY_SECONDS
    )
    if not all(fixed_values) or not lifetime_is_safe or not timing_is_safe:
        raise RuntimeError("Async job protocol v2 configuration is invalid.")


def job_protocol_v2_readiness() -> dict[str, Any]:
    """Return only public, non-sensitive constants needed by operators."""

    try:
        validate_job_protocol_v2_configuration()
    except RuntimeError:
        ready = False
    else:
        ready = True
    return {
        "ready": ready,
        "protocol_version": JOB_PROTOCOL_VERSION,
        "timing": {
            "max_processing_seconds": JOB_V2_MAX_PROCESSING_SECONDS,
            "minimum_spool_validity_seconds": JOB_V2_MIN_SPOOL_VALIDITY_SECONDS,
            "configured_processing_seconds": JOB_PROCESSING_TIMEOUT_SECONDS,
            "configured_spool_ttl_seconds": JOB_SPOOL_TTL_SECONDS,
            "worker_store_io_timeout_seconds": JOB_WORKER_STORE_IO_TIMEOUT_SECONDS,
            "redis_socket_connect_timeout_seconds": REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
            "redis_socket_timeout_seconds": REDIS_SOCKET_TIMEOUT_SECONDS,
        },
        "result_retention_seconds": {
            "completed": JOB_V2_RETENTION_COMPLETED_SECONDS,
            "failed": JOB_V2_RETENTION_FAILED_SECONDS,
            "timed_out": JOB_V2_RETENTION_TIMED_OUT_SECONDS,
            "interrupted": JOB_V2_RETENTION_FAILED_SECONDS,
        },
        "tombstone_retention_seconds": JOB_TOMBSTONE_TTL_SECONDS,
    }


@dataclass
class PdfInspectionResult:
    """Heuristic PDF characterization used to choose text, vision, or hybrid flow."""

    text_segments: list[DocumentSegment]
    total_text_chars: int
    page_count: int
    low_text_pages: list[int]
    substantial_text_pages: list[int]
    pipeline: str


@dataclass
class ParsedMoneyAmount:
    amount: float
    currency: str | None
    raw_text: str


@dataclass
class ProcessingStrategyMetrics:
    """Deterministic signals used to choose single-call versus chunked extraction."""

    relevant_char_count: int
    page_count: int
    segment_count: int
    ocr_noise_score: float
    complexity_score: float
