"""Public response contracts for extraction jobs and registry verification."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from services.registry.schemas import RegistryCheckResult


class CorporateExtractionResultContract(BaseModel):
    """Typed corporate extension while preserving the wider extraction payload."""

    model_config = ConfigDict(extra="allow")

    registry_check: RegistryCheckResult | None = None


class ExtractionResultContract(BaseModel):
    """Polymorphic extraction result with explicit registry-check locations."""

    model_config = ConfigDict(extra="allow")

    document_result_type: Literal["corporate", "identity", "other", "mixed"] | None = None
    registry_check: RegistryCheckResult | None = None
    corporate_result: CorporateExtractionResultContract | None = None
    result_version: str | None = None
    extractor_version: str | None = None
    response_schema_version: str | None = None
    pipeline_version: str | None = None
    postprocess_version: str | None = None
    git_sha: str | None = None


class SafeJobError(BaseModel):
    """Allowlisted terminal job error returned by the existing sanitizer."""

    model_config = ConfigDict(extra="forbid")

    code: str | None = None
    message: str | None = None
    stage: str | None = None
    type: str | None = None
    details: str | None = None
    upstream_service: str | None = None
    request_id: str | None = None
    failure_category: str | None = None
    retryable: bool | None = None


class JobStatusResponse(BaseModel):
    """All active and terminal states serialized by ``serialize_job``."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    request_id: str
    status: Literal["queued", "processing", "completed", "failed", "timed_out", "interrupted"]
    created_at: str
    updated_at: str
    files: list[str]
    started_at: str | None = None
    completed_at: str | None = None
    failed_at: str | None = None
    retry_count: int = Field(ge=0)
    result_version: str | None = None
    extractor_version: str | None = None
    response_schema_version: str | None = None
    pipeline_version: str | None = None
    postprocess_version: str | None = None
    git_sha: str | None = None
    result: ExtractionResultContract | None = None
    error: SafeJobError | None = None
    last_error: SafeJobError | None = None
