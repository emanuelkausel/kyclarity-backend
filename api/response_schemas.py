"""Public response contracts for extraction jobs and registry verification."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from domain.logging_utils import project_public_error
from services.registry.schemas import RegistryCheckResult


class _PublicContractModel(BaseModel):
    """Closed public DTO with mapping-style reads for legacy validators."""

    model_config = ConfigDict(extra="forbid")

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


_PRIMARY_PROVENANCE_FIELDS = (
    "source_document_id",
    "source_file",
    "page",
    "evidence_text",
    "extraction_method",
)


def _deduplicate_public_references_on_input(value: Any) -> Any:
    """Collapse identical public assertions before nested DTO validation.

    Bounding evidence and reducing source paths to basenames can make two
    internal references identical.  Deduplication is representation-only: it
    uses the complete five-field assertion key and never combines fields from
    different references.
    """

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python", by_alias=True)
    if not isinstance(value, dict) or not isinstance(value.get("evidence_references"), list):
        return value
    deduplicated: list[Any] = []
    seen: set[tuple[Any, ...]] = set()
    for reference in value["evidence_references"]:
        if isinstance(reference, BaseModel):
            reference = reference.model_dump(mode="python", by_alias=True)
        if not isinstance(reference, dict):
            deduplicated.append(reference)
            continue
        key = tuple(reference.get(field_name) for field_name in _PRIMARY_PROVENANCE_FIELDS)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(reference)
    return {**value, "evidence_references": deduplicated}


class ExtractionEvidenceReferenceContract(_PublicContractModel):
    source_document_id: str
    source_file: str
    page: int = Field(ge=1)
    evidence_text: str
    extraction_method: str
    provenance_type: str | None = None


class ExtractionStatusEventContract(_PublicContractModel):
    status_type: str | None = None
    status: str | None = None
    event_date: str | None = None
    source_document_id: str | None = None
    source_file: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str | None = None
    extraction_method: str | None = None
    evidence_references: list[ExtractionEvidenceReferenceContract] = Field(default_factory=list)
    confidence: str | None = None

    @model_validator(mode="before")
    @classmethod
    def deduplicate_evidence_references(cls, value: Any) -> Any:
        return _deduplicate_public_references_on_input(value)


class ExtractionStatusDetailsContract(_PublicContractModel):
    events: list[ExtractionStatusEventContract] = Field(default_factory=list)
    observed_statuses: list[str] = Field(default_factory=list)
    status_conflict: bool = False
    status_resolution: str | None = None


class ExtractionConfidenceDimensionsContract(_PublicContractModel):
    overall_confidence: str | None = None
    factual_confidence: str | None = None
    entity_factual_confidence: str | None = None
    relationship_factual_confidence: str | None = None
    structural_relationship_factual_confidence: str | None = None
    ubo_factual_confidence: str | None = None
    target_resolution_confidence: str | None = None
    target_entity_factual_confidence: str | None = None
    relationship_endpoint_resolution_confidence: str | None = None
    endpoint_resolution_confidence: str | None = None
    person_endpoint_resolution_confidence: str | None = None


class ExtractionQualityContract(_PublicContractModel):
    confidence: str | None = None
    degraded_mode: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    evidence_strength: str | None = None
    evidence_coverage: str | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)
    confidence_dimensions: ExtractionConfidenceDimensionsContract = Field(
        default_factory=ExtractionConfidenceDimensionsContract
    )
    failure_categories: list[str] = Field(default_factory=list)
    scope: str | None = None


class ExtractionEntityContract(_PublicContractModel):
    id: str | None = None
    type: str | None = None
    name: str | None = None
    display_name: str | None = None
    canonical_name: str | None = None
    jurisdiction: str | None = None
    registration_number: str | None = None
    address: str | None = None
    registered_seat: str | None = None
    registered_address: str | None = None
    status: str | None = None
    status_details: ExtractionStatusDetailsContract | None = None
    source_document_id: str | None = None
    source_file: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str | None = None
    extraction_method: str | None = None
    evidence_references: list[ExtractionEvidenceReferenceContract] = Field(default_factory=list)
    confidence: str | None = None
    confidence_dimensions: ExtractionConfidenceDimensionsContract | None = None
    provenance: str | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)
    legacy_id: str | None = None
    scope: str | None = None

    @model_validator(mode="before")
    @classmethod
    def deduplicate_evidence_references(cls, value: Any) -> Any:
        return _deduplicate_public_references_on_input(value)


class ExtractionRelationshipContract(_PublicContractModel):
    id: str | None = None
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    from_entity_id: str | None = None
    to_entity_id: str | None = None
    type: str | None = None
    ownership_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    ownership_basis: str | None = None
    amount: float | None = Field(default=None, ge=0.0)
    paid_amount: float | None = Field(default=None, ge=0.0)
    currency: str | None = None
    amount_kind: str | None = None
    source_document_id: str | None = None
    source_file: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str | None = None
    extraction_method: str | None = None
    evidence_references: list[ExtractionEvidenceReferenceContract] = Field(default_factory=list)
    confidence: str | None = None
    resolution_status: str | None = None
    resolution_confidence: str | None = None
    confidence_dimensions: ExtractionConfidenceDimensionsContract | None = None
    is_structural: bool | None = None
    category: str | None = None
    provenance: str | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)
    legacy_id: str | None = None
    scope: str | None = None

    @model_validator(mode="before")
    @classmethod
    def deduplicate_evidence_references(cls, value: Any) -> Any:
        return _deduplicate_public_references_on_input(value)

    model_config = ConfigDict(extra="forbid", populate_by_name=True, serialize_by_alias=True)


class ExtractionTargetCandidateContract(_PublicContractModel):
    entity_id: str | None = None
    target_entity_id: str | None = None
    target_scope_id: str | None = None
    source_document_ids: list[str] = Field(default_factory=list)
    name: str | None = None
    registration_number: str | None = None
    confidence: str | None = None


class ExtractionGraphContract(_PublicContractModel):
    target_entity_id: str | None = None
    target_resolution_status: str | None = None
    graph_type: str | None = None
    entity_resolution_confidence: str | None = None
    relationship_resolution_confidence: str | None = None
    target_candidates: list[ExtractionTargetCandidateContract] = Field(default_factory=list)
    global_graph_status: str | None = None
    connected_subgraph_only: bool = False
    confidence_dimensions: ExtractionConfidenceDimensionsContract = Field(
        default_factory=ExtractionConfidenceDimensionsContract
    )


class ExtractionUBOItemContract(_PublicContractModel):
    person_name: str | None = None
    canonical_name: str | None = None
    total_effective_ownership_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    control_basis: list[str] = Field(default_factory=list)
    chains: list[str] = Field(default_factory=list)
    is_fallback_ubo: bool = False
    confidence: str | None = None
    ubo_entity_id: str | None = None
    confidence_dimensions: ExtractionConfidenceDimensionsContract | None = None


class ExtractionUBOChainContract(_PublicContractModel):
    ubo_name: str | None = None
    path: list[str] = Field(default_factory=list)
    effective_ownership_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    basis: str | None = None


class ExtractionAmbiguityDetailContract(_PublicContractModel):
    code: str
    message: str


class ExtractionUBOAnalysisContract(_PublicContractModel):
    target_entity: str | None = None
    target_entity_id: str | None = None
    methodology_version: str | None = None
    ubo_list: list[ExtractionUBOItemContract] = Field(default_factory=list)
    ownership_ubos: list[ExtractionUBOItemContract] = Field(default_factory=list)
    foundation_ubos: list[ExtractionUBOItemContract] = Field(default_factory=list)
    control_ubos: list[ExtractionUBOItemContract] = Field(default_factory=list)
    fallback_ubos: list[ExtractionUBOItemContract] = Field(default_factory=list)
    chains: list[ExtractionUBOChainContract] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    unresolved_ambiguities: list[str] = Field(default_factory=list)
    ambiguous_entities: list[str] = Field(default_factory=list)
    ambiguous_edges: list[str] = Field(default_factory=list)
    unresolved_percentages: list[str] = Field(default_factory=list)
    unresolved_directions: list[str] = Field(default_factory=list)
    unsupported_regions: list[str] = Field(default_factory=list)
    weak_evidence_flags: list[str] = Field(default_factory=list)
    ambiguity_details: list[ExtractionAmbiguityDetailContract] = Field(default_factory=list)


class ExtractionProcessingErrorContract(_PublicContractModel):
    """Closed processing error projection used at every public result depth."""

    code: str | None = None
    message: str | None = None
    stage: str | None = None
    type: str | None = None
    upstream_service: str | None = None
    request_id: str | None = None
    failure_category: str | None = None
    retryable: bool | None = None
    upstream_status_code: int | None = None
    model: str | None = None
    retry_attempt: int | None = Field(default=None, ge=0)
    execution_mode: str | None = None
    timeout_profile: str | None = None
    source_document_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def project_untrusted_error(cls, value: Any) -> Any:
        """Drop historical free text before normal Pydantic validation.

        Result DTOs can be rebuilt from old persisted jobs.  Treat those error
        dictionaries as untrusted input too: the common projector admits only
        reviewed codes/messages and bounded scalar metadata.  The generated
        document scope is retained only when it is itself a plain safe token.
        """

        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        if not isinstance(value, dict):
            return value
        projected = project_public_error(value)
        source_document_id = value.get("source_document_id")
        if isinstance(source_document_id, str) and re.fullmatch(
            r"(?:document|doc)[_.:\-][A-Za-z0-9_.:\-]{1,151}",
            source_document_id,
        ):
            projected["source_document_id"] = source_document_id
        return projected


class ExtractionDegradedContract(_PublicContractModel):
    upstream_failure: bool = False
    content_failure: bool = False
    minimization_starvation: bool = False
    preprocessing_failure: bool = False
    failure_categories: list[str] = Field(default_factory=list)


class ExtractionPagesByClassContract(_PublicContractModel):
    corporate: int = Field(default=0, ge=0)
    identity: int = Field(default=0, ge=0)
    other: int = Field(default=0, ge=0)


class ExtractionRoutingContract(_PublicContractModel):
    pipelines_executed: list[Literal["corporate", "identity", "other"]] = Field(
        default_factory=list
    )
    pages_by_class: ExtractionPagesByClassContract = Field(default_factory=ExtractionPagesByClassContract)


class IdentityHolderContract(_PublicContractModel):
    id: str | None = None
    name: str | None = None
    canonical_name: str | None = None
    jurisdiction: str | None = None
    birth_date: str | None = None
    page: int | None = Field(default=None, ge=1)
    confidence_dimensions: ExtractionConfidenceDimensionsContract | None = None


class IdentityDocumentContract(_PublicContractModel):
    id: str | None = None
    name: str | None = None
    document_number: str | None = None
    jurisdiction: str | None = None
    issuing_authority: str | None = None
    page: int | None = Field(default=None, ge=1)
    confidence_dimensions: ExtractionConfidenceDimensionsContract | None = None


class IdentityExtractionResultContract(_PublicContractModel):
    holders: list[IdentityHolderContract] = Field(default_factory=list)
    documents: list[IdentityDocumentContract] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    graph: ExtractionGraphContract | None = None
    quality: ExtractionQualityContract | None = None
    confidence: str | None = None
    degraded_mode: bool | None = None
    evidence_strength: str | None = None
    evidence_coverage: str | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)


def _has_meaningful_content(value: Any) -> bool:
    """Distinguish an actual result component from an empty legacy projection."""

    if isinstance(value, BaseModel):
        return _has_meaningful_content(value.model_dump(mode="python", exclude_none=True))
    if isinstance(value, dict):
        return any(_has_meaningful_content(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_has_meaningful_content(item) for item in value)
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def _contract_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python", by_alias=True)
    return value if isinstance(value, dict) else {}


def _contract_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, list):
        return [_contract_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_contract_value(item) for item in value)
    return value


def _normalize_public_registration_number(value: Any) -> str:
    return "".join(character for character in str(value or "").casefold() if character.isalnum())


def _normalize_public_name(value: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(re.findall(r"\w+", normalized, flags=re.UNICODE))


def _provenance_value_is_complete(field_name: str, value: Any) -> bool:
    """Return whether one primary-provenance member is public and usable."""

    if field_name == "page":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 1
    return isinstance(value, str) and bool(value.strip())


def _validate_material_public_provenance(item: Any, *, context: str) -> None:
    """Require one complete, uniquely dereferenceable primary assertion."""

    payload = _contract_dict(item)
    primary = tuple(payload.get(field_name) for field_name in _PRIMARY_PROVENANCE_FIELDS)
    if any(
        not _provenance_value_is_complete(field_name, value)
        for field_name, value in zip(_PRIMARY_PROVENANCE_FIELDS, primary)
    ):
        raise ValueError(f"{context} requires a complete top-level provenance tuple")

    references = payload.get("evidence_references")
    if not isinstance(references, (list, tuple)) or not references:
        raise ValueError(f"{context} requires a matching evidence reference")
    reference_tuples: list[tuple[Any, ...]] = []
    for reference in references:
        reference_payload = _contract_dict(reference)
        reference_tuple = tuple(
            reference_payload.get(field_name)
            for field_name in _PRIMARY_PROVENANCE_FIELDS
        )
        if any(
            not _provenance_value_is_complete(field_name, value)
            for field_name, value in zip(_PRIMARY_PROVENANCE_FIELDS, reference_tuple)
        ):
            raise ValueError(f"{context} evidence references must be complete")
        reference_tuples.append(reference_tuple)
    if sum(reference_tuple == primary for reference_tuple in reference_tuples) != 1:
        raise ValueError(
            f"{context} top-level provenance must match exactly one evidence reference"
        )


def _validate_entity_status_provenance(entity: Any, *, context: str) -> None:
    """Validate nested material status events at the same public boundary."""

    status_details = _contract_dict(_contract_dict(entity).get("status_details"))
    events = status_details.get("events")
    if not isinstance(events, (list, tuple)):
        return
    for index, event in enumerate(events):
        if _has_meaningful_content(event):
            _validate_material_public_provenance(
                event,
                context=f"{context} status event {index}",
            )


def _validate_ubo_target_identity(
    ubo_analysis: Any,
    entities: list[Any],
    *,
    context: str,
    expected_target_entity_id: str | None = None,
    allowed_aliases: tuple[str, ...] = (),
) -> None:
    """Bind a UBO target ID and name to one entity in the same scope."""

    ubo = _contract_dict(ubo_analysis)
    conclusion_fields = (
        "ubo_list",
        "ownership_ubos",
        "foundation_ubos",
        "control_ubos",
        "fallback_ubos",
        "chains",
    )
    has_conclusion = any(ubo.get(field_name) not in (None, [], ()) for field_name in conclusion_fields)
    target_id = ubo.get("target_entity_id")
    target_name = ubo.get("target_entity")
    if target_id is None and target_name is None and not has_conclusion:
        return
    if not isinstance(target_id, str) or not target_id.strip() or not isinstance(
        target_name, str
    ) or not target_name.strip():
        if has_conclusion:
            raise ValueError(
                f"{context} UBO conclusions require target_entity_id and target_entity"
            )
        raise ValueError(f"{context} requires both target_entity_id and target_entity")
    if expected_target_entity_id is not None and target_id != expected_target_entity_id:
        raise ValueError(f"{context} must match its declared target_entity_id")

    matching_entities = [
        entity
        for entity in entities
        if str(_contract_dict(entity).get("id") or "") == target_id
    ]
    if len(matching_entities) != 1:
        raise ValueError(f"{context} target_entity_id must reference exactly one scoped entity")
    entity = _contract_dict(matching_entities[0])
    allowed_names = {
        normalized
        for value in (
            entity.get("name"),
            entity.get("display_name"),
            entity.get("canonical_name"),
            *allowed_aliases,
        )
        if (normalized := _normalize_public_name(value))
    }
    if _normalize_public_name(target_name) not in allowed_names:
        raise ValueError(f"{context} target_entity must match its referenced entity or alias")


def _validate_source_document_references(
    item: Any,
    *,
    allowed_document_ids: set[str],
    context: str,
) -> None:
    """Validate existing provenance IDs without imposing a new evidence shape."""

    item = _contract_dict(item)
    source_document_id = item.get("source_document_id")
    if source_document_id is not None and str(source_document_id) not in allowed_document_ids:
        raise ValueError(f"{context} source_document_id must reference a corporate document")
    evidence_references = item.get("evidence_references")
    if isinstance(evidence_references, (list, tuple)):
        for reference in evidence_references:
            reference = _contract_dict(reference)
            if not reference:
                continue
            reference_document_id = reference.get("source_document_id")
            if (
                reference_document_id is not None
                and str(reference_document_id) not in allowed_document_ids
            ):
                raise ValueError(
                    f"{context} evidence source_document_id must reference a corporate document"
                )
    status_details = _contract_dict(item.get("status_details"))
    status_events = status_details.get("events")
    if not isinstance(status_events, (list, tuple)):
        return
    for event in status_events:
        event = _contract_dict(event)
        if not event:
            continue
        event_document_id = event.get("source_document_id")
        if event_document_id is not None and str(event_document_id) not in allowed_document_ids:
            raise ValueError(
                f"{context} status event source_document_id must reference a corporate document"
            )


class CorporateTargetAliasContract(_PublicContractModel):
    """One request-local target spelling and its source document."""

    name: str
    source_document_id: str


class RegistrySubjectContract(_PublicContractModel):
    """Complete public registry lookup subject for one corporate target.

    Nullable facts remain required keys so an unknown value is represented as
    JSON null instead of becoming indistinguishable from an older, incomplete
    response shape.  The internal extraction model stays permissive because it
    is also used while candidate facts are still being assembled.
    """

    company_name: str | None = Field(max_length=300)
    registration_number: str | None = Field(max_length=64)
    legal_form: str | None = Field(max_length=80)
    address: str | None = Field(max_length=300)
    seat: str | None = Field(max_length=120)
    status: str | None = Field(max_length=80)
    managing_directors: list[str]


class CorporateTargetContract(_PublicContractModel):
    """One document-scoped corporate target and its complete local analysis."""

    target_entity_id: str
    target_scope_id: str | None = None
    source_document_ids: list[str] = Field(default_factory=list)
    aliases: list[CorporateTargetAliasContract] = Field(default_factory=list)
    entities: list[ExtractionEntityContract] = Field(default_factory=list)
    relationships: list[ExtractionRelationshipContract] = Field(default_factory=list)
    graph: ExtractionGraphContract = Field(default_factory=ExtractionGraphContract)
    ubo_analysis: ExtractionUBOAnalysisContract = Field(default_factory=ExtractionUBOAnalysisContract)
    quality: ExtractionQualityContract = Field(default_factory=ExtractionQualityContract)
    registry_subject: RegistrySubjectContract | None = None


class CorporateDocumentContract(_PublicContractModel):
    """Privacy-minimized processing metadata for one uploaded document."""

    source_document_id: str
    source_file: str | None = None
    document_class: str | None = None
    pipeline: str | None = None
    target_entity_ids: list[str] = Field(default_factory=list)
    target_scope_ids: list[str] = Field(default_factory=list)
    quality: ExtractionQualityContract | None = None
    processing_errors: list[ExtractionProcessingErrorContract] = Field(default_factory=list)


class CorporateDossierContract(_PublicContractModel):
    """Summary of the dossier-wide union; never an implied ownership graph."""

    scope: Literal["all_documents"] = "all_documents"
    source_document_ids: list[str] = Field(default_factory=list)
    target_entity_ids: list[str] = Field(default_factory=list)
    target_scope_ids: list[str] = Field(default_factory=list)
    unresolved_source_document_ids: list[str] = Field(default_factory=list)
    target_count: int = Field(default=0, ge=0)
    entity_count: int = Field(default=0, ge=0)
    relationship_count: int = Field(default=0, ge=0)


class CorporateExtractionResultContract(_PublicContractModel):
    """Typed corporate extension while preserving the wider extraction payload."""

    registry_check: RegistryCheckResult | None = None
    entities: list[ExtractionEntityContract] = Field(default_factory=list)
    relationships: list[ExtractionRelationshipContract] = Field(default_factory=list)
    graph: ExtractionGraphContract = Field(default_factory=ExtractionGraphContract)
    ubo_analysis: ExtractionUBOAnalysisContract = Field(default_factory=ExtractionUBOAnalysisContract)
    quality: ExtractionQualityContract = Field(default_factory=ExtractionQualityContract)
    confidence: str | None = None
    degraded_mode: bool = False
    evidence_strength: str | None = None
    evidence_coverage: str | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)
    targets: list[CorporateTargetContract] = Field(default_factory=list)
    documents: list[CorporateDocumentContract] = Field(default_factory=list)
    dossier: CorporateDossierContract | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_raw_global_conclusions_for_ambiguous_dossiers(cls, value: Any) -> Any:
        """Reject the material contradiction before validating item details."""

        if not isinstance(value, dict) or not isinstance(value.get("dossier"), dict):
            return value
        dossier = value["dossier"]
        targets = value.get("targets") if isinstance(value.get("targets"), list) else []
        unresolved = dossier.get("unresolved_source_document_ids") or []
        if len(targets) == 1 and not unresolved:
            return value
        ubo_analysis = value.get("ubo_analysis")
        if not isinstance(ubo_analysis, dict):
            return value
        conclusion_fields = (
            "target_entity",
            "target_entity_id",
            "ubo_list",
            "ownership_ubos",
            "foundation_ubos",
            "control_ubos",
            "fallback_ubos",
            "chains",
        )
        if any(ubo_analysis.get(field) not in (None, [], ()) for field in conclusion_fields):
            raise ValueError("ambiguous or multi-target dossiers cannot expose a global UBO conclusion")
        return value

    @model_validator(mode="after")
    def validate_dossier_references(self) -> "CorporateExtractionResultContract":
        """Reject internally inconsistent multi-target response envelopes."""

        document_ids = [document.source_document_id for document in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("corporate documents must have unique source_document_id values")
        document_id_set = set(document_ids)

        dossier_entity_by_id: dict[str, ExtractionEntityContract] = {}
        for entity in self.entities:
            entity_id = entity.get("id")
            if self.dossier is not None:
                if not entity_id:
                    raise ValueError("corporate dossier entities require non-null id values")
                _validate_source_document_references(
                    entity,
                    allowed_document_ids=document_id_set,
                    context="dossier entity",
                )
            if not entity_id:
                continue
            entity_id = str(entity_id)
            if entity_id in dossier_entity_by_id:
                raise ValueError("corporate dossier entities must have unique id values")
            dossier_entity_by_id[entity_id] = entity
        dossier_entity_ids = set(dossier_entity_by_id)
        relationship_ids: set[str] = set()
        for relationship in self.relationships:
            if self.dossier is not None:
                _validate_source_document_references(
                    relationship,
                    allowed_document_ids=document_id_set,
                    context="dossier relationship",
                )
            relationship_id = relationship.get("id")
            if relationship_id:
                relationship_id = str(relationship_id)
                if relationship_id in relationship_ids:
                    raise ValueError("corporate dossier relationships must have unique id values")
                relationship_ids.add(relationship_id)
            if relationship.get("resolution_status") == "resolved" and any(
                not relationship.get(endpoint_field)
                for endpoint_field in ("from_entity_id", "to_entity_id")
            ):
                raise ValueError(
                    "resolved dossier relationships require from_entity_id and to_entity_id"
                )
            for endpoint_field in ("from_entity_id", "to_entity_id"):
                endpoint_id = relationship.get(endpoint_field)
                if endpoint_id is not None and str(endpoint_id) not in dossier_entity_ids:
                    raise ValueError(
                        f"dossier relationship {endpoint_field} must reference a dossier entity"
                    )

        target_ids = [target.target_entity_id for target in self.targets]
        target_scope_ids = [target.target_scope_id for target in self.targets if target.target_scope_id]
        if self.targets and self.dossier is None:
            raise ValueError("corporate targets require a dossier summary")
        if self.documents and self.dossier is None:
            raise ValueError("corporate documents require a dossier summary")
        if self.dossier is not None and any(not target.target_scope_id for target in self.targets):
            raise ValueError("dossier targets require non-null target_scope_id values")
        if self.dossier is not None and any(
            target.target_scope_id not in dossier_entity_ids for target in self.targets
        ):
            raise ValueError("target_scope_id must reference a dossier entity")
        if len(target_scope_ids) != len(set(target_scope_ids)):
            raise ValueError("corporate targets must have unique target_scope_id values")
        target_by_scope_id = {
            target.target_scope_id: target for target in self.targets if target.target_scope_id
        }
        for target in self.targets:
            if self.dossier is not None and not target.source_document_ids:
                raise ValueError("dossier targets require source_document_ids")
            if not set(target.source_document_ids).issubset(document_id_set):
                raise ValueError("target source_document_ids must reference corporate documents")
            if any(
                alias.source_document_id not in target.source_document_ids
                for alias in target.aliases
            ):
                raise ValueError("target alias source_document_id must reference a target source document")
            target_entity_ids = [
                str(entity.get("id"))
                for entity in target.entities
                if entity.get("id")
            ]
            if len(target_entity_ids) != len(set(target_entity_ids)):
                raise ValueError("target entities must have unique id values")
            entity_ids = set(target_entity_ids)
            if target.target_entity_id not in entity_ids:
                raise ValueError("target_entity_id must reference an entity in the target scope")
            local_target_entity = next(
                entity for entity in target.entities if entity.get("id") == target.target_entity_id
            )
            if target.target_scope_id is not None:
                dossier_target_entity = dossier_entity_by_id[target.target_scope_id]
                local_registration = _normalize_public_registration_number(
                    local_target_entity.get("registration_number")
                )
                dossier_registration = _normalize_public_registration_number(
                    dossier_target_entity.get("registration_number")
                )
                if local_registration or dossier_registration:
                    if not local_registration or local_registration != dossier_registration:
                        raise ValueError(
                            "target register identity must match its dossier target scope"
                        )
                elif _normalize_public_name(local_target_entity.get("name")) != _normalize_public_name(
                    dossier_target_entity.get("name")
                ):
                    raise ValueError("target identity must match its dossier target scope")
            target_document_ids = set(target.source_document_ids)
            for entity in target.entities:
                _validate_source_document_references(
                    entity,
                    allowed_document_ids=target_document_ids,
                    context="target entity",
                )
            for relationship in target.relationships:
                _validate_source_document_references(
                    relationship,
                    allowed_document_ids=target_document_ids,
                    context="target relationship",
                )
                if relationship.get("resolution_status") == "resolved" and any(
                    not relationship.get(endpoint_field)
                    for endpoint_field in ("from_entity_id", "to_entity_id")
                ):
                    raise ValueError(
                        "resolved target relationships require from_entity_id and to_entity_id"
                    )
                for endpoint_field in ("from_entity_id", "to_entity_id"):
                    endpoint_id = relationship.get(endpoint_field)
                    if endpoint_id is not None and str(endpoint_id) not in entity_ids:
                        raise ValueError(
                            f"target relationship {endpoint_field} must reference an entity in the target scope"
                        )
            graph_target_id = target.graph.get("target_entity_id")
            if graph_target_id != target.target_entity_id:
                raise ValueError("target graph must resolve to its declared target_entity_id")
            _validate_ubo_target_identity(
                target.ubo_analysis,
                target.entities,
                context="target UBO analysis",
                expected_target_entity_id=target.target_entity_id,
                allowed_aliases=tuple(alias.name for alias in target.aliases),
            )

        global_ubo_aliases = tuple(
            alias.name
            for target in self.targets
            if target.target_entity_id == self.ubo_analysis.get("target_entity_id")
            for alias in target.aliases
        )
        global_ubo_entities: list[Any] = list(self.entities)
        matching_global_targets = [
            target
            for target in self.targets
            if target.target_entity_id == self.ubo_analysis.get("target_entity_id")
        ]
        if len(matching_global_targets) == 1:
            # Dossier-union IDs can be scope-prefixed while the global UBO
            # mirror intentionally retains the single target's local ID.
            global_ubo_entities = list(matching_global_targets[0].entities)
        _validate_ubo_target_identity(
            self.ubo_analysis,
            global_ubo_entities,
            context="global UBO analysis",
            expected_target_entity_id=self.graph.get("target_entity_id"),
            allowed_aliases=global_ubo_aliases,
        )

        for document in self.documents:
            if len(document.target_entity_ids) != len(set(document.target_entity_ids)):
                raise ValueError("document target_entity_ids must be unique")
            if len(document.target_scope_ids) != len(set(document.target_scope_ids)):
                raise ValueError("document target_scope_ids must be unique")
            document_targets = [
                target
                for target in self.targets
                if document.source_document_id in target.source_document_ids
            ]
            if document.target_entity_ids != [target.target_entity_id for target in document_targets]:
                raise ValueError("document target_entity_ids must match reciprocal targets in stable order")
            if document.target_scope_ids != [target.target_scope_id for target in document_targets]:
                raise ValueError("document target_scope_ids must match reciprocal targets in stable order")

        global_graph = self.graph
        target_candidates = global_graph.get("target_candidates", [])
        if target_candidates is None:
            target_candidates = []
        if not isinstance(target_candidates, list):
            raise ValueError("graph target_candidates must be a list")
        for candidate in target_candidates:
            candidate_entity_id = candidate.get("entity_id")
            if candidate_entity_id is None or str(candidate_entity_id) not in dossier_entity_ids:
                raise ValueError("target candidate entity_id must reference a dossier entity")
            dossier_entity = dossier_entity_by_id[str(candidate_entity_id)]
            for identity_field in ("name", "registration_number"):
                candidate_value = candidate.get(identity_field)
                entity_value = dossier_entity.get(identity_field)
                if candidate_value is not None and candidate_value != entity_value:
                    raise ValueError(
                        f"target candidate {identity_field} must match its dossier entity"
                    )
            candidate_scope_id = candidate.get("target_scope_id")
            candidate_target_id = candidate.get("target_entity_id")
            candidate_sources = candidate.get("source_document_ids")
            if candidate_scope_id is not None:
                target = target_by_scope_id.get(str(candidate_scope_id))
                if target is None:
                    raise ValueError("target candidate target_scope_id must reference a target")
                if candidate_target_id is not None and candidate_target_id != target.target_entity_id:
                    raise ValueError("target candidate target_entity_id must match its target scope")
                if candidate_sources is not None and list(candidate_sources) != target.source_document_ids:
                    raise ValueError("target candidate source_document_ids must match its target scope")
                local_target_entity = next(
                    entity
                    for entity in target.entities
                    if entity.get("id") == target.target_entity_id
                )
                candidate_registration = _normalize_public_registration_number(
                    candidate.get("registration_number")
                )
                local_registration = _normalize_public_registration_number(
                    local_target_entity.get("registration_number")
                )
                if local_registration and candidate_registration != local_registration:
                    raise ValueError(
                        "target candidate registration_number must match its target scope"
                    )

        if self.dossier is None:
            return self
        if self.dossier.target_count != len(self.targets):
            raise ValueError("dossier target_count must equal the number of targets")
        if self.dossier.entity_count != len(self.entities):
            raise ValueError("dossier entity_count must equal the corporate entity union size")
        if self.dossier.relationship_count != len(self.relationships):
            raise ValueError("dossier relationship_count must equal the corporate relationship union size")
        if self.dossier.source_document_ids != document_ids:
            raise ValueError("dossier source_document_ids must match corporate documents in stable order")
        if self.dossier.target_entity_ids != target_ids:
            raise ValueError("dossier target_entity_ids must match targets in stable order")
        if self.dossier.target_scope_ids != target_scope_ids:
            raise ValueError("dossier target_scope_ids must match targets in stable order")
        if not set(self.dossier.unresolved_source_document_ids).issubset(document_id_set):
            raise ValueError("unresolved_source_document_ids must reference corporate documents")
        if len(self.dossier.unresolved_source_document_ids) != len(
            set(self.dossier.unresolved_source_document_ids)
        ):
            raise ValueError("unresolved_source_document_ids must be unique")
        resolved_document_ids = {
            source_document_id
            for target in self.targets
            for source_document_id in target.source_document_ids
        }
        if resolved_document_ids.intersection(self.dossier.unresolved_source_document_ids):
            raise ValueError("a corporate document cannot be both resolved and unresolved")

        global_ubo = self.ubo_analysis
        is_dossier_ambiguous = len(self.targets) != 1 or bool(self.dossier.unresolved_source_document_ids)
        if is_dossier_ambiguous:
            candidate_scope_ids: list[str] = []
            for candidate in target_candidates:
                required_candidate_fields = (
                    "entity_id",
                    "target_entity_id",
                    "target_scope_id",
                    "source_document_ids",
                )
                if any(candidate.get(field) in (None, [], ()) for field in required_candidate_fields):
                    raise ValueError("dossier target candidates require complete non-null references")
                candidate_scope_id = str(candidate["target_scope_id"])
                candidate_scope_ids.append(candidate_scope_id)
                if str(candidate["entity_id"]) != candidate_scope_id:
                    raise ValueError("target candidate entity_id must equal its dossier target_scope_id")
            if candidate_scope_ids != target_scope_ids:
                raise ValueError("dossier target candidates must match targets in stable order")
            if global_graph.get("target_entity_id") is not None:
                raise ValueError("ambiguous or multi-target dossiers cannot expose a global target")
            conclusion_fields = (
                "target_entity",
                "target_entity_id",
                "ubo_list",
                "ownership_ubos",
                "foundation_ubos",
                "control_ubos",
                "fallback_ubos",
                "chains",
            )
            if any(global_ubo.get(field) not in (None, [], ()) for field in conclusion_fields):
                raise ValueError("ambiguous or multi-target dossiers cannot expose a global UBO conclusion")
        else:
            target = self.targets[0]
            global_graph_target_id = global_graph.get("target_entity_id")
            if (
                global_graph_target_id is not None
                and global_graph_target_id != target.target_entity_id
            ):
                raise ValueError("single-target global graph must match the dossier target")
            target_ubo = target.ubo_analysis
            global_ubo_target_id = global_ubo.get("target_entity_id")
            if (
                global_ubo_target_id is not None
                and global_ubo_target_id != target.target_entity_id
            ):
                raise ValueError("single-target global UBO analysis must match the dossier target")
            conclusion_fields = (
                "target_entity",
                "ubo_list",
                "ownership_ubos",
                "foundation_ubos",
                "control_ubos",
                "fallback_ubos",
                "chains",
            )
            has_global_ubo_projection = global_ubo_target_id is not None or any(
                global_ubo.get(field_name) not in (None, [], ())
                for field_name in conclusion_fields
            )
            if has_global_ubo_projection:
                if global_ubo_target_id != target.target_entity_id:
                    raise ValueError("single-target global UBO analysis must match the dossier target")
                for field_name in conclusion_fields:
                    if _contract_value(global_ubo.get(field_name)) != _contract_value(
                        target_ubo.get(field_name)
                    ):
                        raise ValueError(
                            "single-target global UBO basis must match the target-scoped analysis"
                        )
        return self


class OtherExtractionResultContract(_PublicContractModel):
    """Closed graph-shaped payload for non-corporate document facts."""

    entities: list[ExtractionEntityContract] = Field(default_factory=list)
    relationships: list[ExtractionRelationshipContract] = Field(default_factory=list)
    ubo_analysis: ExtractionUBOAnalysisContract = Field(default_factory=ExtractionUBOAnalysisContract)
    graph: ExtractionGraphContract = Field(default_factory=ExtractionGraphContract)
    quality: ExtractionQualityContract = Field(default_factory=ExtractionQualityContract)
    confidence: str | None = None
    degraded_mode: bool = False
    evidence_strength: str | None = None
    evidence_coverage: str | None = None
    ambiguity_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ubo_target_identity(self) -> "OtherExtractionResultContract":
        _validate_ubo_target_identity(
            self.ubo_analysis,
            self.entities,
            context="other-result UBO analysis",
            expected_target_entity_id=self.graph.get("target_entity_id"),
        )
        return self


class ExtractionResultContract(_PublicContractModel):
    """Polymorphic extraction result with explicit registry-check locations."""

    document_result_type: Literal["corporate", "identity", "other", "mixed"] | None = None
    registry_check: RegistryCheckResult | None = None
    corporate_result: CorporateExtractionResultContract | None = None
    identity_result: IdentityExtractionResultContract | None = None
    other_result: OtherExtractionResultContract | None = None
    # Known legacy root projections remain explicit so old clients retain the
    # established corporate/identity response shape without permitting
    # arbitrary provider, OCR, or prompt fields.
    entities: list[ExtractionEntityContract] | None = None
    relationships: list[ExtractionRelationshipContract] | None = None
    ubo_analysis: ExtractionUBOAnalysisContract | None = None
    graph: ExtractionGraphContract | None = None
    quality: ExtractionQualityContract | None = None
    confidence: str | None = None
    degraded_mode: bool | None = None
    evidence_strength: str | None = None
    evidence_coverage: str | None = None
    ambiguity_flags: list[str] | None = None
    targets: list[CorporateTargetContract] | None = None
    documents: list[CorporateDocumentContract] | None = None
    dossier: CorporateDossierContract | None = None
    routing: ExtractionRoutingContract | None = None
    partial: bool | None = None
    processing_errors: list[ExtractionProcessingErrorContract] | None = None
    degraded: ExtractionDegradedContract | None = None
    result_version: str | None = None
    extractor_version: str | None = None
    response_schema_version: str | None = None
    pipeline_version: str | None = None
    postprocess_version: str | None = None
    git_sha: str | None = None

    @model_validator(mode="after")
    def validate_result_variant(self) -> "ExtractionResultContract":
        components = {
            "corporate": self.corporate_result,
            "identity": self.identity_result,
            "other": self.other_result,
        }
        substantive_components = {
            component_name: _has_meaningful_content(component)
            for component_name, component in components.items()
        }
        if self.document_result_type in components:
            selected = self.document_result_type
            if not substantive_components[selected]:
                raise ValueError(
                    f"{selected} extraction responses require a substantive {selected}_result"
                )
            competing = [
                component_name
                for component_name, is_substantive in substantive_components.items()
                if component_name != selected and is_substantive
            ]
            if competing:
                raise ValueError(
                    f"{selected} extraction responses cannot expose substantive "
                    f"{', '.join(competing)} components"
                )
        if self.document_result_type == "mixed":
            actual_component_count = sum(substantive_components.values())
            if actual_component_count < 2:
                raise ValueError("mixed extraction responses require at least two actual components")
        if self.document_result_type is None:
            untyped_extraction_content = (
                self.registry_check,
                self.corporate_result,
                self.identity_result,
                self.other_result,
                self.entities,
                self.relationships,
                self.graph,
                self.ubo_analysis,
                self.quality,
                self.documents,
                self.targets,
                self.dossier,
            )
            if any(_has_meaningful_content(value) for value in untyped_extraction_content):
                raise ValueError("populated extraction results require document_result_type")
        if self.document_result_type == "corporate" and self.corporate_result is not None:
            nested_payload = self.corporate_result.model_dump(mode="json", by_alias=True)
            for field_name in (
                "entities",
                "relationships",
                "graph",
                "ubo_analysis",
                "quality",
                "documents",
                "targets",
                "dossier",
            ):
                root_value = _contract_value(getattr(self, field_name))
                nested_value = nested_payload.get(field_name)
                if field_name == "targets" and isinstance(root_value, list):
                    # ``aliases`` is additive and omitted by the producer when
                    # empty. Normalize only that omission before enforcing the
                    # otherwise strict legacy root/nested mirror.
                    root_value = [
                        {**target, "aliases": target.get("aliases") or []}
                        if isinstance(target, dict)
                        else target
                        for target in root_value
                    ]
                if field_name in self.model_fields_set and root_value != nested_value:
                    raise ValueError(
                        f"root {field_name} must match corporate_result.{field_name}"
                    )
            if (
                "registry_check" in self.model_fields_set
                and self.registry_check != self.corporate_result.registry_check
            ):
                raise ValueError("root registry_check must match corporate_result.registry_check")
        elif self.document_result_type == "mixed" and self.corporate_result is not None:
            forbidden_root_duplicates = (
                "entities",
                "relationships",
                "targets",
                "documents",
                "dossier",
            )
            # Historical envelopes may carry empty projection stubs. They do not
            # make a competing factual claim; populated root facts do.
            if any(
                _contract_value(getattr(self, field_name)) not in (None, [], (), {})
                for field_name in forbidden_root_duplicates
            ):
                raise ValueError("mixed extraction responses cannot duplicate corporate facts at root")
            if "registry_check" in self.model_fields_set and self.registry_check is not None:
                raise ValueError("mixed extraction responses must keep registry_check target-scoped")

            root_graph = self.graph or ExtractionGraphContract()
            if root_graph.get("target_entity_id") is not None or root_graph.get("target_candidates") not in (
                None,
                [],
                (),
            ):
                raise ValueError("mixed extraction responses cannot expose a global target")

            root_ubo = self.ubo_analysis or ExtractionUBOAnalysisContract()
            conclusion_fields = (
                "target_entity",
                "target_entity_id",
                "ubo_list",
                "ownership_ubos",
                "foundation_ubos",
                "control_ubos",
                "fallback_ubos",
                "chains",
            )
            if any(root_ubo.get(field) not in (None, [], ()) for field in conclusion_fields):
                raise ValueError("mixed extraction responses cannot expose a global UBO conclusion")

        if self.document_result_type == "identity" and any(
            _has_meaningful_content(value)
            for value in (
                self.registry_check,
                self.entities,
                self.relationships,
                self.ubo_analysis,
                self.targets,
                self.documents,
                self.dossier,
            )
        ):
            raise ValueError("identity extraction responses cannot expose corporate facts at root")
        if self.document_result_type == "other" and any(
            _has_meaningful_content(value)
            for value in (self.registry_check, self.targets, self.documents, self.dossier)
        ):
            raise ValueError("other extraction responses cannot expose corporate-only facts at root")

        fact_groups: list[tuple[str, list[Any]]] = []
        if self.entities is not None:
            fact_groups.append(("root entity", list(self.entities)))
        if self.relationships is not None:
            fact_groups.append(("root relationship", list(self.relationships)))
        if self.corporate_result is not None:
            fact_groups.extend(
                (
                    ("corporate entity", list(self.corporate_result.entities)),
                    ("corporate relationship", list(self.corporate_result.relationships)),
                )
            )
            for target_index, target in enumerate(self.corporate_result.targets):
                fact_groups.extend(
                    (
                        (f"target {target_index} entity", list(target.entities)),
                        (f"target {target_index} relationship", list(target.relationships)),
                    )
                )
        if self.other_result is not None:
            fact_groups.extend(
                (
                    ("other entity", list(self.other_result.entities)),
                    ("other relationship", list(self.other_result.relationships)),
                )
            )
        for group_context, facts in fact_groups:
            for fact_index, fact in enumerate(facts):
                context = f"{group_context} {fact_index}"
                _validate_material_public_provenance(fact, context=context)
                if isinstance(fact, ExtractionEntityContract):
                    _validate_entity_status_provenance(fact, context=context)

        if self.ubo_analysis is not None and _has_meaningful_content(self.ubo_analysis):
            scoped_entities = list(self.entities or [])
            allowed_aliases: tuple[str, ...] = ()
            expected_target_id = self.graph.get("target_entity_id") if self.graph else None
            if self.corporate_result is not None:
                expected_target_id = self.corporate_result.graph.get("target_entity_id")
                allowed_aliases = tuple(
                    alias.name
                    for target in self.corporate_result.targets
                    for alias in target.aliases
                    if target.target_entity_id == self.ubo_analysis.get("target_entity_id")
                )
                matching_targets = [
                    target
                    for target in self.corporate_result.targets
                    if target.target_entity_id == self.ubo_analysis.get("target_entity_id")
                ]
                if not any(
                    entity.get("id") == self.ubo_analysis.get("target_entity_id")
                    for entity in scoped_entities
                ) and len(matching_targets) == 1:
                    # A dossier root uses source-prefixed IDs, while its single-
                    # target UBO mirror intentionally retains the target-local
                    # ID. Resolve that mirror only through the matching target;
                    # aliases from unrelated target scopes are never admitted.
                    scoped_entities = list(matching_targets[0].entities)
                elif not scoped_entities:
                    scoped_entities = list(self.corporate_result.entities)
            elif not scoped_entities and self.other_result is not None:
                scoped_entities = list(self.other_result.entities)
                expected_target_id = self.other_result.graph.get("target_entity_id")
            _validate_ubo_target_identity(
                self.ubo_analysis,
                scoped_entities,
                context="root UBO analysis",
                expected_target_entity_id=expected_target_id,
                allowed_aliases=allowed_aliases,
            )
        return self


def project_public_extraction_result(payload: dict[str, Any]) -> dict[str, Any]:
    """Allowlist-project an extraction result through the closed public DTO.

    Production and historical payloads may contain fields created by an older
    internal model.  ``extra='ignore'`` is intentionally used only at this
    projection boundary: direct DTO validation remains strict, while unknown
    fields can never survive the returned ``model_dump``.
    """

    validated = ExtractionResultContract.model_validate(payload, extra="ignore")
    projected = validated.model_dump(
        mode="json",
        by_alias=True,
        exclude_unset=True,
    )
    if payload and not projected:
        raise ValueError("Extraction result contains no recognized public fields.")
    return projected


class SafeJobError(BaseModel):
    """Allowlisted terminal job error returned by the existing sanitizer."""

    model_config = ConfigDict(extra="forbid")

    code: str | None = None
    message: str | None = None
    stage: str | None = None
    type: str | None = None
    upstream_service: str | None = None
    request_id: str | None = None
    failure_category: str | None = None
    retryable: bool | None = None
    upstream_status_code: int | None = None
    retry_attempt: int | None = None
    model: str | None = None
    execution_mode: str | None = None
    timeout_profile: str | None = None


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

    @model_validator(mode="after")
    def validate_status_payload(self) -> "JobStatusResponse":
        """Keep terminal state and result/error fields mutually consistent."""

        if self.status == "completed" and self.result is None:
            raise ValueError("completed jobs require a valid result")
        if self.status in {"queued", "processing"} and self.result is not None:
            raise ValueError("active jobs cannot expose a final result")
        if self.status == "failed" and self.error is None and self.last_error is None:
            raise ValueError("failed jobs require a safe error state")
        return self


class JobStatusV2Response(JobStatusResponse):
    """Live job state for the explicit caller-owned v2 protocol."""

    protocol_version: Literal["v2"]


class JobResultExpiredResponse(BaseModel):
    """Closed v2 terminal identity returned after result retention ends."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    request_id: str
    status: Literal["completed", "failed", "timed_out", "interrupted"]
    terminal_at: str
    result_expires_at: str
    tombstone_expires_at: str
    protocol_version: Literal["v2"]
    error: SafeJobError

    @model_validator(mode="after")
    def validate_expiry_marker(self) -> "JobResultExpiredResponse":
        from config.runtime import (
            JOB_TOMBSTONE_TTL_SECONDS,
            JOB_V2_RETENTION_COMPLETED_SECONDS,
            JOB_V2_RETENTION_FAILED_SECONDS,
            JOB_V2_RETENTION_TIMED_OUT_SECONDS,
        )

        if self.error.code != "job_result_expired" or self.error.retryable is not False:
            raise ValueError("expired jobs require the stable non-retryable marker")
        if self.error.request_id != self.request_id:
            raise ValueError("expired jobs require the original request correlation")
        try:
            terminal_at = datetime.fromisoformat(self.terminal_at)
            result_expires_at = datetime.fromisoformat(self.result_expires_at)
            tombstone_expires_at = datetime.fromisoformat(self.tombstone_expires_at)
        except (TypeError, ValueError) as exc:
            raise ValueError("expired jobs require valid lifecycle timestamps") from exc
        timestamps = (terminal_at, result_expires_at, tombstone_expires_at)
        if any(value.tzinfo is None or value.utcoffset() != timezone.utc.utcoffset(value) for value in timestamps):
            raise ValueError("expired job timestamps must be UTC")
        expected_result_ttl = {
            "completed": JOB_V2_RETENTION_COMPLETED_SECONDS,
            "failed": JOB_V2_RETENTION_FAILED_SECONDS,
            "timed_out": JOB_V2_RETENTION_TIMED_OUT_SECONDS,
            "interrupted": JOB_V2_RETENTION_FAILED_SECONDS,
        }[self.status]
        if abs((result_expires_at - terminal_at).total_seconds() - expected_result_ttl) > 0.001:
            raise ValueError("expired job result lifetime violates protocol v2")
        if abs((tombstone_expires_at - terminal_at).total_seconds() - JOB_TOMBSTONE_TTL_SECONDS) > 0.001:
            raise ValueError("expired job tombstone lifetime violates protocol v2")
        return self


class JobProtocolErrorResponse(BaseModel):
    """Closed envelope for idempotency and reservation protocol errors."""

    model_config = ConfigDict(extra="forbid")

    error: SafeJobError
