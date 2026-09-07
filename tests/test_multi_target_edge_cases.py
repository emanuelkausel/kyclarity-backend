"""Synthetic edge cases for document-scoped multi-target assembly."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from api.response_schemas import ExtractionResultContract
from config.runtime import DocumentSegment, FileIngestionPlan, UploadedFilePayload, VisualDocumentPage
from schemas import (
    ChunkExtractionResult,
    CompanyStatusDetails,
    CompanyStatusEvent,
    Entity,
    EvidenceReference,
    FinalUBOResult,
    Relationship,
    UBOAnalysis,
)
from services.extraction_service import (
    _aggregate_dossier_quality,
    _apply_document_context,
    _build_multi_target_corporate_payload,
    _merge_quality_flags,
    _requires_async_job_processing,
    _stamp_result_document_provenance,
    _validated_registration_group_key,
    extract_payload_from_uploads,
    process_single_document_call,
)
from services.openai_service import UpstreamServiceError
from services.postprocess_service import build_response_payload
from services.routing_service import (
    build_relevant_line_snippets,
    prepare_segments_for_llm,
    redact_identity_lines_for_non_identity_task,
    split_plan_for_operational_classes,
)


def _plan(filename: str, text: str | None = None) -> FileIngestionPlan:
    segment = DocumentSegment(
        source_file=filename,
        page=1,
        text=text or filename,
    )
    return FileIngestionPlan(
        pipeline="text",
        segments=[segment],
        visual_pages=[],
        relevant_segments=[segment],
        document_class="corporate_register_excerpt",
    )


def _empty_corporate_plan() -> FileIngestionPlan:
    return FileIngestionPlan(
        pipeline="text",
        segments=[],
        visual_pages=[],
        relevant_segments=[],
        document_class="corporate_register_excerpt",
    )


def _company(name: str, *, registration_number: str | None = None) -> Entity:
    return Entity(
        entity_id=f"entity-{name}",
        entity_type="company",
        name=name,
        canonical_name=name.casefold(),
        jurisdiction="AT",
        registration_number=registration_number,
        evidence_text=name,
        confidence="high",
    )


def _person(name: str) -> Entity:
    return Entity(
        entity_id=f"entity-{name}",
        entity_type="person",
        name=name,
        canonical_name=name.casefold(),
        evidence_text=name,
        confidence="high",
    )


def _relationship(
    actor: str,
    target: str,
    *,
    relationship_type: str,
    index: int,
    ownership_percent: float | None = None,
) -> Relationship:
    evidence = (
        f"{actor} owns {ownership_percent}% of {target}"
        if ownership_percent is not None
        else f"{actor} is managing director of {target}"
    )
    return Relationship(
        relationship_id=f"relationship-{index}",
        from_entity_name=actor,
        to_entity_name=target,
        relationship_type=relationship_type,
        ownership_percent=ownership_percent,
        ownership_basis="direct" if ownership_percent is not None else "unknown",
        evidence_text=evidence,
        confidence="high",
    )


def _ambiguous_result(
    shared_company: str,
    other_company: str,
    first_manager: str,
    second_manager: str,
) -> ChunkExtractionResult:
    """Give two companies equal target evidence so the document stays ambiguous."""

    return ChunkExtractionResult(
        entities=[
            _company(shared_company),
            _company(other_company),
            _person(first_manager),
            _person(second_manager),
        ],
        relationships=[
            _relationship(
                first_manager,
                shared_company,
                relationship_type="managing_director_of",
                index=1,
            ),
            _relationship(
                second_manager,
                other_company,
                relationship_type="managing_director_of",
                index=2,
            ),
        ],
        ambiguities=[],
    )


def _resolved_result(
    company_name: str,
    owner_name: str,
    *,
    registration_number: str | None = None,
) -> ChunkExtractionResult:
    return ChunkExtractionResult(
        entities=[
            _company(company_name, registration_number=registration_number),
            _person(owner_name),
        ],
        relationships=[
            _relationship(
                owner_name,
                company_name,
                relationship_type="owns",
                index=1,
                ownership_percent=100.0,
            )
        ],
        ambiguities=[],
    )


class MultiTargetEdgeCaseTests(unittest.IsolatedAsyncioTestCase):
    def test_component_quality_aggregation_uses_weakest_result(self) -> None:
        quality = _aggregate_dossier_quality(
            [
                {
                    "quality": {
                        "confidence": "low",
                        "evidence_strength": "weak",
                        "evidence_coverage": "partial",
                    }
                },
                {
                    "quality": {
                        "confidence": "high",
                        "evidence_strength": "strong",
                        "evidence_coverage": "complete",
                    }
                },
            ]
        )

        self.assertEqual(quality["confidence"], "low")
        self.assertEqual(quality["evidence_strength"], "weak")
        self.assertEqual(quality["evidence_coverage"], "partial")

    def test_identity_address_page_is_not_misrouted_as_corporate(self) -> None:
        plan = _plan(
            "identity-with-address.txt",
            "Passport No P1234567\nAddress: Synthetic Street 1",
        )

        split = split_plan_for_operational_classes(plan)

        self.assertEqual(len(split), 1)
        self.assertEqual(split[0].document_class, "identity_document")
        self.assertIn("operational_split=identity", split[0].decision_trace)

    def test_context_expansion_does_not_copy_adjacent_identity_line(self) -> None:
        snippets = build_relevant_line_snippets(
            [
                "Gesellschafter:",
                "Synthetic Owner 100 %",
                "Passport No P1234567",
            ],
            task="ownership",
        )

        self.assertNotIn("Passport No P1234567", snippets)

    def test_incidental_identity_line_does_not_hide_structured_register(self) -> None:
        plan = _plan(
            "notarial-register.txt",
            (
                "The appearing person presented Passport No P1234567.\n"
                "FIRMA\nSynthetic Target GmbH\n"
                "GESCHAEFTSFUEHRER/IN\nSynthetic Manager\n"
                "GESELLSCHAFTER/IN STAMMEINLAGE\nSynthetic Owner EUR 35.000\n"
                "STAMMKAPITAL EUR 35.000"
            ),
        )

        split = split_plan_for_operational_classes(plan)

        self.assertEqual(len(split), 1)
        self.assertEqual(split[0].document_class, "corporate_register_excerpt")
        self.assertIn("identity_line_redaction_required", split[0].decision_trace)
        self.assertNotIn("mixed_sensitive_page_fail_closed", split[0].decision_trace)

    def test_identity_line_redaction_remains_active_when_strict_minimization_is_disabled(self) -> None:
        plan = _plan(
            "notarial-register.txt",
            (
                "The appearing person presented Passport No P1234567.\n"
                "FIRMA\nSynthetic Target GmbH\n"
                "GESCHAEFTSFUEHRER/IN\nSynthetic Manager\n"
                "GESELLSCHAFTER/IN STAMMEINLAGE\nSynthetic Owner EUR 35.000\n"
                "STAMMKAPITAL EUR 35.000"
            ),
        )
        split = split_plan_for_operational_classes(plan)[0]

        with patch(
            "services.routing_service._privacy_strict_minimization_enabled",
            return_value=False,
        ):
            broad_segments = prepare_segments_for_llm(
                split.segments,
                document_class=split.document_class,
            )
        redacted = redact_identity_lines_for_non_identity_task(broad_segments)
        forwarded = "\n".join(segment.text for segment in redacted)

        self.assertIn("identity_line_redaction_required", split.decision_trace)
        self.assertNotIn("Passport No", forwarded)
        self.assertNotIn("P1234567", forwarded)
        self.assertIn("Synthetic Target GmbH", forwarded)

    async def test_actual_upstream_payload_redacts_identity_when_strict_minimization_is_disabled(
        self,
    ) -> None:
        plan = _plan(
            "notarial-register.txt",
            (
                "The appearing person presented Passport No P1234567.\n"
                "FIRMA\nSynthetic Target GmbH\n"
                "GESCHAEFTSFUEHRER/IN\nSynthetic Manager\n"
                "GESELLSCHAFTER/IN STAMMEINLAGE\nSynthetic Owner EUR 35.000\n"
                "STAMMKAPITAL EUR 35.000"
            ),
        )
        response = SimpleNamespace(
            output_text=ChunkExtractionResult(
                entities=[],
                relationships=[],
                ambiguities=[],
            ).model_dump_json(),
            output=[],
        )
        create = Mock(return_value=response)
        mocked_client = SimpleNamespace(responses=SimpleNamespace(create=create))

        with patch(
            "services.extraction_service.route_uploaded_file",
            return_value=plan,
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            return_value=(None, False, []),
        ), patch(
            "services.routing_service._privacy_strict_minimization_enabled",
            return_value=False,
        ), patch(
            "services.extraction_service.get_cached_extraction_result",
            return_value=None,
        ), patch(
            "services.extraction_service.store_cached_extraction_result"
        ), patch(
            "services.openai_service.get_openai_client",
            return_value=mocked_client,
        ):
            await extract_payload_from_uploads(
                [
                    UploadedFilePayload(
                        filename="notarial-register.txt",
                        content_type="text/plain",
                        raw=b"synthetic",
                    )
                ]
            )

        create.assert_called_once()
        upstream_payload = str(create.call_args.kwargs["input"])
        self.assertIn("Synthetic Target GmbH", upstream_payload)
        self.assertNotIn("Passport No", upstream_payload)
        self.assertNotIn("P1234567", upstream_payload)

    async def test_single_page_identity_and_ownership_mix_fails_closed_without_provider(self) -> None:
        plan = _plan(
            "mixed-sensitive.txt",
            "Passport No P1234567\nGesellschafter: Synthetic Owner 100 %",
        )
        upstream_single = AsyncMock()
        upstream_chunked = AsyncMock()
        registry = AsyncMock(side_effect=lambda payload: payload)

        with patch(
            "services.extraction_service.route_uploaded_file",
            return_value=plan,
        ), patch(
            "services.extraction_service.process_single_document_call",
            new=upstream_single,
        ), patch(
            "services.extraction_service.process_chunked_document_call",
            new=upstream_chunked,
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            payload = await extract_payload_from_uploads(
                [UploadedFilePayload(filename="mixed-sensitive.txt", content_type="text/plain", raw=b"synthetic")]
            )

        upstream_single.assert_not_awaited()
        upstream_chunked.assert_not_awaited()
        registry.assert_not_awaited()
        self.assertTrue(payload["partial"])
        self.assertTrue(
            any(error.get("type") == "minimization_starvation" for error in payload["processing_errors"])
        )

    def test_legacy_target_without_scope_id_does_not_break_dossier_summary(self) -> None:
        payload = _build_multi_target_corporate_payload(
            document_payloads=[],
            documents=[],
            targets=[
                {
                    "target_entity_id": "company_legacy_synthetic_gmbh",
                    "source_document_ids": [],
                    "entities": [
                        {
                            "id": "company_legacy_synthetic_gmbh",
                            "type": "company",
                            "name": "Legacy Synthetic GmbH",
                        }
                    ],
                }
            ],
        )

        self.assertEqual(payload["dossier"]["target_scope_ids"], [])

    def test_processing_error_downgrades_scoped_quality_without_losing_existing_flags(self) -> None:
        quality = _merge_quality_flags(
            {
                "confidence": "high",
                "degraded_mode": False,
                "degraded_reasons": ["existing_reason"],
                "evidence_strength": "strong",
                "evidence_coverage": "complete",
                "ambiguity_flags": ["existing_flag"],
                "confidence_dimensions": {"overall_confidence": "high"},
            },
            degraded={"failure_categories": ["upstream_availability"]},
            processing_errors=[
                {
                    "type": "upstream_unavailable",
                    "failure_category": "upstream_availability",
                }
            ],
        )

        self.assertEqual(quality["confidence"], "low")
        self.assertTrue(quality["degraded_mode"])
        self.assertEqual(quality["evidence_strength"], "weak")
        self.assertEqual(quality["evidence_coverage"], "partial")
        self.assertEqual(
            quality["degraded_reasons"],
            ["existing_reason", "upstream_availability"],
        )
        self.assertEqual(quality["ambiguity_flags"], ["existing_flag"])
        self.assertEqual(quality["confidence_dimensions"]["overall_confidence"], "low")

    async def _extract(
        self,
        plans: dict[str, FileIngestionPlan],
        results: dict[str, ChunkExtractionResult],
    ) -> tuple[dict, AsyncMock]:
        uploads = [
            UploadedFilePayload(filename=filename, content_type="text/plain", raw=b"synthetic")
            for filename in plans
        ]
        registry = AsyncMock(side_effect=lambda payload: payload)

        def deterministic_result(plan: FileIngestionPlan):
            source_file = plan.segments[0].source_file
            return results[source_file], True, []

        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=deterministic_result,
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            payload = await extract_payload_from_uploads(uploads)

        return payload, registry

    def test_target_candidate_prefers_exact_id_over_same_name_with_conflicting_registration(self) -> None:
        quality = {
            "confidence": "high",
            "degraded_mode": False,
            "degraded_reasons": [],
            "evidence_strength": "strong",
            "evidence_coverage": "complete",
            "ambiguity_flags": [],
            "confidence_dimensions": {},
        }
        entities = [
            {
                "id": "wrong-company",
                "type": "company",
                "name": "Same Synthetic GmbH",
                "registration_number": "FN 222222 b",
                "jurisdiction": "AT",
                "confidence": "high",
            },
            {
                "id": "correct-company",
                "type": "company",
                "name": "Same Synthetic GmbH",
                "registration_number": "FN 111111 a",
                "jurisdiction": "AT",
                "confidence": "high",
            },
        ]
        document_payload = {
            "entities": entities,
            "relationships": [],
            "graph": {
                "target_entity_id": "correct-company",
                "relationship_resolution_confidence": "high",
            },
            "quality": quality,
        }
        target = {
            "target_entity_id": "correct-company",
            "target_scope_id": "document_0001::correct-company",
            "source_document_ids": ["document_0001"],
            "entities": entities,
            "relationships": [],
            "graph": {"target_entity_id": "correct-company"},
            "ubo_analysis": {},
            "quality": quality,
            "registry_subject": None,
        }
        document = {
            "source_document_id": "document_0001",
            "target_entity_ids": [],
            "target_scope_ids": [],
            "quality": quality,
            "processing_errors": [],
        }

        payload = _build_multi_target_corporate_payload(
            document_payloads=[
                {
                    "source_document_id": "document_0001",
                    "payload": document_payload,
                }
            ],
            documents=[document],
            targets=[target],
        )

        candidate = payload["graph"]["target_candidates"][0]
        referenced = next(
            entity for entity in payload["entities"] if entity["id"] == candidate["entity_id"]
        )
        self.assertEqual(candidate["entity_id"], "document_0001::correct-company")
        self.assertEqual(referenced["registration_number"], "FN 111111 a")

    def test_target_candidate_rejects_ambiguous_name_only_fallback(self) -> None:
        quality = {
            "confidence": "low",
            "degraded_mode": True,
            "evidence_strength": "weak",
            "evidence_coverage": "partial",
            "ambiguity_flags": ["target_entity:ambiguous"],
            "confidence_dimensions": {},
        }
        document_entities = [
            {"id": "first-company", "type": "company", "name": "Same Synthetic GmbH"},
            {"id": "second-company", "type": "company", "name": "Same Synthetic GmbH"},
        ]
        document_payload = {
            "entities": document_entities,
            "relationships": [],
            "graph": {"target_entity_id": None},
            "quality": quality,
        }
        detached_target = {
            "target_entity_id": "detached-target",
            "target_scope_id": "document_0001::detached-target",
            "source_document_ids": ["document_0001"],
            "entities": [
                {
                    "id": "detached-target",
                    "type": "company",
                    "name": "Same Synthetic GmbH",
                }
            ],
            "relationships": [],
            "graph": {"target_entity_id": "detached-target"},
            "ubo_analysis": {},
            "quality": quality,
            "registry_subject": None,
        }

        payload = _build_multi_target_corporate_payload(
            document_payloads=[
                {"source_document_id": "document_0001", "payload": document_payload}
            ],
            documents=[{"source_document_id": "document_0001"}],
            targets=[detached_target],
            target_resolution_status="ambiguous",
        )

        self.assertEqual(payload["graph"]["target_candidates"], [])

    async def test_exact_registration_groups_company_rename_as_one_resolved_target(self) -> None:
        async def extract_in_order(filenames: list[str]) -> tuple[dict, AsyncMock]:
            return await self._extract(
                {filename: _plan(filename) for filename in filenames},
                {
                    "old-name.txt": _resolved_result(
                        "Old Name GmbH",
                        "Owner One",
                        registration_number="FN 123456 a",
                    ),
                    "new-name.txt": _resolved_result(
                        "New Name GmbH",
                        "Owner Two",
                        registration_number="FN 123456 a",
                    ),
                },
            )

        forward, forward_registry = await extract_in_order(["old-name.txt", "new-name.txt"])
        reverse, reverse_registry = await extract_in_order(["new-name.txt", "old-name.txt"])

        forward_target = forward["corporate_result"]["targets"][0]
        reverse_target = reverse["corporate_result"]["targets"][0]
        # Public entity IDs are intentionally scoped to one extraction
        # dossier.  Identity continuity across two requests comes from the
        # registration number and aliases, not a reusable personal-data hash.
        self.assertNotEqual(forward_target["target_entity_id"], reverse_target["target_entity_id"])
        self.assertRegex(
            forward_target["target_entity_id"],
            r"^entity_company_[0-9a-f]{24}$",
        )
        self.assertRegex(
            reverse_target["target_entity_id"],
            r"^entity_company_[0-9a-f]{24}$",
        )
        self.assertEqual(
            forward_target["graph"]["target_entity_id"],
            forward_target["target_entity_id"],
        )
        self.assertEqual(
            reverse_target["graph"]["target_entity_id"],
            reverse_target["target_entity_id"],
        )
        self.assertEqual(
            forward_target["ubo_analysis"]["target_entity"],
            reverse_target["ubo_analysis"]["target_entity"],
        )
        self.assertEqual(forward_target["ubo_analysis"]["target_entity"], "New Name GmbH")
        self.assertEqual(
            {alias["name"]: alias["source_document_id"] for alias in forward_target["aliases"]},
            {"Old Name GmbH": "document_0001", "New Name GmbH": "document_0002"},
        )
        self.assertEqual(
            {alias["name"]: alias["source_document_id"] for alias in reverse_target["aliases"]},
            {"New Name GmbH": "document_0001", "Old Name GmbH": "document_0002"},
        )
        for payload in (forward, reverse):
            corporate = payload["corporate_result"]
            target = corporate["targets"][0]
            self.assertEqual(corporate["graph"]["target_resolution_status"], "resolved")
            self.assertEqual(len(corporate["targets"]), 1)
            self.assertEqual(
                target["source_document_ids"],
                ["document_0001", "document_0002"],
            )
            self.assertEqual(
                {alias["name"] for alias in target["aliases"]},
                {"New Name GmbH", "Old Name GmbH"},
            )
            self.assertTrue(all(alias["source_document_id"] for alias in target["aliases"]))
            target_entity = next(
                entity
                for entity in target["entities"]
                if entity["id"] == target["target_entity_id"]
            )
            self.assertEqual(target_entity["name"], "New Name GmbH")
            ownership_edges = [
                relationship
                for relationship in target["relationships"]
                if relationship["type"] == "owns"
            ]
            self.assertEqual(len(ownership_edges), 2)
            self.assertTrue(
                all(relationship["to"] == "New Name GmbH" for relationship in ownership_edges)
            )
            self.assertTrue(
                all(
                    relationship["to_entity_id"] == target["target_entity_id"]
                    for relationship in ownership_edges
                )
            )
            self.assertEqual(corporate["dossier"]["unresolved_source_document_ids"], [])
            ExtractionResultContract.model_validate(payload)
        forward_registry.assert_awaited_once()
        reverse_registry.assert_awaited_once()

    async def test_empty_corporate_document_remains_visible_next_to_identity_result(self) -> None:
        identity_plan = FileIngestionPlan(
            pipeline="text",
            segments=[
                DocumentSegment(
                    source_file="identity.txt",
                    page=1,
                    text="Passport No P1234567\nP<AUTEXAMPLE<<ALICE<<<<<<<<<<<<<<<<<<<<",
                )
            ],
            visual_pages=[],
            relevant_segments=[],
            document_class="identity_document",
        )
        identity_result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="identity-person",
                    entity_type="person",
                    name="ALICE EXAMPLE",
                    canonical_name="alice example",
                    jurisdiction="AUT",
                    evidence_text="P<AUTEXAMPLE<<ALICE<<<<<<<<<<<<<<<<<<<<",
                    confidence="high",
                ),
                Entity(
                    entity_id="identity-document",
                    entity_type="document",
                    name="Passport P1234567",
                    canonical_name="passport p1234567",
                    jurisdiction="AUT",
                    registration_number="P1234567",
                    evidence_text="Passport No P1234567",
                    confidence="high",
                ),
            ],
            relationships=[],
            ambiguities=[],
        )

        payload, registry = await self._extract(
            {
                "empty-corporate.pdf": _empty_corporate_plan(),
                "identity.txt": identity_plan,
            },
            {"identity.txt": identity_result},
        )

        self.assertEqual(payload["document_result_type"], "mixed")
        corporate = payload["corporate_result"]
        self.assertEqual(corporate["graph"]["target_resolution_status"], "unresolved")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0001"],
        )
        self.assertIsNotNone(payload["identity_result"])
        ExtractionResultContract.model_validate(payload)

        injected_target = copy.deepcopy(payload)
        injected_target["graph"]["target_entity_id"] = "fabricated-global-target"
        with self.assertRaisesRegex(ValidationError, "global target"):
            ExtractionResultContract.model_validate(injected_target)

        injected_ubo = copy.deepcopy(payload)
        injected_ubo["ubo_analysis"] = {
            "target_entity": "Fabricated Global Target",
            "ownership_ubos": [{"person_name": "Fabricated Owner"}],
        }
        with self.assertRaisesRegex(ValidationError, "global UBO"):
            ExtractionResultContract.model_validate(injected_ubo)

        duplicated_facts = copy.deepcopy(payload)
        duplicated_facts["entities"] = [{"id": "fabricated-root-entity"}]
        with self.assertRaisesRegex(ValidationError, "duplicate corporate facts"):
            ExtractionResultContract.model_validate(duplicated_facts)
        registry.assert_not_awaited()

    async def test_empty_corporate_document_remains_visible_next_to_other_result(self) -> None:
        other_segment = DocumentSegment(
            source_file="other.txt",
            page=1,
            text="Synthetic narrative entity",
        )
        other_plan = FileIngestionPlan(
            pipeline="text",
            segments=[other_segment],
            visual_pages=[],
            relevant_segments=[other_segment],
            document_class="generic_unstructured_document",
        )
        other_result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="other-entity",
                    entity_type="document",
                    name="Synthetic Narrative Record",
                    canonical_name="synthetic narrative record",
                    evidence_text="Synthetic narrative entity",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        payload, registry = await self._extract(
            {
                "empty-corporate.pdf": _empty_corporate_plan(),
                "other.txt": other_plan,
            },
            {"other.txt": other_result},
        )

        self.assertEqual(payload["document_result_type"], "mixed")
        self.assertIsNotNone(payload["other_result"])
        corporate = payload["corporate_result"]
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0001"],
        )
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertIsNone(payload["graph"]["target_entity_id"])
        self.assertNotIn("registry_check", corporate)
        registry.assert_not_awaited()
        ExtractionResultContract.model_validate(payload)

    async def test_unexpected_parser_failure_is_scoped_and_later_document_survives(self) -> None:
        plans = {
            "broken.txt": _plan("broken.txt"),
            "valid.txt": _plan("valid.txt"),
        }
        valid_result = _resolved_result(
            "Surviving Synthetic GmbH",
            "Surviving Owner",
            registration_number="FN 654321 b",
        )
        calls = 0

        def deterministic_result(_plan_value: FileIngestionPlan):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("secret extracted payload must not escape")
            return valid_result, True, []

        registry = AsyncMock(side_effect=lambda value: value)
        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=deterministic_result,
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            payload = await extract_payload_from_uploads(
                [
                    UploadedFilePayload(filename="broken.txt", content_type="text/plain", raw=b"broken"),
                    UploadedFilePayload(filename="valid.txt", content_type="text/plain", raw=b"valid"),
                ]
            )

        self.assertTrue(payload["partial"])
        self.assertEqual(len(payload["corporate_result"]["targets"]), 1)
        self.assertEqual(payload["processing_errors"][0]["source_document_id"], "document_0001")
        self.assertEqual(payload["processing_errors"][0]["type"], "local_processing_failure")
        self.assertNotIn("secret extracted payload", str(payload["processing_errors"]))
        registry.assert_awaited_once()

    def test_sync_preflight_skips_broken_route_and_still_detects_later_async_document(self) -> None:
        chart_plan = FileIngestionPlan(
            pipeline="vision",
            segments=[],
            visual_pages=[],
            relevant_segments=[],
            document_class="organigram_or_structure_chart",
        )

        def route(_raw: bytes, filename: str, _content_type: str) -> FileIngestionPlan:
            if filename == "broken.pdf":
                raise RuntimeError("secret route payload must not escape")
            return chart_plan

        with patch("services.extraction_service.route_uploaded_file", side_effect=route):
            requires_async, filename = _requires_async_job_processing(
                [
                    UploadedFilePayload(filename="broken.pdf", content_type="application/pdf", raw=b"broken"),
                    UploadedFilePayload(filename="chart.pdf", content_type="application/pdf", raw=b"chart"),
                ]
            )

        self.assertTrue(requires_async)
        self.assertEqual(filename, "chart.pdf")

    async def test_route_failure_is_unresolved_and_later_document_survives(self) -> None:
        valid_plan = _plan("valid.txt")
        valid_result = _resolved_result(
            "Surviving Route GmbH",
            "Surviving Owner",
            registration_number="FN 654321 b",
        )

        def route(_raw: bytes, filename: str, _content_type: str) -> FileIngestionPlan:
            if filename == "broken.pdf":
                raise RuntimeError("secret routed document text must not escape")
            return valid_plan

        registry = AsyncMock(side_effect=lambda value: value)
        uploads = [
            UploadedFilePayload(filename="broken.pdf", content_type="application/pdf", raw=b"broken"),
            UploadedFilePayload(filename="valid.txt", content_type="text/plain", raw=b"valid"),
        ]
        with patch("services.extraction_service.route_uploaded_file", side_effect=route), patch(
            "services.extraction_service.build_deterministic_document_facts",
            return_value=(valid_result, True, []),
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            requires_async, blocking_filename = _requires_async_job_processing(uploads)
            self.assertFalse(requires_async)
            self.assertIsNone(blocking_filename)
            payload = await extract_payload_from_uploads(uploads)

        self._assert_isolated_ingestion_failure(
            payload,
            registry,
            forbidden_text="secret routed document text",
        )

    async def test_context_failure_is_unresolved_and_later_document_survives(self) -> None:
        plans = {
            "broken.txt": _plan("broken.txt"),
            "valid.txt": _plan("valid.txt"),
        }
        valid_result = _resolved_result(
            "Surviving Context GmbH",
            "Surviving Owner",
            registration_number="FN 654321 b",
        )

        def attach_context(plan: FileIngestionPlan, *, source_document_id: str) -> None:
            if source_document_id == "document_0001":
                raise RuntimeError("secret context payload must not escape")
            _apply_document_context(plan, source_document_id=source_document_id)

        registry = AsyncMock(side_effect=lambda value: value)
        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service._apply_document_context",
            side_effect=attach_context,
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            return_value=(valid_result, True, []),
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            payload = await extract_payload_from_uploads(
                [
                    UploadedFilePayload(filename="broken.txt", content_type="text/plain", raw=b"broken"),
                    UploadedFilePayload(filename="valid.txt", content_type="text/plain", raw=b"valid"),
                ]
            )

        self._assert_isolated_ingestion_failure(
            payload,
            registry,
            forbidden_text="secret context payload",
        )

    def _assert_isolated_ingestion_failure(
        self,
        payload: dict,
        registry: AsyncMock,
        *,
        forbidden_text: str,
    ) -> None:
        self.assertTrue(payload["partial"])
        self.assertEqual(payload["document_result_type"], "corporate")
        corporate = payload["corporate_result"]
        self.assertEqual(corporate["graph"]["target_resolution_status"], "ambiguous")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(len(corporate["targets"]), 1)
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0001"],
        )
        failed_document = corporate["documents"][0]
        self.assertEqual(failed_document["source_document_id"], "document_0001")
        self.assertEqual(failed_document["document_class"], "unresolved_corporate_document")
        self.assertEqual(failed_document["pipeline"], "unresolved")
        self.assertEqual(failed_document["processing_errors"][0]["type"], "local_processing_failure")
        self.assertNotIn(forbidden_text, str(payload["processing_errors"]))
        self.assertNotIn("registry_check", corporate)
        registry.assert_awaited_once()
        ExtractionResultContract.model_validate(payload)

    async def test_document_quality_uses_identity_component_in_mixed_dossier(self) -> None:
        identity_plan = FileIngestionPlan(
            pipeline="text",
            segments=[
                DocumentSegment(
                    source_file="identity.txt",
                    page=1,
                    text="Passport No X1234567\nP<AUTSAMPLE<<ALICE<ZZZZZZZZZZZZZZZZZZZZ",
                )
            ],
            visual_pages=[],
            relevant_segments=[],
            document_class="identity_document",
        )
        identity_result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="noisy-person",
                    entity_type="person",
                    name="ALICE ZZZZZZZZZZZZZZZZZZZZ SAMPLE",
                    canonical_name="alice zzzzzzzzzzzzzzzzzzzz sample",
                    jurisdiction="AUT",
                    evidence_text="P<AUTSAMPLE<<ALICE<ZZZZZZZZZZZZZZZZZZZZ",
                    confidence="high",
                ),
                Entity(
                    entity_id="identity-document",
                    entity_type="document",
                    name="Passport X1234567",
                    canonical_name="passport x1234567",
                    jurisdiction="AUT",
                    registration_number="X1234567",
                    evidence_text="Passport No X1234567",
                    confidence="high",
                ),
            ],
            relationships=[],
            ambiguities=[],
        )
        payload, _registry = await self._extract(
            {
                "company.txt": _plan("company.txt"),
                "identity.txt": identity_plan,
            },
            {
                "company.txt": _resolved_result(
                    "Quality Synthetic GmbH",
                    "Quality Owner",
                    registration_number="FN 112233 c",
                ),
                "identity.txt": identity_result,
            },
        )

        identity_document = next(
            document
            for document in payload["corporate_result"]["documents"]
            if document["source_document_id"] == "document_0002"
        )
        self.assertEqual(payload["identity_result"]["quality"]["confidence"], "low")
        self.assertEqual(identity_document["quality"]["confidence"], "low")
        self.assertIn("identity_holder_name:ocr_suspected", identity_document["quality"]["ambiguity_flags"])

    async def test_document_and_mixed_quality_use_weak_other_component(self) -> None:
        other_segment = DocumentSegment(
            source_file="other.txt",
            page=1,
            text="Uncertain synthetic narrative",
        )
        other_plan = FileIngestionPlan(
            pipeline="text",
            segments=[other_segment],
            visual_pages=[],
            relevant_segments=[other_segment],
            document_class="generic_unstructured_document",
        )
        other_result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="uncertain-other",
                    entity_type="document",
                    name="Uncertain Synthetic Narrative",
                    canonical_name="uncertain synthetic narrative",
                    evidence_text="Uncertain synthetic narrative",
                    confidence="low",
                )
            ],
            relationships=[],
            ambiguities=["other_component:uncertain"],
        )

        payload, _registry = await self._extract(
            {
                "company.txt": _plan("company.txt"),
                "other.txt": other_plan,
            },
            {
                "company.txt": _resolved_result(
                    "Quality Synthetic GmbH",
                    "Quality Owner",
                    registration_number="FN 112233 c",
                ),
                "other.txt": other_result,
            },
        )

        other_document = next(
            document
            for document in payload["corporate_result"]["documents"]
            if document["source_document_id"] == "document_0002"
        )
        self.assertEqual(payload["other_result"]["quality"]["confidence"], "low")
        self.assertEqual(other_document["quality"]["confidence"], "low")
        self.assertEqual(payload["quality"]["confidence"], "low")

    async def test_two_ambiguous_documents_never_create_global_target_or_ubo(self) -> None:
        filenames = ("ambiguous-one.txt", "ambiguous-two.txt")
        plans = {filename: _plan(filename) for filename in filenames}
        results = {
            filenames[0]: _ambiguous_result(
                "Common Synthetic GmbH",
                "First Independent GmbH",
                "Manager One",
                "Manager Two",
            ),
            filenames[1]: _ambiguous_result(
                "Common Synthetic GmbH",
                "Second Independent GmbH",
                "Manager Three",
                "Manager Four",
            ),
        }

        payload, registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]

        self.assertEqual(corporate["graph"]["target_resolution_status"], "unresolved")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(corporate["ubo_analysis"]["ownership_ubos"], [])
        self.assertEqual(corporate["ubo_analysis"]["fallback_ubos"], [])
        self.assertEqual(corporate["targets"], [])
        self.assertEqual(len(corporate["entities"]), 8)
        self.assertEqual(len(corporate["relationships"]), 4)
        self.assertEqual(
            set(corporate["dossier"]["unresolved_source_document_ids"]),
            {"document_0001", "document_0002"},
        )
        self.assertTrue(all(entity["scope"] == "document" for entity in corporate["entities"]))
        registry.assert_not_awaited()

    async def test_resolved_plus_ambiguous_document_is_globally_ambiguous_without_data_loss(self) -> None:
        plans = {
            "resolved.txt": _plan("resolved.txt"),
            "ambiguous.txt": _plan("ambiguous.txt"),
        }
        results = {
            "resolved.txt": _resolved_result("Resolved Synthetic GmbH", "Resolved Owner"),
            "ambiguous.txt": _ambiguous_result(
                "Ambiguous Common GmbH",
                "Ambiguous Other GmbH",
                "Ambiguous Manager One",
                "Ambiguous Manager Two",
            ),
        }

        payload, registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]

        self.assertEqual(corporate["graph"]["target_resolution_status"], "ambiguous")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(len(corporate["targets"]), 1)
        self.assertEqual(len(corporate["entities"]), 6)
        self.assertEqual(len(corporate["relationships"]), 3)
        self.assertIn("Ambiguous Common GmbH", {entity["name"] for entity in corporate["entities"]})
        self.assertIn("Ambiguous Other GmbH", {entity["name"] for entity in corporate["entities"]})
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0002"],
        )
        registry.assert_awaited_once()

    async def test_resolved_target_plus_empty_corporate_document_stays_ambiguous(self) -> None:
        plans = {
            "resolved.txt": _plan("resolved.txt"),
            "empty.pdf": _empty_corporate_plan(),
        }
        results = {
            "resolved.txt": _resolved_result(
                "Resolved Synthetic GmbH",
                "Resolved Owner",
                registration_number="FN 123456 a",
            ),
        }

        payload, registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]
        empty_document = next(
            document
            for document in corporate["documents"]
            if document["source_document_id"] == "document_0002"
        )

        self.assertEqual(corporate["graph"]["target_resolution_status"], "ambiguous")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(len(corporate["targets"]), 1)
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0002"],
        )
        self.assertEqual(len(corporate["documents"]), 2)
        self.assertEqual(empty_document["processing_errors"][0]["type"], "content_insufficiency")
        self.assertEqual(empty_document["quality"]["confidence"], "low")
        self.assertTrue(payload["partial"])
        registry.assert_awaited_once()

    async def test_empty_corporate_document_remains_unresolved_in_multi_target_dossier(self) -> None:
        plans = {
            "first.txt": _plan("first.txt"),
            "empty.pdf": _empty_corporate_plan(),
            "second.txt": _plan("second.txt"),
        }
        results = {
            "first.txt": _resolved_result(
                "First Synthetic GmbH",
                "First Owner",
                registration_number="FN 111111 a",
            ),
            "second.txt": _resolved_result(
                "Second Synthetic GmbH",
                "Second Owner",
                registration_number="FN 222222 b",
            ),
        }

        payload, registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]

        self.assertEqual(corporate["graph"]["target_resolution_status"], "multiple_targets")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(len(corporate["targets"]), 2)
        self.assertEqual(len(corporate["documents"]), 3)
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0002"],
        )
        registry.assert_awaited_once()

    async def test_empty_and_ambiguous_corporate_documents_remain_unresolved(self) -> None:
        plans = {
            "ambiguous.txt": _plan("ambiguous.txt"),
            "empty.pdf": _empty_corporate_plan(),
        }
        results = {
            "ambiguous.txt": _ambiguous_result(
                "Ambiguous Common GmbH",
                "Ambiguous Other GmbH",
                "Ambiguous Manager One",
                "Ambiguous Manager Two",
            ),
        }

        payload, registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]

        self.assertEqual(corporate["graph"]["target_resolution_status"], "unresolved")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["targets"], [])
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0001", "document_0002"],
        )
        registry.assert_not_awaited()

    async def test_single_empty_corporate_upload_preserves_legacy_bad_request(self) -> None:
        upload = UploadedFilePayload(
            filename="empty.pdf",
            content_type="application/pdf",
            raw=b"synthetic",
        )
        registry = AsyncMock()

        with patch(
            "services.extraction_service.route_uploaded_file",
            return_value=_empty_corporate_plan(),
        ), patch(
            "services.extraction_service.build_deterministic_document_facts"
        ) as deterministic_parser, patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            with self.assertRaises(HTTPException) as raised:
                await extract_payload_from_uploads([upload])

        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.detail, "No extractable content found in uploaded files.")
        deterministic_parser.assert_not_called()
        registry.assert_not_awaited()

    async def test_grouped_alias_target_candidate_references_dossier_entity(self) -> None:
        plans = {
            "alias-one.txt": _plan("alias-one.txt"),
            "alias-two.txt": _plan("alias-two.txt"),
            "other-target.txt": _plan("other-target.txt"),
        }
        results = {
            "alias-one.txt": _resolved_result(
                "Acme GmbH",
                "Alias Owner",
                registration_number="FN 123456 a",
            ),
            "alias-two.txt": _resolved_result(
                "ACME GesmbH",
                "Alias Owner",
                registration_number="FN 123456 a",
            ),
            "other-target.txt": _resolved_result(
                "Other Target GmbH",
                "Other Owner",
                registration_number="FN 654321 b",
            ),
        }

        payload, registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]
        candidates = corporate["graph"]["target_candidates"]
        dossier_entity_ids = {entity["id"] for entity in corporate["entities"]}

        self.assertEqual(len(corporate["targets"]), 2)
        self.assertEqual(len(candidates), 2)
        self.assertTrue(all(candidate["entity_id"] for candidate in candidates))
        self.assertTrue(all(candidate["entity_id"] in dossier_entity_ids for candidate in candidates))
        grouped_candidate = next(
            candidate for candidate in candidates if candidate["registration_number"] == "FN 123456 a"
        )
        self.assertEqual(
            set(grouped_candidate["source_document_ids"]),
            {"document_0001", "document_0002"},
        )
        registry.assert_awaited_once()

    async def test_same_name_targets_have_unique_additive_scope_ids(self) -> None:
        plans = {
            "same-name-one.txt": _plan("same-name-one.txt"),
            "same-name-two.txt": _plan("same-name-two.txt"),
        }
        results = {
            "same-name-one.txt": _resolved_result(
                "Same Name Synthetic GmbH",
                "First Owner",
                registration_number="FN 111111 a",
            ),
            "same-name-two.txt": _resolved_result(
                "Same Name Synthetic GmbH",
                "Second Owner",
                registration_number="FN 222222 b",
            ),
        }

        payload, _registry = await self._extract(plans, results)
        corporate = payload["corporate_result"]
        target_scope_ids = {target["target_scope_id"] for target in corporate["targets"]}

        self.assertEqual(len(corporate["targets"]), 2)
        # Same display names with conflicting registrations are distinct
        # entities and therefore receive distinct opaque IDs in one dossier.
        self.assertEqual(len({target["target_entity_id"] for target in corporate["targets"]}), 2)
        self.assertEqual(len(target_scope_ids), 2)
        self.assertTrue(
            target_scope_ids.issubset({entity["id"] for entity in corporate["entities"]})
        )
        self.assertEqual(set(corporate["dossier"]["target_scope_ids"]), target_scope_ids)
        self.assertEqual(
            {candidate["target_scope_id"] for candidate in corporate["graph"]["target_candidates"]},
            target_scope_ids,
        )
        self.assertTrue(
            all(len(document["target_scope_ids"]) == 1 for document in corporate["documents"])
        )

    async def test_same_registration_role_relationship_ids_are_unique_within_target(self) -> None:
        plans = {
            "role-one.txt": _plan("role-one.txt"),
            "role-two.txt": _plan("role-two.txt"),
        }
        role_results = {}
        for filename in plans:
            role_results[filename] = ChunkExtractionResult(
                entities=[
                    _company("Role Target GmbH", registration_number="FN 333333 c"),
                    _person("Shared Manager").model_copy(
                        update={"evidence_text": "Shared Manager, geb. 01.01.1980"}
                    ),
                ],
                relationships=[
                    _relationship(
                        "Shared Manager",
                        "Role Target GmbH",
                        relationship_type="managing_director_of",
                        index=1,
                    )
                ],
                ambiguities=[],
            )

        payload, _registry = await self._extract(plans, role_results)
        target = payload["corporate_result"]["targets"][0]
        relationship_ids = [relationship["id"] for relationship in target["relationships"]]
        entity_ids = {entity["id"] for entity in target["entities"]}

        self.assertEqual(len(relationship_ids), 2)
        self.assertEqual(len(set(relationship_ids)), 2)
        self.assertEqual(
            {relationship["source_document_id"] for relationship in target["relationships"]},
            {"document_0001", "document_0002"},
        )
        self.assertTrue(
            all(
                relationship["from_entity_id"] in entity_ids
                and relationship["to_entity_id"] in entity_ids
                for relationship in target["relationships"]
            )
        )

    def test_provenance_spoofing_is_rebound_to_local_document_and_evidence_page(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="entity-spoofed",
                    entity_type="company",
                    name="Synthetic Provenance GmbH",
                    canonical_name="synthetic provenance gmbh",
                    source_document_id="document_9999",
                    source_file="forged.pdf",
                    page=77,
                    evidence_text="Synthetic Provenance GmbH local entity evidence on page two",
                    extraction_method="untrusted_method",
                    evidence_references=[
                        EvidenceReference(
                            source_document_id="document_8888",
                            source_file="other.pdf",
                            page=88,
                            evidence_text="Synthetic Provenance GmbH local entity evidence on page two",
                            extraction_method="untrusted_reference_method",
                        ),
                        EvidenceReference(
                            source_document_id="document_7777",
                            source_file="unrelated.pdf",
                            page=99,
                            evidence_text="Evidence not present in the local document",
                            extraction_method="untrusted_reference_method",
                        ),
                    ],
                    confidence="high",
                )
            ],
            relationships=[
                Relationship(
                    relationship_id="relationship-spoofed",
                    from_entity_name="Local Actor",
                    to_entity_name="Synthetic Provenance GmbH",
                    relationship_type="managing_director_of",
                    ownership_percent=None,
                    ownership_basis="unknown",
                    source_document_id="document_9999",
                    source_file="forged.pdf",
                    page=77,
                    evidence_text="Local Actor manages Synthetic Provenance GmbH on page one",
                    extraction_method="untrusted_method",
                    confidence="high",
                )
            ],
            ambiguities=[],
        )
        segments = [
            DocumentSegment(
                source_file="local.pdf",
                page=1,
                text="Local Actor manages Synthetic Provenance GmbH on page one",
                source_document_id="document_0001",
            ),
            DocumentSegment(
                source_file="local.pdf",
                page=2,
                text="Synthetic Provenance GmbH local entity evidence on page two",
                source_document_id="document_0001",
            ),
        ]

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="local.pdf",
            segments=segments,
            fallback_method="llm_text",
        )

        entity = stamped.entities[0]
        relationship = stamped.relationships[0]
        self.assertEqual(entity.page, 2)
        self.assertEqual(relationship.page, 1)
        for fact in (entity, relationship):
            self.assertEqual(fact.source_document_id, "document_0001")
            self.assertEqual(fact.source_file, "local.pdf")
            self.assertEqual(fact.extraction_method, "llm_text")
            self.assertTrue(fact.evidence_references)
            self.assertTrue(
                all(reference.source_document_id == "document_0001" for reference in fact.evidence_references)
            )
            self.assertTrue(all(reference.source_file == "local.pdf" for reference in fact.evidence_references))
            self.assertTrue(all(reference.page in {1, 2} for reference in fact.evidence_references))
            self.assertTrue(all(reference.extraction_method == "llm_text" for reference in fact.evidence_references))
        self.assertNotIn(
            "Evidence not present in the local document",
            {reference.evidence_text for reference in entity.evidence_references},
        )

    def test_composite_evidence_uses_only_unambiguous_single_page_fallback(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="entity-composite-evidence",
                    entity_type="company",
                    name="Composite Evidence GmbH",
                    canonical_name="composite evidence gmbh",
                    page=99,
                    evidence_text="Combined parser fact assembled from separate fields",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )
        single_page = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="single-page.pdf",
            segments=[
                DocumentSegment(
                    source_file="single-page.pdf",
                    page=4,
                    text="Company name and register number are separate fields",
                )
            ],
            fallback_method="deterministic_parser",
        )
        multi_page = _stamp_result_document_provenance(
            result,
            source_document_id="document_0002",
            source_file="multi-page.pdf",
            segments=[
                DocumentSegment(source_file="multi-page.pdf", page=4, text="Company name"),
                DocumentSegment(source_file="multi-page.pdf", page=5, text="Register number"),
            ],
            fallback_method="deterministic_parser",
        )
        llm_single_page = _stamp_result_document_provenance(
            result,
            source_document_id="document_0003",
            source_file="single-page.pdf",
            segments=[
                DocumentSegment(
                    source_file="single-page.pdf",
                    page=4,
                    text="Company name and register number are separate fields",
                )
            ],
            fallback_method="llm_text",
        )

        self.assertEqual(single_page.entities[0].page, 4)
        self.assertEqual(single_page.entities[0].evidence_references[0].page, 4)
        self.assertIsNone(multi_page.entities[0].page)
        self.assertIsNone(multi_page.entities[0].evidence_references[0].page)
        self.assertEqual(llm_single_page.entities, [])
        self.assertIn("provenance:unbound_llm_entity_dropped", llm_single_page.ambiguities)

    def test_unbound_text_model_relationship_is_dropped(self) -> None:
        result = ChunkExtractionResult(
            entities=[],
            relationships=[
                Relationship(
                    relationship_id="fabricated-relationship",
                    from_entity_name="Synthetic Owner",
                    to_entity_name="Synthetic Target GmbH",
                    relationship_type="owns",
                    ownership_percent=100.0,
                    ownership_basis="direct",
                    evidence_text="Fabricated ownership evidence not in the document",
                    confidence="high",
                )
            ],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="local.pdf",
            segments=[
                DocumentSegment(
                    source_file="local.pdf",
                    page=1,
                    text="Unrelated local company header",
                )
            ],
            fallback_method="llm_text",
        )

        self.assertEqual(stamped.relationships, [])
        self.assertIn("provenance:unbound_llm_relationship_dropped", stamped.ambiguities)

    def test_bound_text_model_fact_survives_without_fabricated_page(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="bound-page-less-entity",
                    entity_type="company",
                    name="Bound Text GmbH",
                    canonical_name="bound text gmbh",
                    evidence_text="Bound Text GmbH",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="local.txt",
            segments=[
                DocumentSegment(
                    source_file="local.txt",
                    page=None,
                    text="Company: Bound Text GmbH",
                )
            ],
            fallback_method="llm_text",
        )

        self.assertEqual(len(stamped.entities), 1)
        self.assertEqual(stamped.entities[0].source_document_id, "document_0001")
        self.assertEqual(stamped.entities[0].source_file, "local.txt")
        self.assertIsNone(stamped.entities[0].page)
        self.assertEqual(stamped.entities[0].evidence_references[0].provenance_type, "source")

    def test_generic_local_headers_cannot_anchor_fabricated_model_claims(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="invented-company",
                    entity_type="company",
                    name="Invented Holdings GmbH",
                    canonical_name="invented holdings gmbh",
                    evidence_text="FIRMA",
                    confidence="high",
                )
            ],
            relationships=[
                Relationship(
                    relationship_id="invented-owner",
                    from_entity_name="Invented Person",
                    to_entity_name="Invented Holdings GmbH",
                    relationship_type="owns",
                    ownership_percent=100.0,
                    ownership_basis="direct",
                    evidence_text="GESELLSCHAFTER",
                    confidence="high",
                )
            ],
            ambiguities=[],
        )
        segments = [
            DocumentSegment(
                source_file="local.pdf",
                page=1,
                text=(
                    "FIRMA\nReal Company GmbH\n"
                    "GESELLSCHAFTER\nReal Person"
                ),
            )
        ]

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="local.pdf",
            segments=segments,
            fallback_method="llm_text",
        )

        self.assertEqual(stamped.entities, [])
        self.assertEqual(stamped.relationships, [])
        self.assertIn("provenance:unbound_llm_entity_dropped", stamped.ambiguities)
        self.assertIn("provenance:unbound_llm_relationship_dropped", stamped.ambiguities)

    def test_unbound_vision_and_hybrid_model_facts_are_dropped(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="fabricated-visual-entity",
                    entity_type="company",
                    name="Fabricated Visual GmbH",
                    canonical_name="fabricated visual gmbh",
                    evidence_text="Fabricated visual evidence absent from local text",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )
        segments = [
            DocumentSegment(
                source_file="local.pdf",
                page=1,
                text="Unrelated locally extracted page text",
            )
        ]

        for extraction_method in ("llm_vision", "llm_hybrid"):
            with self.subTest(extraction_method=extraction_method):
                stamped = _stamp_result_document_provenance(
                    result,
                    source_document_id="document_0001",
                    source_file="local.pdf",
                    segments=segments,
                    fallback_method=extraction_method,
                )

                self.assertEqual(stamped.entities, [])
                self.assertIn(
                    "provenance:unbound_llm_entity_dropped",
                    stamped.ambiguities,
                )

    async def test_hybrid_batch_partial_is_bound_and_cannot_be_restamped_as_native(self) -> None:
        bound_evidence = "Bound Owner owns Bound Target GmbH."
        raw_partial = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="bound-target",
                    entity_type="company",
                    name="Bound Target GmbH",
                    canonical_name="bound target gmbh",
                    evidence_text="Bound Target GmbH",
                    extraction_method="native_text",
                    confidence="high",
                ),
                Entity(
                    entity_id="bound-owner",
                    entity_type="person",
                    name="Bound Owner",
                    canonical_name="bound owner",
                    evidence_text="Bound Owner",
                    extraction_method="native_text",
                    confidence="high",
                ),
                Entity(
                    entity_id="fabricated-partial",
                    entity_type="company",
                    name="Fabricated Partial GmbH",
                    canonical_name="fabricated partial gmbh",
                    evidence_text="Fabricated evidence absent locally",
                    extraction_method="native_text",
                    confidence="high",
                ),
            ],
            relationships=[
                Relationship(
                    relationship_id="bound-owner-edge",
                    from_entity_name="Bound Owner",
                    to_entity_name="Bound Target GmbH",
                    relationship_type="owns",
                    ownership_basis="direct",
                    amount=999.0,
                    paid_amount=998.0,
                    currency="CHF",
                    amount_kind="subscribed_capital",
                    evidence_text=bound_evidence,
                    extraction_method="native_text",
                    confidence="high",
                )
            ],
            ambiguities=[],
        )
        failure = UpstreamServiceError(
            status_code=429,
            message="Synthetic rate limit",
            stage="entity_extraction",
            upstream_service="openai",
            error_kind="rate_limit",
            details="Synthetic safe detail",
            failure_category="rate_limit",
            retryable=True,
        )
        segments = [
            DocumentSegment(
                source_file="hybrid.pdf",
                page=1,
                text=bound_evidence,
                source_document_id="document_0001",
            )
        ]
        visual_pages = [
            VisualDocumentPage(
                source_file="hybrid.pdf",
                page=page,
                mime_type="image/png",
                data_url="data:image/png;base64,c3ludGhldGlj",
                source_document_id="document_0001",
            )
            for page in (1, 2)
        ]

        with patch(
            "services.extraction_service.execute_structured_extraction_call",
            new=AsyncMock(side_effect=[raw_partial, failure]),
        ):
            with self.assertRaises(UpstreamServiceError) as raised:
                await process_single_document_call(
                    segments,
                    visual_pages,
                    document_class="organigram_or_structure_chart",
                )

        partial = raised.exception.partial_result
        self.assertIsInstance(partial, ChunkExtractionResult)
        self.assertEqual(
            {entity.name for entity in partial.entities},
            {"Bound Owner", "Bound Target GmbH"},
        )
        # The quote contains a role marker but none of the model-supplied
        # capital values. It must remain an explicit negative regression: a
        # role-only edge could otherwise feed the UBO graph after economics are
        # stripped.
        self.assertEqual(partial.relationships, [])
        self.assertTrue(
            all(fact.extraction_method == "llm_hybrid" for fact in [*partial.entities, *partial.relationships])
        )
        self.assertTrue(
            all(fact.source_document_id == "document_0001" for fact in [*partial.entities, *partial.relationships])
        )
        self.assertIn("provenance:unbound_llm_entity_dropped", partial.ambiguities)
        self.assertIn(
            "provenance:unbound_llm_relationship_dropped",
            partial.ambiguities,
        )

        restamped = _stamp_result_document_provenance(
            partial,
            source_document_id="document_0001",
            source_file="hybrid.pdf",
            segments=segments,
            fallback_method="native_text",
            preserve_existing_method=True,
            trust_previously_stamped_local_pages=True,
        )
        self.assertTrue(
            all(fact.extraction_method == "llm_hybrid" for fact in [*restamped.entities, *restamped.relationships])
        )
        self.assertEqual(restamped.relationships, [])

    async def test_text_call_partial_is_evidence_bound_before_propagation(self) -> None:
        raw_partial = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="bound-text-partial",
                    entity_type="company",
                    name="Bound Text Partial GmbH",
                    canonical_name="BOUND TEXT PARTIAL GMBH",
                    evidence_text="Bound Text Partial GmbH",
                    extraction_method="native_text",
                    confidence="high",
                ),
                Entity(
                    entity_id="unbound-text-partial",
                    entity_type="company",
                    name="Unbound Text Partial GmbH",
                    canonical_name="unbound text partial gmbh",
                    evidence_text="Absent fabricated evidence",
                    extraction_method="native_text",
                    confidence="high",
                ),
            ],
            relationships=[],
            ambiguities=[],
        )
        failure = UpstreamServiceError(
            status_code=429,
            message="Synthetic rate limit",
            stage="entity_extraction",
            upstream_service="openai",
            error_kind="rate_limit",
            details="Synthetic safe detail",
            failure_category="rate_limit",
            retryable=True,
            partial_result=raw_partial,
        )
        segments = [
            DocumentSegment(
                source_file="text.txt",
                page=None,
                text="Company: Bound Text Partial GmbH",
                source_document_id="document_0001",
            )
        ]

        with patch(
            "services.extraction_service.execute_structured_extraction_call",
            new=AsyncMock(side_effect=failure),
        ):
            with self.assertRaises(UpstreamServiceError) as raised:
                await process_single_document_call(segments)

        partial = raised.exception.partial_result
        self.assertEqual([entity.name for entity in partial.entities], ["Bound Text Partial GmbH"])
        self.assertEqual(partial.entities[0].canonical_name, "bound text partial gmbh")
        self.assertEqual(partial.entities[0].extraction_method, "llm_text")
        self.assertEqual(partial.entities[0].source_document_id, "document_0001")
        self.assertIn("provenance:unbound_llm_entity_dropped", partial.ambiguities)

    def test_trusted_deterministic_stamp_preserves_valid_composite_page_only_when_explicit(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="entity-local-composite",
                    entity_type="company",
                    name="Local Composite GmbH",
                    canonical_name="local composite gmbh",
                    page=5,
                    evidence_text="Locally assembled company and register fields",
                    extraction_method="native_text",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )
        segments = [
            DocumentSegment(source_file="local.pdf", page=4, text="Company name"),
            DocumentSegment(source_file="local.pdf", page=5, text="Register number"),
        ]

        trusted = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="local.pdf",
            segments=segments,
            fallback_method="deterministic_parser",
            preserve_existing_method=True,
            trust_supplied_local_pages=True,
        )
        restamped = _stamp_result_document_provenance(
            trusted,
            source_document_id="document_0001",
            source_file="local.pdf",
            segments=segments,
            fallback_method="native_text",
            preserve_existing_method=True,
            trust_previously_stamped_local_pages=True,
        )

        self.assertEqual(trusted.entities[0].page, 5)
        self.assertEqual(trusted.entities[0].evidence_references[0].page, 5)
        self.assertEqual(restamped.entities[0].page, 5)
        self.assertEqual(restamped.entities[0].evidence_references[0].page, 5)

    def test_status_event_provenance_is_rebound_and_page_is_evidence_bound(self) -> None:
        long_evidence = "Synthetic Status GmbH dissolved status event evidence on page two " + ("x" * 900)
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="entity-status-spoofed",
                    entity_type="company",
                    name="Synthetic Status GmbH",
                    canonical_name="synthetic status gmbh",
                    evidence_text="Synthetic Status GmbH entity header on page one",
                    status_details=CompanyStatusDetails(
                        observed_statuses=["dissolved", "insolvency"],
                        events=[
                            CompanyStatusEvent(
                                status_type="lifecycle",
                                status="dissolved",
                                source_document_id="document_9999",
                                source_file="forged.pdf",
                                page=1,
                                evidence_text=long_evidence,
                                confidence="high",
                            ),
                            CompanyStatusEvent(
                                status_type="insolvency",
                                status="insolvency_opened",
                                source_document_id="document_8888",
                                source_file="other.pdf",
                                page=2,
                                evidence_text="Fabricated status evidence",
                                confidence="medium",
                            ),
                            CompanyStatusEvent(
                                status_type="lifecycle",
                                status="active",
                                source_document_id="document_7777",
                                source_file="unrelated.pdf",
                                page=1,
                                evidence_text="   ",
                                confidence="low",
                            ),
                        ],
                    ),
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )
        segments = [
            DocumentSegment(
                source_file="local.pdf",
                page=1,
                text="Synthetic Status GmbH entity header on page one",
                source_document_id="document_0001",
            ),
            DocumentSegment(
                source_file="local.pdf",
                page=2,
                text=long_evidence,
                source_document_id="document_0001",
            ),
        ]

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="local.pdf",
            segments=segments,
            fallback_method="llm_text",
        )

        events = stamped.entities[0].status_details.events
        self.assertEqual([event.page for event in events], [2])
        self.assertTrue(all(event.source_document_id == "document_0001" for event in events))
        self.assertTrue(all(event.source_file == "local.pdf" for event in events))
        self.assertEqual(len(events[0].evidence_text), 800)
        self.assertEqual(stamped.entities[0].status_details.observed_statuses, ["dissolved"])
        self.assertNotIn(
            "Fabricated status evidence",
            [event.evidence_text for event in events],
        )

    def test_trusted_deterministic_composite_status_event_keeps_its_local_page(self) -> None:
        event_evidence = (
            "Beschluss vom 10.02.2030 "
            "Eröffnung eines synthetischen Sanierungsverfahrens"
        )
        result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="entity-local-status",
                    entity_type="company",
                    name="Synthetic Status Target GmbH",
                    canonical_name="synthetic status target gmbh",
                    status="restructuring_without_self_administration",
                    status_details=CompanyStatusDetails(
                        observed_statuses=["restructuring_without_self_administration"],
                        events=[
                            CompanyStatusEvent(
                                status_type="insolvency",
                                status="restructuring_without_self_administration",
                                event_date="2030-02-10",
                                page=5,
                                evidence_text=event_evidence,
                                confidence="high",
                            )
                        ],
                        status_resolution="restructuring_without_self_administration",
                    ),
                    page=5,
                    evidence_text="Synthetic Status Target GmbH",
                    extraction_method="deterministic_parser",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )
        segments = [
            DocumentSegment(
                source_file="synthetic-status.pdf",
                source_document_id="document_0001",
                page=5,
                text=(
                    "Synthetic Status Target GmbH\n"
                    "Beschluss vom 10.02.2030\n"
                    "synthetisches Aktenzeichen\n"
                    "Eröffnung eines synthetischen Sanierungsverfahrens"
                ),
            )
        ]

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="synthetic-status.pdf",
            segments=segments,
            fallback_method="deterministic_parser",
            preserve_existing_method=True,
            trust_supplied_local_pages=True,
        )
        restamped = _stamp_result_document_provenance(
            stamped,
            source_document_id="document_0001",
            source_file="synthetic-status.pdf",
            segments=segments,
            fallback_method="native_text",
            preserve_existing_method=True,
            trust_previously_stamped_local_pages=True,
        )

        for local_result in (stamped, restamped):
            entity = local_result.entities[0]
            event = entity.status_details.events[0]
            matching_references = [
                reference
                for reference in entity.evidence_references
                if reference.evidence_text == event.evidence_text
            ]
            self.assertEqual(event.page, 5)
            self.assertEqual(event.source_document_id, "document_0001")
            self.assertEqual(len(matching_references), 1)
            self.assertEqual(matching_references[0].page, 5)
            self.assertEqual(
                matching_references[0].extraction_method,
                "deterministic_parser",
            )

        public_payload = build_response_payload(
            FinalUBOResult(
                entities=restamped.entities,
                relationships=[],
                ubo_analysis=UBOAnalysis(
                    target_entity=restamped.entities[0].name,
                ),
            ),
            public_id_key=b"synthetic-composite-status-key",
        )
        ExtractionResultContract.model_validate(
            {
                "document_result_type": "other",
                "other_result": {
                    "entities": public_payload["entities"],
                    "relationships": [],
                },
            }
        )

    def test_explicit_austrian_jurisdiction_rejects_german_registration_key(self) -> None:
        self.assertIsNone(
            _validated_registration_group_key(
                {"jurisdiction": "AT", "registration_number": "HRB 12345"}
            )
        )
        self.assertEqual(
            _validated_registration_group_key(
                {"jurisdiction": "AT", "registration_number": "FN 123456 a"}
            ),
            "at:fn123456a",
        )
        self.assertEqual(
            _validated_registration_group_key(
                {"jurisdiction": None, "registration_number": "HRB 12345"}
            ),
            "de:hrb12345",
        )


if __name__ == "__main__":
    unittest.main()
