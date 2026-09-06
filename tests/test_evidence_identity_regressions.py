"""Adversarial regressions for evidence assertions and dossier identity."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from api.response_schemas import ExtractionResultContract, project_public_extraction_result
from config.runtime import DocumentSegment
from domain.deduplication import (
    deduplicate_entities,
    merge_entities,
    merge_entity_pair,
    merge_relationship_pair,
)
from domain.target_resolution import resolve_company_entity
from schemas import ChunkExtractionResult, Entity, FinalUBOResult, Relationship
from services.extraction_service import (
    _align_grouped_target_aliases,
    _stamp_result_document_provenance,
)
from services.postprocess_service import (
    _build_target_candidates,
    build_fast_chart_partial_output,
    build_response_payload,
    post_process_final_output,
)
from services.relationship_service import merge_ownership_relationship_pair


def _entity(
    entity_id: str,
    entity_type: str,
    name: str,
    *,
    registration_number: str | None = None,
    source_document_id: str | None = None,
    source_file: str | None = None,
    page: int | None = 1,
    evidence_text: str | None = None,
    extraction_method: str | None = "deterministic_parser",
    confidence: str = "high",
    **extra,
) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": name.casefold(),
            "jurisdiction": "AT" if entity_type == "company" else None,
            "registration_number": registration_number,
            "source_document_id": source_document_id,
            "source_file": source_file,
            "page": page,
            "evidence_text": evidence_text or name,
            "extraction_method": extraction_method,
            "confidence": confidence,
            **extra,
        }
    )


def _ownership(
    relationship_id: str,
    owner: str,
    target: str,
    percent: float | None,
    *,
    source_document_id: str | None = None,
    source_file: str | None = None,
    page: int | None = 1,
    evidence_text: str,
    extraction_method: str | None = "deterministic_parser",
    confidence: str = "high",
) -> Relationship:
    return Relationship(
        relationship_id=relationship_id,
        from_entity_name=owner,
        to_entity_name=target,
        relationship_type="owns",
        ownership_percent=percent,
        ownership_basis="direct" if percent is not None else "unknown",
        source_document_id=source_document_id,
        source_file=source_file,
        page=page,
        evidence_text=evidence_text,
        extraction_method=extraction_method,
        confidence=confidence,
    )


def _empty_final_result(
    entities: list[Entity],
    relationships: list[Relationship],
) -> FinalUBOResult:
    return FinalUBOResult.model_validate(
        {
            "entities": [entity.model_dump(mode="json") for entity in entities],
            "relationships": [relationship.model_dump(mode="json") for relationship in relationships],
            "ubo_analysis": {
                "target_entity": None,
                "methodology_version": "python-ubo-engine-v2",
                "ubo_list": [],
                "ownership_ubos": [],
                "foundation_ubos": [],
                "control_ubos": [],
                "fallback_ubos": [],
                "chains": [],
                "notes": [],
                "unresolved_ambiguities": [],
            },
        }
    )


class EvidenceBindingRegressionTests(unittest.TestCase):
    def test_page_wide_names_and_foreign_percentage_do_not_authenticate_ownership(self) -> None:
        evidence = (
            "PARTIES\n"
            "Alex Example\n"
            "Example Target GmbH\n"
            "Unrelated market forecast\n"
            "73%"
        )
        result = ChunkExtractionResult(
            entities=[],
            relationships=[
                _ownership(
                    "fabricated-edge",
                    "Alex Example",
                    "Example Target GmbH",
                    73.0,
                    evidence_text=evidence,
                    extraction_method=None,
                )
            ],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="adversarial.txt",
            segments=[DocumentSegment(source_file="adversarial.txt", page=1, text=evidence)],
            fallback_method="llm_text",
        )

        self.assertEqual(stamped.relationships, [])
        self.assertIn("provenance:unbound_llm_relationship_dropped", stamped.ambiguities)

    def test_percentage_from_neighbouring_owner_discards_ambiguous_claim(self) -> None:
        evidence = (
            "Alex Example owns 60%, Blair Example owns 40% of Example Target GmbH."
        )
        result = ChunkExtractionResult(
            entities=[],
            relationships=[
                _ownership(
                    "swapped-edge",
                    "Alex Example",
                    "Example Target GmbH",
                    40.0,
                    evidence_text=evidence,
                    extraction_method=None,
                )
            ],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="swapped.txt",
            segments=[DocumentSegment(source_file="swapped.txt", page=1, text=evidence)],
            fallback_method="llm_text",
        )

        self.assertEqual(stamped.relationships, [])
        self.assertIn("provenance:unbound_llm_relationship_dropped", stamped.ambiguities)

    def test_foreign_ownership_clause_cannot_authenticate_requested_edge(self) -> None:
        evidence = (
            "Alex Example. Example Target GmbH. "
            "Unrelated Owner owns 73% of Other GmbH."
        )
        result = ChunkExtractionResult(
            entities=[],
            relationships=[
                _ownership(
                    "foreign-clause-edge",
                    "Alex Example",
                    "Example Target GmbH",
                    73.0,
                    evidence_text=evidence,
                    extraction_method=None,
                )
            ],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="foreign-ownership.txt",
            segments=[
                DocumentSegment(
                    source_file="foreign-ownership.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertEqual(stamped.relationships, [])
        self.assertIn("provenance:unbound_llm_relationship_dropped", stamped.ambiguities)

    def test_ownership_evidence_accepts_benign_percent_and_word_wrap_normalization(self) -> None:
        source = "Alex Example ist Gesell-\nschafter der Example Target GmbH mit 50 % Anteil."
        quote = "Alex Example ist Gesellschafter der Example Target GmbH mit 50% Anteil."
        result = ChunkExtractionResult(
            entities=[],
            relationships=[
                _ownership(
                    "supported-edge",
                    "Alex Example",
                    "Example Target GmbH",
                    50.0,
                    evidence_text=quote,
                    extraction_method=None,
                )
            ],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="ocr.txt",
            segments=[DocumentSegment(source_file="ocr.txt", page=2, text=source)],
            fallback_method="llm_text",
        )

        self.assertEqual(len(stamped.relationships), 1)
        self.assertEqual(stamped.relationships[0].ownership_percent, 50.0)
        self.assertEqual(stamped.relationships[0].page, 2)

    def test_ownership_evidence_accepts_an_explicit_adjacent_subject_anchor(self) -> None:
        evidence = (
            "Company: Example Target GmbH\n"
            "Shareholder: Alex Example owns 50%."
        )
        result = ChunkExtractionResult(
            entities=[],
            relationships=[
                _ownership(
                    "anchored-edge",
                    "Alex Example",
                    "Example Target GmbH",
                    50.0,
                    evidence_text=evidence,
                    extraction_method=None,
                )
            ],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="anchored-ownership.txt",
            segments=[
                DocumentSegment(
                    source_file="anchored-ownership.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertEqual(len(stamped.relationships), 1)
        self.assertEqual(stamped.relationships[0].ownership_percent, 50.0)

    def test_company_name_alone_cannot_authenticate_bankruptcy_status(self) -> None:
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text="Example Target GmbH",
                    extraction_method=None,
                    status="bankruptcy",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="status.txt",
            segments=[DocumentSegment(source_file="status.txt", page=1, text="Example Target GmbH")],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertEqual(stamped.entities[0].confidence, "low")
        self.assertIn("provenance:unsupported_llm_entity_status_removed", stamped.ambiguities)

    def test_status_evidence_accepts_an_explicit_adjacent_subject_anchor(self) -> None:
        evidence = "Company: Example Target GmbH\nStatus: active"
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="active",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="anchored-status.txt",
            segments=[
                DocumentSegment(
                    source_file="anchored-status.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertEqual(stamped.entities[0].status, "active")

    def test_deduplication_cannot_manufacture_a_subject_status_adjacency(self) -> None:
        evidence = (
            "UNRELATED SECTION\n"
            "Company: Example Target GmbH\n"
            "UNRELATED SECTION\n"
            "Status: bankruptcy"
        )
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="bankruptcy",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="non-adjacent-status.txt",
            segments=[
                DocumentSegment(
                    source_file="non-adjacent-status.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertIn("provenance:unsupported_llm_entity_status_removed", stamped.ambiguities)

    def test_another_companys_bankruptcy_marker_does_not_bind_target_status(self) -> None:
        evidence = (
            "Example Target GmbH is listed in the parties overview.\n"
            "Unrelated One GmbH changed its address.\n"
            "Unrelated Two GmbH changed its director.\n"
            "Bankruptcy opened for Unrelated Three GmbH."
        )
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="bankruptcy",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="status.txt",
            segments=[DocumentSegment(source_file="status.txt", page=1, text=evidence)],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertIn("provenance:unsupported_llm_entity_status_removed", stamped.ambiguities)

    def test_active_target_and_foreign_bankruptcy_do_not_bind_bankruptcy_claim(self) -> None:
        evidence = (
            "Example Target GmbH is active. "
            "Bankruptcy opened for Other GmbH."
        )
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="bankruptcy",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="foreign-status.txt",
            segments=[
                DocumentSegment(
                    source_file="foreign-status.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertEqual(stamped.entities[0].confidence, "low")
        self.assertIn("provenance:unsupported_llm_entity_status_removed", stamped.ambiguities)

    def test_restructuring_marker_cannot_authenticate_bankruptcy_status(self) -> None:
        evidence = "Sanierungsverfahren opened for Example Target GmbH."
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="bankruptcy",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="status.txt",
            segments=[DocumentSegment(source_file="status.txt", page=1, text=evidence)],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertIn("provenance:unsupported_llm_entity_status_removed", stamped.ambiguities)

    def test_generic_lifecycle_marker_cannot_authenticate_a_different_unknown_status(self) -> None:
        evidence = "Example Target GmbH is active."
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="suspended",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="mismatched-status.txt",
            segments=[
                DocumentSegment(
                    source_file="mismatched-status.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertIn("provenance:unsupported_llm_entity_status_removed", stamped.ambiguities)

    def test_subjectless_status_event_is_dropped_instead_of_inherited(self) -> None:
        evidence = "Example Target GmbH. Dissolved on 1 January 2026."
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "target",
                    "company",
                    "Example Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=evidence,
                    extraction_method=None,
                    status="dissolved",
                    status_details={
                        "events": [
                            {
                                "status_type": "company_lifecycle",
                                "status": "dissolved",
                                "evidence_text": "Dissolved on 1 January 2026.",
                                "confidence": "high",
                            }
                        ],
                        "observed_statuses": ["dissolved"],
                    },
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="subjectless-status.txt",
            segments=[
                DocumentSegment(
                    source_file="subjectless-status.txt",
                    page=1,
                    text=evidence,
                )
            ],
            fallback_method="llm_text",
        )

        self.assertIsNone(stamped.entities[0].status)
        self.assertIsNone(stamped.entities[0].status_details)
        self.assertIn("provenance:unsupported_llm_entity_status_event_removed", stamped.ambiguities)

    def test_two_bound_status_events_retain_complete_public_provenance(self) -> None:
        insolvency_evidence = "Bankruptcy opened for Synthetic Target GmbH."
        lifecycle_evidence = "Synthetic Target GmbH was dissolved."
        source_text = f"{insolvency_evidence}\n{lifecycle_evidence}"
        result = ChunkExtractionResult(
            entities=[
                _entity(
                    "synthetic-target",
                    "company",
                    "Synthetic Target GmbH",
                    source_document_id=None,
                    source_file=None,
                    evidence_text=source_text,
                    extraction_method=None,
                    status="bankruptcy",
                    status_details={
                        "events": [
                            {
                                "status_type": "insolvency",
                                "status": "bankruptcy",
                                "event_date": "2029-01-02",
                                "evidence_text": insolvency_evidence,
                                "confidence": "high",
                            },
                            {
                                "status_type": "company_lifecycle",
                                "status": "dissolved",
                                "event_date": "2029-02-03",
                                "evidence_text": lifecycle_evidence,
                                "confidence": "high",
                            },
                        ],
                        "observed_statuses": ["bankruptcy", "dissolved"],
                        "status_conflict": True,
                        "status_resolution": "bankruptcy",
                    },
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        stamped = _stamp_result_document_provenance(
            result,
            source_document_id="document_0001",
            source_file="synthetic-status.txt",
            segments=[
                DocumentSegment(
                    source_file="synthetic-status.txt",
                    page=1,
                    text=source_text,
                )
            ],
            fallback_method="llm_text",
        )
        stamped_references = stamped.entities[0].evidence_references
        self.assertEqual(len(stamped_references), 2)
        self.assertEqual(
            {reference.evidence_text for reference in stamped_references},
            {insolvency_evidence, lifecycle_evidence},
        )
        final_result = _empty_final_result(stamped.entities, [])
        final_result.ubo_analysis.target_entity = "Synthetic Target GmbH"
        response_payload = build_response_payload(
            final_result,
            include_provenance=True,
            public_id_key=b"synthetic-status-provenance-key",
        )
        projected = project_public_extraction_result(
            {
                "document_result_type": "other",
                "other_result": response_payload,
            }
        )
        validated = ExtractionResultContract.model_validate(projected)

        events = validated.other_result.entities[0].status_details.events
        self.assertEqual([event.status for event in events], ["bankruptcy", "dissolved"])
        self.assertEqual(len({event.evidence_text for event in events}), 2)
        for event in events:
            primary = tuple(
                getattr(event, field_name)
                for field_name in (
                    "source_document_id",
                    "source_file",
                    "page",
                    "evidence_text",
                    "extraction_method",
                )
            )
            self.assertTrue(all(value is not None for value in primary))
            self.assertEqual(
                [
                    tuple(
                        getattr(reference, field_name)
                        for field_name in (
                            "source_document_id",
                            "source_file",
                            "page",
                            "evidence_text",
                            "extraction_method",
                        )
                    )
                    for reference in event.evidence_references
                ],
                [primary],
            )


class AtomicProvenanceRegressionTests(unittest.TestCase):
    def test_competing_address_sources_select_address_and_source_as_one_assertion(self) -> None:
        header = _entity(
            "header",
            "company",
            "Atomic Example GmbH",
            registration_number="FN 123456 a",
            source_document_id="document_a",
            source_file="a.pdf",
            page=1,
            evidence_text="Atomic Example GmbH FN 123456 a",
        )
        address = _entity(
            "address",
            "company",
            "Atomic Example GmbH",
            registration_number=None,
            source_document_id="document_b",
            source_file="b.pdf",
            page=4,
            evidence_text="Atomic Example GmbH registered address Synthetic Street 4",
            address="Synthetic Street 4",
            confidence="medium",
        )

        merged = merge_entity_pair(header, address)

        self.assertEqual(merged.address, "Synthetic Street 4")
        self.assertEqual(
            (
                merged.source_document_id,
                merged.source_file,
                merged.page,
                merged.evidence_text,
                merged.extraction_method,
            ),
            (
                "document_b",
                "b.pdf",
                4,
                "Atomic Example GmbH registered address Synthetic Street 4",
                "deterministic_parser",
            ),
        )

    def test_competing_percentage_quotes_cannot_attach_discarded_value_evidence(self) -> None:
        bad_quote = _ownership(
            "bad-quote",
            "Alex Example",
            "Atomic Example GmbH",
            40.0,
            source_document_id="document_bad",
            source_file="bad.pdf",
            evidence_text="Alex Example owns 60% of Atomic Example GmbH in a discarded statement.",
        )
        good_quote = _ownership(
            "good-quote",
            "Alex Example",
            "Atomic Example GmbH",
            40.0,
            source_document_id="document_good",
            source_file="good.pdf",
            evidence_text="Alex Example owns 40% of Atomic Example GmbH.",
        )

        for first, second in ((bad_quote, good_quote), (good_quote, bad_quote)):
            with self.subTest(order=[first.relationship_id, second.relationship_id]):
                merged = merge_relationship_pair(first, second)

                self.assertEqual(merged.ownership_percent, 40.0)
                self.assertEqual(merged.source_document_id, "document_good")
                self.assertIn("40%", merged.evidence_text)
                self.assertNotIn("60%", merged.evidence_text)

    def test_relationship_merge_does_not_borrow_economic_fields_from_another_assertion(self) -> None:
        selected = _ownership(
            "selected",
            "Alex Example",
            "Atomic Example GmbH",
            40.0,
            source_document_id="document_selected",
            source_file="selected.pdf",
            evidence_text=(
                "Alex Example is a shareholder and owns 40% of Atomic Example GmbH "
                "according to the selected assertion."
            ),
        )
        rejected_payload = _ownership(
            "rejected",
            "Alex Example",
            "Atomic Example GmbH",
            40.0,
            source_document_id="document_rejected",
            source_file="rejected.pdf",
            evidence_text="Alex Example owns 40% of Atomic Example GmbH.",
        ).model_dump(mode="json")
        rejected_payload.update(
            {
                "amount": 40_000.0,
                "paid_amount": 20_000.0,
                "currency": "EUR",
                "amount_kind": "subscribed_capital",
            }
        )

        merged, _repaired = merge_ownership_relationship_pair(
            selected,
            Relationship.model_validate(rejected_payload),
        )

        self.assertEqual(merged.source_document_id, "document_selected")
        self.assertIsNone(merged.amount)
        self.assertIsNone(merged.paid_amount)
        self.assertIsNone(merged.currency)
        self.assertIsNone(merged.amount_kind)

    def test_competing_status_sources_keep_selected_status_evidence(self) -> None:
        active = _entity(
            "active",
            "company",
            "Lifecycle Example GmbH",
            registration_number="FN 234567 b",
            source_document_id="document_active",
            source_file="active.pdf",
            evidence_text="Lifecycle Example GmbH is active.",
            status="active",
        )
        bankruptcy = _entity(
            "bankruptcy",
            "company",
            "Lifecycle Example GmbH",
            registration_number="FN 234567 b",
            source_document_id="document_bankruptcy",
            source_file="bankruptcy.pdf",
            evidence_text="Bankruptcy opened for Lifecycle Example GmbH.",
            status="bankruptcy",
        )

        merged = merge_entity_pair(active, bankruptcy)

        self.assertEqual(merged.status, "bankruptcy")
        self.assertEqual(merged.source_document_id, "document_bankruptcy")
        self.assertIn("Bankruptcy", merged.evidence_text)

    def test_public_top_level_provenance_tuple_matches_exactly_one_reference(self) -> None:
        entity = _entity(
            "target",
            "company",
            "Provenance Example GmbH",
            registration_number="FN 345678 c",
            source_document_id="document_0001",
            source_file="source.pdf",
            page=3,
            evidence_text="Provenance Example GmbH FN 345678 c",
        )
        payload = build_response_payload(_empty_final_result([entity], []), include_provenance=True)
        public_entity = payload["entities"][0]
        fields = (
            "source_document_id",
            "source_file",
            "page",
            "evidence_text",
            "extraction_method",
        )
        top_level_tuple = tuple(public_entity[field] for field in fields)
        matching = [
            reference
            for reference in public_entity["evidence_references"]
            if tuple(reference[field] for field in fields) == top_level_tuple
        ]

        self.assertEqual(len(matching), 1)
        self.assertTrue(all(value is not None for value in top_level_tuple))

    def test_public_evidence_bounding_cannot_create_duplicate_top_level_references(self) -> None:
        shared_prefix = "Provenance Example GmbH assertion " + ("x" * 450)
        entity = _entity(
            "target",
            "company",
            "Provenance Example GmbH",
            registration_number="FN 345678 c",
            source_document_id="document_0001",
            source_file="source.pdf",
            page=3,
            evidence_text=f"{shared_prefix}A",
            evidence_references=[
                {
                    "source_document_id": "document_0001",
                    "source_file": "source.pdf",
                    "page": 3,
                    "evidence_text": f"{shared_prefix}B",
                    "extraction_method": "deterministic_parser",
                    "provenance_type": "source",
                }
            ],
        )

        public_entity = build_response_payload(
            _empty_final_result([entity], []),
            include_provenance=True,
        )["entities"][0]
        fields = (
            "source_document_id",
            "source_file",
            "page",
            "evidence_text",
            "extraction_method",
        )
        top_level_tuple = tuple(public_entity[field] for field in fields)

        self.assertEqual(
            sum(
                tuple(reference[field] for field in fields) == top_level_tuple
                for reference in public_entity["evidence_references"]
            ),
            1,
        )

    def test_privacy_withheld_public_provenance_remains_atomic_and_valid(self) -> None:
        entities = [
            _entity(
                f"company-{index}",
                "company",
                f"Synthetic Example {index} GmbH",
                registration_number=f"FN 34567{index} c",
                source_document_id="document_0001",
                source_file="private-source-name.pdf",
                page=index,
                evidence_text=f"Synthetic Example {index} GmbH source evidence",
            )
            for index in (1, 2)
        ]
        with patch(
            "services.postprocess_service.RESPONSE_INCLUDE_EVIDENCE_TEXT",
            False,
        ), patch(
            "services.postprocess_service.RESPONSE_INCLUDE_SOURCE_FILE",
            False,
        ):
            graph_payload = build_response_payload(
                _empty_final_result(entities, []),
                include_provenance=True,
            )
        projected = project_public_extraction_result(
            {
                "document_result_type": "other",
                "other_result": graph_payload,
            }
        )

        serialized = str(projected)
        self.assertNotIn("private-source-name.pdf", serialized)
        self.assertNotIn("source evidence", serialized)
        for entity in projected["other_result"]["entities"]:
            primary = tuple(
                entity[field_name]
                for field_name in (
                    "source_document_id",
                    "source_file",
                    "page",
                    "evidence_text",
                    "extraction_method",
                )
            )
            self.assertTrue(all(value is not None for value in primary))
            self.assertEqual(
                sum(
                    tuple(reference[field_name] for field_name in (
                        "source_document_id",
                        "source_file",
                        "page",
                        "evidence_text",
                        "extraction_method",
                    )) == primary
                    for reference in entity["evidence_references"]
                ),
                1,
            )


class RegisterIdentityRegressionTests(unittest.TestCase):
    def test_same_company_name_with_different_fn_stays_separate_in_both_orders(self) -> None:
        first = _entity("fn-111", "company", "Same Name GmbH", registration_number="FN 111111 a")
        second = _entity("fn-222", "company", "Same Name GmbH", registration_number="FN 222222 b")

        for entities in ([first, second], [second, first]):
            with self.subTest(order=[entity.entity_id for entity in entities]):
                result = merge_entities(deduplicate_entities(entities))
                self.assertEqual(
                    {entity.registration_number for entity in result},
                    {"FN 111111 a", "FN 222222 b"},
                )

    def test_name_only_company_is_not_assigned_between_two_same_name_fn_identities(self) -> None:
        first = _entity("fn-111", "company", "Same Name GmbH", registration_number="FN 111111 a")
        second = _entity("fn-222", "company", "Same Name GmbH", registration_number="FN 222222 b")
        unresolved = _entity("name-only", "company", "Same Name GmbH", registration_number=None)

        for entities in ([unresolved, first, second], [second, first, unresolved]):
            with self.subTest(order=[entity.entity_id for entity in entities]):
                result = merge_entities(deduplicate_entities(entities))
                self.assertEqual(len(result), 3)
                self.assertEqual(
                    {entity.registration_number for entity in result},
                    {None, "FN 111111 a", "FN 222222 b"},
                )

    def test_same_valid_fn_merges_completely_different_names_order_independently(self) -> None:
        old = _entity("old", "company", "Zeta Historical GmbH", registration_number="FN 456789 d")
        new = _entity("new", "company", "Alpha Current GmbH", registration_number="FN 456789 d")

        forward = merge_entities(deduplicate_entities([old, new]))
        reverse = merge_entities(deduplicate_entities([new, old]))

        self.assertEqual(len(forward), 1)
        self.assertEqual(len(reverse), 1)
        self.assertEqual(forward[0].name, reverse[0].name)
        self.assertEqual(forward[0].registration_number, "FN 456789 d")

    def test_target_candidate_multimap_keeps_same_name_registrations(self) -> None:
        first = _entity("fn-111", "company", "Same Name GmbH", registration_number="FN 111111 a")
        second = _entity("fn-222", "company", "Same Name GmbH", registration_number="FN 222222 b")

        candidates = _build_target_candidates(
            [second, first],
            [],
            {id(first): "public-111", id(second): "public-222"},
        )

        self.assertEqual([item["registration_number"] for item in candidates], ["FN 111111 a", "FN 222222 b"])
        self.assertEqual({item["entity_id"] for item in candidates}, {"public-111", "public-222"})

    def test_name_only_company_fallback_cannot_choose_between_registrations(self) -> None:
        first = _entity("fn-111", "company", "Same Name GmbH", registration_number="FN 111111 a")
        second = _entity("fn-222", "company", "Same Name GmbH", registration_number="FN 222222 b")

        self.assertIsNone(resolve_company_entity([first, second]))
        self.assertIsNone(resolve_company_entity([second, first]))

    def test_rename_does_not_remap_ambiguous_same_name_foreign_company_edge(self) -> None:
        old_target = _entity(
            "target-222",
            "company",
            "Same Name GmbH",
            registration_number="FN 222222 b",
        )
        foreign = _entity(
            "foreign-111",
            "company",
            "Same Name GmbH",
            registration_number="FN 111111 a",
        )
        owner = _entity("owner", "person", "Alex Example")
        old_result = ChunkExtractionResult(
            entities=[old_target, foreign, owner],
            relationships=[
                _ownership(
                    "foreign-edge",
                    "Alex Example",
                    "Same Name GmbH",
                    100.0,
                    evidence_text="Alex Example owns 100% of Same Name GmbH.",
                )
            ],
            ambiguities=[],
        )
        new_target = _entity(
            "target-222-new",
            "company",
            "New Name GmbH",
            registration_number="FN 222222 b",
        )
        new_result = ChunkExtractionResult(entities=[new_target], relationships=[], ambiguities=[])
        grouped_items = [
            {
                "source_document_id": "document_old",
                "results": [old_result],
                "payload": {
                    "entities": [
                        {"id": "target-222", "name": "Same Name GmbH", "registration_number": "FN 222222 b", "jurisdiction": "AT"},
                        {"id": "foreign-111", "name": "Same Name GmbH", "registration_number": "FN 111111 a", "jurisdiction": "AT"},
                    ],
                    "graph": {"target_entity_id": "target-222"},
                },
            },
            {
                "source_document_id": "document_new",
                "results": [new_result],
                "payload": {
                    "entities": [
                        {"id": "target-222-new", "name": "New Name GmbH", "registration_number": "FN 222222 b", "jurisdiction": "AT"},
                    ],
                    "graph": {"target_entity_id": "target-222-new"},
                },
            },
        ]

        aligned = _align_grouped_target_aliases(grouped_items)
        old_aligned = aligned[0]

        self.assertEqual(old_aligned.relationships[0].to_entity_name, "Same Name GmbH")
        self.assertIn(
            "target_alias:ambiguous_same_name_target_endpoint_not_remapped",
            old_aligned.ambiguities,
        )
        companies = {
            (entity.registration_number, entity.name)
            for entity in old_aligned.entities
            if entity.entity_type == "company"
        }
        self.assertEqual(
            companies,
            {
                ("FN 222222 b", "New Name GmbH"),
                ("FN 111111 a", "Same Name GmbH"),
            },
        )

    def test_fast_chart_rename_keeps_same_name_foreign_company_and_ambiguous_edge(self) -> None:
        old_target = _entity(
            "target-old",
            "company",
            "Legacy Shared GmbH",
            registration_number="FN 222222 b",
            evidence_text="Legacy Shared GmbH FN 222222 b",
        )
        new_target = _entity(
            "target-new",
            "company",
            "Renamed Target Corporation GmbH",
            registration_number="FN 222222 b",
            evidence_text="Renamed Target Corporation GmbH FN 222222 b",
        )
        foreign = _entity(
            "foreign",
            "company",
            "Legacy Shared GmbH",
            registration_number="FN 111111 a",
            evidence_text="Legacy Shared GmbH FN 111111 a",
        )
        owner = _entity("owner", "person", "Alex Example")
        edge = _ownership(
            "foreign-edge",
            "Alex Example",
            "Legacy Shared GmbH",
            100.0,
            evidence_text="Alex Example owns 100% of Legacy Shared GmbH.",
        )

        processed = build_fast_chart_partial_output(
            _empty_final_result([old_target, new_target, foreign, owner], [edge]),
            [],
        )

        self.assertEqual(
            {
                entity.registration_number
                for entity in processed.entities
                if entity.entity_type == "company"
            },
            {"FN 111111 a", "FN 222222 b"},
        )
        self.assertEqual(processed.relationships[0].to_entity_name, "Legacy Shared GmbH")
        # The edge continues to identify the independently registered company;
        # it is not redirected to the renamed FN 222222 b entity.
        self.assertEqual(processed.ubo_analysis.target_entity, "Legacy Shared GmbH")
        public_payload = build_response_payload(processed, include_provenance=True)
        relationship_target_id = public_payload["relationships"][0]["to_entity_id"]
        relationship_target = next(
            entity
            for entity in public_payload["entities"]
            if entity["id"] == relationship_target_id
        )
        self.assertEqual(relationship_target["registration_number"], "FN 111111 a")


class PersonIdentityRegressionTests(unittest.TestCase):
    def test_same_name_people_in_different_documents_need_strong_anchor(self) -> None:
        first = _entity(
            "person-a",
            "person",
            "Alex Example",
            source_document_id="document_a",
            source_file="a.pdf",
        )
        second = _entity(
            "person-b",
            "person",
            "Alex Example",
            source_document_id="document_b",
            source_file="b.pdf",
        )

        for entities in ([first, second], [second, first]):
            with self.subTest(order=[entity.entity_id for entity in entities]):
                self.assertEqual(len(merge_entities(deduplicate_entities(entities))), 2)

    def test_same_birth_date_is_a_strong_cross_document_person_anchor(self) -> None:
        first = _entity(
            "person-a",
            "person",
            "Alex Example",
            source_document_id="document_a",
            source_file="a.pdf",
            evidence_text="Alex Example, geb. 01.02.1990",
        )
        second = _entity(
            "person-b",
            "person",
            "Alex Example",
            source_document_id="document_b",
            source_file="b.pdf",
            evidence_text="Alex Example, geboren am 01.02.1990",
        )

        self.assertEqual(len(merge_entities(deduplicate_entities([first, second]))), 1)

    def test_english_birth_date_marker_is_a_strong_cross_document_anchor(self) -> None:
        first = _entity(
            "person-a",
            "person",
            "Alex Example",
            source_document_id="document_a",
            source_file="a.pdf",
            evidence_text="Alex Example, Date of birth: 1990-02-01",
        )
        second = _entity(
            "person-b",
            "person",
            "Alex Example",
            source_document_id="document_b",
            source_file="b.pdf",
            evidence_text="Alex Example, DOB 01.02.1990",
        )

        self.assertEqual(len(merge_entities(deduplicate_entities([first, second]))), 1)

    def test_ambiguous_same_name_ownership_edges_remain_separate_and_non_numeric(self) -> None:
        target = _entity(
            "target",
            "company",
            "Person Boundary GmbH",
            registration_number="FN 567890 e",
            source_document_id="document_a",
            source_file="a.pdf",
        )
        people = [
            _entity(
                "person-a",
                "person",
                "Alex Example",
                source_document_id="document_a",
                source_file="a.pdf",
            ),
            _entity(
                "person-b",
                "person",
                "Alex Example",
                source_document_id="document_b",
                source_file="b.pdf",
            ),
        ]
        relationships = [
            _ownership(
                "edge-a",
                "Alex Example",
                "Person Boundary GmbH",
                30.0,
                source_document_id="document_a",
                source_file="a.pdf",
                evidence_text="Alex Example owns 30% of Person Boundary GmbH.",
            ),
            _ownership(
                "edge-b",
                "Alex Example",
                "Person Boundary GmbH",
                30.0,
                source_document_id="document_b",
                source_file="b.pdf",
                evidence_text="Alex Example owns 30% of Person Boundary GmbH.",
            ),
        ]

        processed = post_process_final_output(
            _empty_final_result([target, *people], relationships),
            [],
            [],
        )

        same_name_people = [entity for entity in processed.entities if entity.entity_type == "person"]
        ownership_edges = [relationship for relationship in processed.relationships if relationship.relationship_type == "owns"]
        self.assertEqual(len(same_name_people), 2)
        self.assertEqual(len(ownership_edges), 2)
        self.assertTrue(all(relationship.ownership_percent is None for relationship in ownership_edges))
        self.assertEqual(processed.ubo_analysis.ownership_ubos, [])
        self.assertEqual(processed.ubo_analysis.ubo_list, [])
        self.assertTrue(
            any(
                "Ambiguous ownership source endpoint" in note
                for note in processed.ubo_analysis.notes
            )
        )


if __name__ == "__main__":
    unittest.main()
