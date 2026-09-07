from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from api.response_schemas import (
    CorporateDocumentContract,
    CorporateTargetContract,
    ExtractionResultContract,
)
from config.runtime import DocumentSegment, FileIngestionPlan, UploadedFilePayload
from schemas import ChunkExtractionResult, Entity, Relationship
from services.ai_document_review import (
    AIDocumentReviewResult,
    UpstreamAIDocumentReview,
    aggregate_ai_reviews,
    build_ai_review_plan,
    unavailable_ai_review,
    validate_ai_review_response,
)
from services.extraction_service import _run_ai_document_review, extract_payload_from_uploads


def segment(page: int, text: str):
    return SimpleNamespace(
        page=page,
        text=text,
        source_document_id="document_0001",
    )


def resolved_synthetic_result(
    *,
    owner_name: str = "Morgan Synthetic",
    owner_id: str = "owner-review",
) -> tuple[ChunkExtractionResult, bool, list[str]]:
    evidence = "FIRMA\nSynthetic Review Target GmbH\nGESELLSCHAFTER 100 Prozent"
    return (
        ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="target-review",
                    entity_type="company",
                    name="Synthetic Review Target GmbH",
                    canonical_name="synthetic review target gmbh",
                    registration_number="FN 123456 a",
                    evidence_text=evidence,
                    confidence="high",
                ),
                Entity(
                    entity_id=owner_id,
                    entity_type="person",
                    name=owner_name,
                    canonical_name=owner_name.casefold(),
                    evidence_text=evidence,
                    confidence="high",
                ),
            ],
            relationships=[
                Relationship(
                    relationship_id=f"owns-{owner_id}",
                    from_entity_name=owner_name,
                    to_entity_name="Synthetic Review Target GmbH",
                    relationship_type="owns",
                    ownership_percent=100,
                    ownership_basis="direct",
                    evidence_text=evidence,
                    confidence="high",
                )
            ],
        ),
        True,
        [],
    )


def synthetic_plan(
    *,
    decision_trace: list[str] | None = None,
    text: str | None = None,
) -> FileIngestionPlan:
    page = DocumentSegment(
        source_file="synthetic-review.txt",
        page=1,
        text=text or (
            "FIRMA\nSynthetic Review Target GmbH\n"
            "GESELLSCHAFTER 100 Prozent"
        ),
        extraction_method="pdf_text",
    )
    return FileIngestionPlan(
        pipeline="text",
        segments=[page],
        relevant_segments=[page],
        visual_pages=[],
        document_class="corporate_register_excerpt",
        decision_trace=decision_trace or [],
    )


class AIDocumentReviewTests(unittest.TestCase):
    def test_plan_is_page_bounded_and_fact_minimized(self) -> None:
        plan = build_ai_review_plan(
            source_document_id="document_0001",
            segments=[
                segment(1, "Decorative introduction without corporate facts."),
                segment(2, "Shareholder Synthetic Parent GmbH subscribes 100 percent."),
                segment(3, "Company registration number FN 123456 a."),
            ],
            extracted_payload={
                "document_class": "corporate_register_excerpt",
                "entities": [
                    {
                        "id": "company_target",
                        "type": "company",
                        "name": "Synthetic Target GmbH",
                        "registration_number": "FN 123456 a",
                        "raw_provider_payload": "must-not-leave",
                    }
                ],
                "relationships": [],
                "graph": {
                    "target_entity_id": "company_target",
                    "target_resolution_status": "resolved",
                    "internal_debug": "must-not-leave",
                },
            },
            max_pages=2,
            max_text_chars=2_000,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(set(plan.page_text), {2, 3})
        self.assertNotIn("raw_provider_payload", plan.input_payload)
        self.assertNotIn("internal_debug", plan.input_payload)

    def test_review_input_has_a_hard_total_size_bound(self) -> None:
        oversized = "Synthetic corporate fact " * 100
        plan = build_ai_review_plan(
            source_document_id="document_0001",
            segments=[
                segment(
                    1,
                    "\n".join(
                        f"Shareholder synthetic row {index} owns 100 percent"
                        for index in range(200)
                    ),
                )
            ],
            extracted_payload={
                "document_class": "corporate_register_excerpt",
                "entities": [
                    {
                        "id": f"entity_{index}",
                        "type": "company",
                        "name": oversized,
                        "registration_number": oversized,
                        "legal_form": oversized,
                        "jurisdiction": oversized,
                        "registered_seat": oversized,
                        "share_capital": oversized,
                        "share_capital_currency": oversized,
                    }
                    for index in range(100)
                ],
                "relationships": [
                    {
                        "id": f"relationship_{index}",
                        "type": "owns",
                        "from_entity_id": oversized,
                        "to_entity_id": oversized,
                        "from": oversized,
                        "to": oversized,
                        "ownership_percent": 100,
                        "ownership_amount": oversized,
                        "ownership_currency": oversized,
                        "amount": oversized,
                        "paid_amount": oversized,
                        "currency": oversized,
                        "amount_kind": oversized,
                        "ownership_basis": oversized,
                        "paid_currency": oversized,
                        "is_historical": False,
                    }
                    for index in range(150)
                ],
                "graph": {
                    "target_entity_id": oversized,
                    "target_resolution_status": "resolved",
                },
                "quality": {"ambiguity_flags": [oversized] * 80},
            },
            max_pages=1,
            max_text_chars=400,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        # 6,000 fact characters plus the explicitly bounded page text and
        # short structural labels keep the whole second-pass request bounded.
        self.assertLessEqual(len(plan.input_payload), 6_700)
        facts_json = plan.input_payload.split(
            "MINIMIZED EXTRACTED FACTS\n", 1
        )[1].split("\n\nRELEVANT DOCUMENT TEXT", 1)[0]
        self.assertLessEqual(len(facts_json), 6_000)

    def test_supported_finding_is_bound_and_raw_excerpt_is_not_public(self) -> None:
        plan = build_ai_review_plan(
            source_document_id="document_0001",
            segments=[segment(2, "A shareholder subscribes the complete stated capital.")],
            extracted_payload={"entities": [], "relationships": [], "graph": {}},
            max_pages=1,
            max_text_chars=1_000,
        )
        assert plan is not None
        response = UpstreamAIDocumentReview.model_validate(
            {
                "outcome": "attention_required",
                "findings": [
                    {
                        "fact_category": "person_or_shareholder",
                        "review_result": "potential_missing_fact",
                        "source_document_id": "document_0001",
                        "page_number": 2,
                        "extracted_fact_path": "relationships",
                        "evidence_excerpt": "shareholder subscribes the complete stated capital",
                        "summary": "A documented shareholder may be absent from the extracted relationships.",
                    }
                ],
            }
        )

        result = validate_ai_review_response(response, plan=plan)

        self.assertEqual(result.execution_status, "completed")
        self.assertEqual(result.outcome, "attention_required")
        serialized = result.model_dump(mode="json")
        self.assertNotIn("evidence_excerpt", json.dumps(serialized))
        self.assertNotIn("documented shareholder", json.dumps(serialized))
        self.assertEqual(
            serialized["findings"][0]["summary"],
            "The supplied page may contain a person or shareholder fact that is absent from the extracted facts.",
        )

    def test_layout_is_retained_and_identity_line_is_redacted(self) -> None:
        plan = build_ai_review_plan(
            source_document_id="document_0001",
            segments=[
                segment(
                    1,
                    "Passport No\nP1234567\nGESELLSCHAFTER Synthetic Parent GmbH",
                )
            ],
            extracted_payload={"entities": [], "relationships": [], "graph": {}},
            max_pages=1,
            max_text_chars=1_000,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertIn("\n", plan.page_text[1])
        self.assertIn("GESELLSCHAFTER Synthetic Parent GmbH", plan.page_text[1])
        self.assertNotIn("P1234567", plan.input_payload)

    def test_signal_free_or_trivial_text_cannot_produce_review_plan(self) -> None:
        for text in ("x", "Decorative introductory wording only."):
            with self.subTest(text=text):
                self.assertIsNone(
                    build_ai_review_plan(
                        source_document_id="document_0001",
                        segments=[segment(1, text)],
                        extracted_payload={"entities": [], "relationships": [], "graph": {}},
                        max_pages=1,
                        max_text_chars=1_000,
                    )
                )

    def test_review_contract_requires_substantive_pages_and_consistent_state(self) -> None:
        invalid_states = (
            {
                "execution_status": "completed",
                "outcome": "no_supported_discrepancy",
                "sources": [],
            },
            {
                "execution_status": "partial",
                "outcome": "no_supported_discrepancy",
                "sources": [{"source_document_id": "document_0001", "reviewed_pages": [1]}],
                "reason": "partial_document_reviews",
            },
        )
        for state in invalid_states:
            with self.subTest(state=state), self.assertRaises(ValueError):
                AIDocumentReviewResult.model_validate(state)

        inconclusive = AIDocumentReviewResult.model_validate(
            {
                "execution_status": "completed",
                "outcome": "inconclusive",
                "sources": [{"source_document_id": "document_0001", "reviewed_pages": [1]}],
            }
        )
        self.assertEqual(inconclusive.execution_status, "completed")
        self.assertEqual(inconclusive.outcome, "inconclusive")

    def test_trivial_evidence_excerpt_is_rejected_by_upstream_contract(self) -> None:
        with self.assertRaises(ValueError):
            UpstreamAIDocumentReview.model_validate(
                {
                    "outcome": "attention_required",
                    "findings": [
                        {
                            "fact_category": "role",
                            "review_result": "potential_missing_fact",
                            "source_document_id": "document_0001",
                            "page_number": 1,
                            "extracted_fact_path": None,
                            "evidence_excerpt": "a",
                            "summary": "A role may be missing.",
                        }
                    ],
                }
            )

    def test_unbound_model_findings_fail_closed(self) -> None:
        plan = build_ai_review_plan(
            source_document_id="document_0001",
            segments=[segment(1, "Synthetic capital statement on this page.")],
            extracted_payload={"entities": [], "relationships": [], "graph": {}},
            max_pages=1,
            max_text_chars=1_000,
        )
        assert plan is not None
        for override in (
            {"source_document_id": "document_9999"},
            {"page_number": 9},
            {"evidence_excerpt": "words not supplied to the model"},
            {"extracted_fact_path": "entities.registration_number"},
        ):
            finding = {
                "fact_category": "capital_or_payment",
                "review_result": "potential_mismatch",
                "source_document_id": "document_0001",
                "page_number": 1,
                "extracted_fact_path": None,
                "evidence_excerpt": "capital statement",
                "summary": "Review the capital distinction.",
                **override,
            }
            response = UpstreamAIDocumentReview.model_validate(
                {"outcome": "attention_required", "findings": [finding]}
            )
            with self.assertRaises(ValueError):
                validate_ai_review_response(response, plan=plan)

    def test_fact_path_must_match_the_finding_category(self) -> None:
        plan = build_ai_review_plan(
            source_document_id="document_0001",
            segments=[segment(1, "Synthetic ownership statement dated on this page.")],
            extracted_payload={
                "issued_at": "2024-01-01",
                "entities": [],
                "relationships": [{"ownership_percent": 100}],
                "graph": {},
            },
            max_pages=1,
            max_text_chars=1_000,
        )
        assert plan is not None
        response = UpstreamAIDocumentReview.model_validate(
            {
                "outcome": "attention_required",
                "findings": [
                    {
                        "fact_category": "date_binding",
                        "review_result": "potential_mismatch",
                        "source_document_id": "document_0001",
                        "page_number": 1,
                        "extracted_fact_path": "relationships.ownership_percent",
                        "evidence_excerpt": "ownership statement dated",
                        "summary": "Untrusted model text.",
                    }
                ],
            }
        )

        with self.assertRaises(ValueError):
            validate_ai_review_response(response, plan=plan)

    def test_identity_bearing_fact_fails_review_closed_before_model_call(self) -> None:
        with (
            patch("services.extraction_service.ENABLE_AI_DOCUMENT_REVIEW", True),
            patch("services.extraction_service.call_openai_structured") as structured_call,
        ):
            result = asyncio.run(
                _run_ai_document_review(
                    source_document_id="document_0001",
                    segments=[segment(1, "Synthetic shareholder and capital statement.")],
                    extracted_payload={
                        "document_class": "corporate_register_excerpt",
                        "entities": [{"id": "entity_1", "name": "Passport No"}],
                        "relationships": [],
                        "graph": {},
                    },
                    processing_errors=[],
                    review_ordinal=1,
                )
            )

        structured_call.assert_not_called()
        self.assertEqual(result.execution_status, "not_executed")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(result.reason, "privacy_guard")

    def test_partial_aggregate_never_becomes_no_discrepancy(self) -> None:
        completed = AIDocumentReviewResult(
            execution_status="completed",
            outcome="no_supported_discrepancy",
            sources=[
                {"source_document_id": "document_0001", "reviewed_pages": [1]}
            ],
        )
        failed = unavailable_ai_review(
            "upstream_unavailable",
            source_document_id="document_0002",
            execution_status="failed",
        )

        aggregate = aggregate_ai_reviews([completed, failed])

        self.assertEqual(aggregate.execution_status, "partial")
        self.assertEqual(aggregate.outcome, "inconclusive")
        self.assertEqual(aggregate.reason, "partial_document_reviews")

    def test_bounded_runner_disables_prompt_cache_and_publishes_failure(self) -> None:
        observed: list[dict] = []

        def structured_call(**kwargs):
            observed.append(kwargs)
            return json.dumps(
                {"outcome": "no_supported_discrepancy", "findings": []}
            )

        with (
            patch("services.extraction_service.ENABLE_AI_DOCUMENT_REVIEW", True),
            patch("services.extraction_service.call_openai_structured", new=structured_call),
        ):
            result = asyncio.run(
                _run_ai_document_review(
                    source_document_id="document_0001",
                    segments=[segment(1, "Synthetic shareholder and capital statement.")],
                    extracted_payload={"entities": [], "relationships": [], "graph": {}},
                    processing_errors=[],
                    review_ordinal=1,
                )
            )

        self.assertEqual(result.execution_status, "completed")
        self.assertEqual(len(observed), 1)
        self.assertFalse(observed[0]["allow_prompt_caching"])
        self.assertEqual(observed[0]["max_transport_retries"], 0)
        self.assertEqual(observed[0]["sdk_max_retries"], 0)

    def test_full_upload_path_binds_review_to_document_and_target(self) -> None:
        observed: list[dict] = []

        def structured_call(**kwargs):
            observed.append(kwargs)
            return json.dumps(
                {
                    "outcome": "attention_required",
                    "findings": [
                        {
                            "fact_category": "person_or_shareholder",
                            "review_result": "potential_mismatch",
                            "source_document_id": "document_0001",
                            "page_number": 1,
                            "extracted_fact_path": "relationships",
                            "evidence_excerpt": "GESELLSCHAFTER 100 Prozent",
                            "summary": "Review the extracted shareholder assignment.",
                        }
                    ],
                }
            )

        with (
            patch("services.extraction_service.route_uploaded_file", return_value=synthetic_plan()),
            patch(
                "services.extraction_service.build_deterministic_document_facts",
                return_value=resolved_synthetic_result(),
            ),
            patch("services.extraction_service.ENABLE_AI_DOCUMENT_REVIEW", True),
            patch("services.extraction_service.call_openai_structured", new=structured_call),
            patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", False),
        ):
            payload = asyncio.run(
                extract_payload_from_uploads(
                    [
                        UploadedFilePayload(
                            filename="synthetic-review.txt",
                            content_type="text/plain",
                            raw=b"synthetic",
                        )
                    ]
                )
            )

        validated = ExtractionResultContract.model_validate(payload)
        corporate = payload["corporate_result"]
        document_review = corporate["documents"][0]["ai_document_review"]
        target_review = corporate["targets"][0]["ai_document_review"]
        self.assertEqual(document_review, target_review)
        self.assertEqual(target_review["outcome"], "attention_required")
        self.assertEqual(len(validated.corporate_result.targets), 1)
        self.assertEqual(len(observed), 1)
        self.assertIn('"issued_at":', observed[0]["input_payload"])
        self.assertNotIn("P1234567", observed[0]["input_payload"])

    def test_grouped_target_reviews_do_not_receive_sibling_document_facts(self) -> None:
        observed: list[dict] = []

        def structured_call(**kwargs):
            observed.append(kwargs)
            return json.dumps(
                {"outcome": "no_supported_discrepancy", "findings": []}
            )

        plans = [
            synthetic_plan(text="GESELLSCHAFTER Synthetic Alpha Owner 100 Prozent"),
            synthetic_plan(text="GESELLSCHAFTER Synthetic Beta Owner 100 Prozent"),
        ]
        results = [
            resolved_synthetic_result(
                owner_name="Synthetic Alpha Owner",
                owner_id="owner-alpha",
            ),
            resolved_synthetic_result(
                owner_name="Synthetic Beta Owner",
                owner_id="owner-beta",
            ),
        ]
        with (
            patch("services.extraction_service.route_uploaded_file", side_effect=plans),
            patch(
                "services.extraction_service.build_deterministic_document_facts",
                side_effect=results,
            ),
            patch("services.extraction_service.ENABLE_AI_DOCUMENT_REVIEW", True),
            patch("services.extraction_service.call_openai_structured", new=structured_call),
            patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", False),
        ):
            payload = asyncio.run(
                extract_payload_from_uploads(
                    [
                        UploadedFilePayload(
                            filename="synthetic-alpha.txt",
                            content_type="text/plain",
                            raw=b"alpha",
                        ),
                        UploadedFilePayload(
                            filename="synthetic-beta.txt",
                            content_type="text/plain",
                            raw=b"beta",
                        ),
                    ]
                )
            )

        ExtractionResultContract.model_validate(payload)
        self.assertEqual(len(observed), 2)
        alpha_calls = [
            call for call in observed if "Synthetic Alpha Owner" in call["input_payload"]
        ]
        beta_calls = [
            call for call in observed if "Synthetic Beta Owner" in call["input_payload"]
        ]
        self.assertEqual(len(alpha_calls), 1)
        self.assertEqual(len(beta_calls), 1)
        self.assertNotIn("Synthetic Beta Owner", alpha_calls[0]["input_payload"])
        self.assertNotIn("Synthetic Alpha Owner", beta_calls[0]["input_payload"])

    def test_mixed_sensitive_page_skips_second_model_call(self) -> None:
        with (
            patch(
                "services.extraction_service.route_uploaded_file",
                return_value=synthetic_plan(
                    decision_trace=["mixed_sensitive_page_fail_closed"]
                ),
            ),
            patch(
                "services.extraction_service.build_deterministic_document_facts",
                return_value=resolved_synthetic_result(),
            ),
            patch("services.extraction_service.ENABLE_AI_DOCUMENT_REVIEW", True),
            patch("services.extraction_service.call_openai_structured") as structured_call,
            patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", False),
        ):
            payload = asyncio.run(
                extract_payload_from_uploads(
                    [
                        UploadedFilePayload(
                            filename="synthetic-review.txt",
                            content_type="text/plain",
                            raw=b"synthetic",
                        )
                    ]
                )
            )

        structured_call.assert_not_called()
        review = payload["corporate_result"]["targets"][0]["ai_document_review"]
        self.assertEqual(review["execution_status"], "not_executed")
        self.assertEqual(review["reason"], "privacy_guard")

    def test_full_upload_path_redacts_identity_lines_from_review_input(self) -> None:
        observed: list[dict] = []
        page = DocumentSegment(
            source_file="synthetic-review.txt",
            page=1,
            text=(
                "The appearing person presented Passport No X9999999.\n"
                "GESELLSCHAFTER Synthetic Parent GmbH 100 Prozent"
            ),
            extraction_method="pdf_text",
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[page],
            relevant_segments=[page],
            visual_pages=[],
            document_class="corporate_register_excerpt",
            decision_trace=["identity_line_redaction_required"],
        )

        def structured_call(**kwargs):
            observed.append(kwargs)
            return json.dumps(
                {"outcome": "no_supported_discrepancy", "findings": []}
            )

        with (
            patch("services.extraction_service.route_uploaded_file", return_value=plan),
            patch(
                "services.extraction_service.split_plan_for_operational_classes",
                return_value=[plan],
            ),
            patch(
                "services.extraction_service.build_deterministic_document_facts",
                return_value=resolved_synthetic_result(),
            ),
            patch("services.extraction_service.ENABLE_AI_DOCUMENT_REVIEW", True),
            patch("services.extraction_service.call_openai_structured", new=structured_call),
            patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", False),
        ):
            payload = asyncio.run(
                extract_payload_from_uploads(
                    [
                        UploadedFilePayload(
                            filename="synthetic-review.txt",
                            content_type="text/plain",
                            raw=b"synthetic",
                        )
                    ]
                )
            )

        ExtractionResultContract.model_validate(payload)
        self.assertEqual(len(observed), 1)
        self.assertNotIn("Passport", observed[0]["input_payload"])
        self.assertNotIn("X9999999", observed[0]["input_payload"])
        self.assertIn("GESELLSCHAFTER Synthetic Parent GmbH", observed[0]["input_payload"])

    def test_contract_binds_review_to_target_and_document_sources(self) -> None:
        review = AIDocumentReviewResult(
            execution_status="completed",
            outcome="no_supported_discrepancy",
            sources=[
                {"source_document_id": "document_0001", "reviewed_pages": [1]}
            ],
        )
        CorporateTargetContract.model_validate(
            {
                "target_entity_id": "target_1",
                "source_document_ids": ["document_0001"],
                "ai_document_review": review.model_dump(mode="json"),
            }
        )
        CorporateDocumentContract.model_validate(
            {
                "source_document_id": "document_0001",
                "ai_document_review": review.model_dump(mode="json"),
            }
        )
        with self.assertRaises(ValueError):
            CorporateTargetContract.model_validate(
                {
                    "target_entity_id": "target_1",
                    "source_document_ids": ["document_0002"],
                    "ai_document_review": review.model_dump(mode="json"),
                }
            )


if __name__ == "__main__":
    unittest.main()
