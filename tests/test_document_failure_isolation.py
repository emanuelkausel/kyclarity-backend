"""Adversarial coverage for atomic, document-scoped extraction failures."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from api.response_schemas import ExtractionResultContract, project_public_extraction_result
from config.runtime import DocumentSegment, FileIngestionPlan, UploadedFilePayload
from schemas import ChunkExtractionResult, Entity, Relationship
from services import extraction_service


def _plan(filename: str, company_name: str, owner_name: str) -> FileIngestionPlan:
    segment = DocumentSegment(
        source_file=filename,
        page=1,
        text=(
            f"FIRMA\n{company_name}\n"
            f"GESELLSCHAFTER/IN\n{owner_name} owns 100 % of {company_name}\n"
            "STAMMKAPITAL EUR 35.000"
        ),
    )
    return FileIngestionPlan(
        pipeline="text",
        segments=[segment],
        visual_pages=[],
        relevant_segments=[segment],
        document_class="corporate_register_excerpt",
    )


def _resolved_result(
    company_name: str,
    owner_name: str,
    *,
    registration_number: str,
) -> ChunkExtractionResult:
    return ChunkExtractionResult(
        entities=[
            Entity(
                entity_id=f"company-{registration_number}",
                entity_type="company",
                name=company_name,
                canonical_name=company_name.casefold(),
                jurisdiction="AT",
                registration_number=registration_number,
                evidence_text=company_name,
                confidence="high",
            ),
            Entity(
                entity_id=f"owner-{registration_number}",
                entity_type="person",
                name=owner_name,
                canonical_name=owner_name.casefold(),
                evidence_text=owner_name,
                confidence="high",
            ),
        ],
        relationships=[
            Relationship(
                relationship_id=f"ownership-{registration_number}",
                from_entity_name=owner_name,
                to_entity_name=company_name,
                relationship_type="owns",
                ownership_percent=100.0,
                ownership_basis="direct",
                evidence_text=f"{owner_name} owns 100 % of {company_name}",
                confidence="high",
            )
        ],
        ambiguities=[],
    )


class DocumentFailureIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_late_runtime_error_rolls_back_partial_document_accumulators(self) -> None:
        failed_plan = _plan(
            "failed.txt",
            "Discarded Synthetic GmbH",
            "Discarded Synthetic Owner",
        )
        valid_plan = _plan(
            "valid.txt",
            "Surviving Synthetic GmbH",
            "Surviving Synthetic Owner",
        )
        plans = {"failed.txt": failed_plan, "valid.txt": valid_plan}
        results = {
            "failed.txt": _resolved_result(
                "Discarded Synthetic GmbH",
                "Discarded Synthetic Owner",
                registration_number="FN 111111 a",
            ),
            "valid.txt": _resolved_result(
                "Surviving Synthetic GmbH",
                "Surviving Synthetic Owner",
                registration_number="FN 222222 b",
            ),
        }

        def deterministic_result(plan: FileIngestionPlan):
            return results[plan.segments[0].source_file], True, []

        original_stamp = extraction_service._stamp_result_document_provenance
        failed_document_stamp_count = 0

        def fail_during_final_stamp(result: ChunkExtractionResult, **kwargs):
            nonlocal failed_document_stamp_count
            if kwargs["source_document_id"] == "document_0001":
                failed_document_stamp_count += 1
                if failed_document_stamp_count == 2:
                    raise RuntimeError(
                        "secret partial document evidence must not escape"
                    )
            return original_stamp(result, **kwargs)

        registry = AsyncMock(side_effect=lambda payload: payload)
        uploads = [
            UploadedFilePayload(
                filename="failed.txt",
                content_type="text/plain",
                raw=b"failed",
            ),
            UploadedFilePayload(
                filename="valid.txt",
                content_type="text/plain",
                raw=b"valid",
            ),
        ]
        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=deterministic_result,
        ), patch(
            "services.extraction_service._stamp_result_document_provenance",
            side_effect=fail_during_final_stamp,
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            payload = await extraction_service.extract_payload_from_uploads(uploads)

        corporate = payload["corporate_result"]
        self.assertTrue(payload["partial"])
        self.assertEqual(failed_document_stamp_count, 2)
        self.assertEqual(len(corporate["targets"]), 1)
        self.assertIn("Surviving Synthetic GmbH", str(corporate["targets"]))
        self.assertNotIn("Discarded Synthetic GmbH", str(corporate["targets"]))
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0001"],
        )
        self.assertEqual(len(payload["processing_errors"]), 1)
        self.assertEqual(
            payload["processing_errors"][0]["source_document_id"],
            "document_0001",
        )
        self.assertEqual(
            payload["processing_errors"][0]["stage"],
            "document_stamping",
        )
        self.assertEqual(
            payload["processing_errors"][0]["message"],
            "Local document processing failed for this upload.",
        )
        self.assertNotIn("details", payload["processing_errors"][0])
        failed_document = next(
            document
            for document in corporate["documents"]
            if document["source_document_id"] == "document_0001"
        )
        self.assertEqual(
            failed_document["processing_errors"],
            payload["processing_errors"],
        )
        self.assertNotIn(
            "secret partial document evidence",
            str(payload["processing_errors"]),
        )
        registry.assert_awaited_once()
        ExtractionResultContract.model_validate(payload)

    async def test_http_413_is_scoped_and_valid_second_document_continues(self) -> None:
        oversized_plan = _plan(
            "oversized.txt",
            "Oversized Synthetic GmbH",
            "Oversized Synthetic Owner",
        )
        valid_plan = _plan(
            "valid.txt",
            "Second Synthetic GmbH",
            "Second Synthetic Owner",
        )
        plans = {"oversized.txt": oversized_plan, "valid.txt": valid_plan}
        valid_result = _resolved_result(
            "Second Synthetic GmbH",
            "Second Synthetic Owner",
            registration_number="FN 333333 c",
        )

        def deterministic_result(plan: FileIngestionPlan):
            if plan.segments[0].source_file == "oversized.txt":
                return None, False, []
            return valid_result, True, []

        forbidden_detail = "Document number X1234567; Date of birth 01.02.1990"
        upstream_call = AsyncMock(
            side_effect=HTTPException(status_code=413, detail=forbidden_detail)
        )
        registry = AsyncMock(side_effect=lambda payload: payload)
        uploads = [
            UploadedFilePayload(
                filename="oversized.txt",
                content_type="text/plain",
                raw=b"oversized",
            ),
            UploadedFilePayload(
                filename="valid.txt",
                content_type="text/plain",
                raw=b"valid",
            ),
        ]
        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=deterministic_result,
        ), patch(
            "services.extraction_service.process_single_document_call",
            new=upstream_call,
        ), patch(
            "services.extraction_service.maybe_attach_registry_check",
            new=registry,
        ):
            payload = await extraction_service.extract_payload_from_uploads(uploads)

        corporate = payload["corporate_result"]
        self.assertTrue(payload["partial"])
        self.assertEqual(len(corporate["targets"]), 1)
        self.assertIn("Second Synthetic GmbH", str(corporate["targets"]))
        self.assertNotIn("Oversized Synthetic GmbH", str(corporate["targets"]))
        self.assertEqual(
            corporate["dossier"]["unresolved_source_document_ids"],
            ["document_0001"],
        )
        self.assertEqual(upstream_call.await_count, 1)
        self.assertEqual(len(payload["processing_errors"]), 1)
        self.assertEqual(
            payload["processing_errors"][0]["source_document_id"],
            "document_0001",
        )
        self.assertEqual(
            payload["processing_errors"][0]["type"],
            "local_processing_failure",
        )
        self.assertEqual(
            payload["processing_errors"][0]["message"],
            "Local document processing failed for this upload.",
        )
        self.assertNotIn("details", payload["processing_errors"][0])
        failed_document = next(
            document
            for document in corporate["documents"]
            if document["source_document_id"] == "document_0001"
        )
        self.assertEqual(
            failed_document["processing_errors"],
            payload["processing_errors"],
        )
        self.assertNotIn(forbidden_detail, str(payload))
        registry.assert_awaited_once()
        ExtractionResultContract.model_validate(payload)

    async def test_failed_identity_plus_valid_other_uses_the_substantive_other_variant(self) -> None:
        identity_segment = DocumentSegment(
            source_file="failed-identity.txt",
            page=1,
            text="Synthetic identity input",
        )
        other_segment = DocumentSegment(
            source_file="valid-other.txt",
            page=1,
            text="Synthetic narrative record",
        )
        plans = {
            "failed-identity.txt": FileIngestionPlan(
                pipeline="text",
                segments=[identity_segment],
                visual_pages=[],
                relevant_segments=[identity_segment],
                document_class="identity_document",
            ),
            "valid-other.txt": FileIngestionPlan(
                pipeline="text",
                segments=[other_segment],
                visual_pages=[],
                relevant_segments=[other_segment],
                document_class="generic_unstructured_document",
            ),
        }
        other_result = ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id="narrative-record",
                    entity_type="document",
                    name="Synthetic Narrative Record",
                    canonical_name="synthetic narrative record",
                    evidence_text="Synthetic narrative record",
                    confidence="high",
                )
            ],
            relationships=[],
            ambiguities=[],
        )

        def deterministic_result(plan: FileIngestionPlan):
            if plan.document_class == "identity_document":
                raise RuntimeError("identity document details must not escape")
            return other_result, True, []

        uploads = [
            UploadedFilePayload(
                filename="failed-identity.txt",
                content_type="text/plain",
                raw=b"failed identity",
            ),
            UploadedFilePayload(
                filename="valid-other.txt",
                content_type="text/plain",
                raw=b"valid other",
            ),
        ]
        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=deterministic_result,
        ):
            payload = await extraction_service.extract_payload_from_uploads(uploads)

        public_payload = project_public_extraction_result(payload)
        self.assertEqual(public_payload["document_result_type"], "other")
        self.assertTrue(public_payload["partial"])
        self.assertIn("other_result", public_payload)
        self.assertNotIn("identity_result", public_payload)
        self.assertEqual(
            public_payload["routing"]["pages_by_class"],
            {"corporate": 0, "identity": 1, "other": 1},
        )
        self.assertEqual(
            public_payload["processing_errors"][0]["source_document_id"],
            "document_0001",
        )
        self.assertNotIn("identity document details", str(public_payload))


if __name__ == "__main__":
    unittest.main()
