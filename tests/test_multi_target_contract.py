from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from api.response_schemas import CorporateExtractionResultContract
from config.runtime import DocumentSegment, FileIngestionPlan, UploadedFilePayload
from schemas import ChunkExtractionResult, Entity, Relationship
from services.extraction_service import extract_payload_from_uploads


def _plan(filename: str, target_name: str, *, partnership: bool = False) -> FileIngestionPlan:
    role_text = "UNBESCHRAENKT HAFTENDE GESELLSCHAFTER" if partnership else "GESELLSCHAFTER 100 %"
    segment = DocumentSegment(
        source_file=filename,
        page=1,
        text=f"FIRMA\n{target_name}\n{role_text}",
    )
    return FileIngestionPlan(
        pipeline="text",
        segments=[segment],
        visual_pages=[],
        relevant_segments=[segment],
        document_class="partnership_register" if partnership else "corporate_register_excerpt",
    )


def _deterministic_result(plan: FileIngestionPlan) -> tuple[ChunkExtractionResult, bool, list[str]]:
    target_name = plan.segments[0].text.splitlines()[1]
    partnership = plan.document_class == "partnership_register"
    actor_name = f"{'General Partner' if partnership else 'Owner'} of {target_name}"
    actor_type = "company" if partnership else "person"
    evidence = plan.segments[0].text
    relationship_type = "general_partner_of" if partnership else "owns"
    return (
        ChunkExtractionResult(
            entities=[
                Entity(
                    entity_id=f"target-{target_name}",
                    entity_type="company",
                    name=target_name,
                    canonical_name=target_name.casefold(),
                    registration_number=f"REG-{target_name}",
                    evidence_text=evidence,
                    confidence="high",
                ),
                Entity(
                    entity_id=f"actor-{target_name}",
                    entity_type=actor_type,
                    name=actor_name,
                    canonical_name=actor_name.casefold(),
                    evidence_text=evidence,
                    confidence="high",
                ),
            ],
            relationships=[
                Relationship(
                    relationship_id=f"relationship-{target_name}",
                    from_entity_name=actor_name,
                    to_entity_name=target_name,
                    relationship_type=relationship_type,
                    ownership_percent=None if partnership else 100,
                    ownership_basis="unknown" if partnership else "direct",
                    evidence_text=evidence,
                    confidence="high",
                )
            ],
            ambiguities=[],
        ),
        True,
        [],
    )


class MultiTargetContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_combined_upload_keeps_six_targets_document_local(self) -> None:
        names = [f"Synthetic Target {index} GmbH" for index in range(1, 7)]
        plans = {
            f"synthetic-{index}.txt": _plan(
                f"synthetic-{index}.txt",
                name if index != 1 else "Synthetic Target 1 GmbH & Co KG",
                partnership=index == 1,
            )
            for index, name in enumerate(names, start=1)
        }
        uploads = [
            UploadedFilePayload(filename=filename, content_type="text/plain", raw=filename.encode())
            for filename in plans
        ]

        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda _raw, filename, _content_type: plans[filename],
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=_deterministic_result,
        ), patch(
            "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT",
            False,
        ):
            payload = await extract_payload_from_uploads(uploads)

        corporate = payload["corporate_result"]
        validated_contract = CorporateExtractionResultContract.model_validate(corporate)
        self.assertEqual(corporate["graph"]["target_resolution_status"], "multiple_targets")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(len(corporate["documents"]), 6)
        self.assertEqual(len(corporate["targets"]), 6)
        self.assertEqual(len(validated_contract.targets), 6)
        self.assertEqual(len({target["target_entity_id"] for target in corporate["targets"]}), 6)
        self.assertTrue(all(candidate["entity_id"] for candidate in corporate["graph"]["target_candidates"]))
        self.assertNotIn("registry_check", corporate)

        for target in corporate["targets"]:
            self.assertEqual(
                target["registry_check"]["resolution_reason"],
                "automatic_check_disabled",
            )
            self.assertFalse(
                target["registry_check"]["automatic_verification_attempted"]
            )
            self.assertEqual(target["registry_check"]["provider_request_count"], 0)
            self.assertEqual(
                target["registry_check"]["target_entity_id"],
                target["target_scope_id"],
            )
            self.assertEqual(len(target["source_document_ids"]), 1)
            expected_document_id = target["source_document_ids"][0]
            for fact in [*target["entities"], *target["relationships"]]:
                self.assertEqual(fact["source_document_id"], expected_document_id)
                self.assertTrue(fact["source_file"])
                self.assertEqual(fact["page"], 1)
                self.assertTrue(fact["evidence_text"])
                self.assertTrue(fact["extraction_method"])
                self.assertTrue(fact["evidence_references"])

        wrong_scope = deepcopy(corporate)
        wrong_check = wrong_scope["targets"][0]["registry_check"]
        wrong_check["target_entity_id"] = "unrelated-target-scope"
        wrong_check["requested_target_entity_id"] = "unrelated-target-scope"
        with self.assertRaisesRegex(ValidationError, "target_scope_id"):
            CorporateExtractionResultContract.model_validate(wrong_scope)

    async def test_single_target_preserves_legacy_projection(self) -> None:
        filename = "single-company.txt"
        plan = _plan(filename, "Single Synthetic GmbH")
        with patch("services.extraction_service.route_uploaded_file", return_value=plan), patch(
            "services.extraction_service.build_deterministic_document_facts",
            side_effect=_deterministic_result,
        ), patch(
            "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT",
            False,
        ):
            payload = await extract_payload_from_uploads(
                [UploadedFilePayload(filename=filename, content_type="text/plain", raw=b"synthetic")]
            )

        corporate = payload["corporate_result"]
        validated_contract = CorporateExtractionResultContract.model_validate(corporate)
        self.assertEqual(payload["graph"]["target_entity_id"], corporate["graph"]["target_entity_id"])
        self.assertEqual(len(corporate["targets"]), 1)
        self.assertEqual(len(validated_contract.targets), 1)
        self.assertEqual(corporate["targets"][0]["target_entity_id"], corporate["graph"]["target_entity_id"])
        self.assertEqual(
            corporate["targets"][0]["target_scope_id"],
            corporate["graph"]["target_entity_id"],
        )
        self.assertIn(
            corporate["targets"][0]["target_scope_id"],
            {entity["id"] for entity in corporate["entities"]},
        )
        self.assertEqual(
            corporate["documents"][0]["target_scope_ids"],
            [corporate["graph"]["target_entity_id"]],
        )
        self.assertEqual(corporate["dossier"]["target_entity_ids"], [corporate["graph"]["target_entity_id"]])
        self.assertEqual(corporate["dossier"]["target_scope_ids"], [corporate["graph"]["target_entity_id"]])
        self.assertEqual(corporate["registry_check"], corporate["targets"][0]["registry_check"])
        self.assertEqual(payload["registry_check"], corporate["registry_check"])
        self.assertEqual(
            corporate["registry_check"]["resolution_reason"],
            "automatic_check_disabled",
        )

        global_only = deepcopy(corporate)
        global_only["targets"][0]["registry_check"] = None
        with self.assertRaisesRegex(ValidationError, "must mirror"):
            CorporateExtractionResultContract.model_validate(global_only)


if __name__ == "__main__":
    unittest.main()
