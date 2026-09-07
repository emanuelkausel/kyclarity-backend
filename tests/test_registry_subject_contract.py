"""Synthetic regressions for the public corporate registry-subject contract."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from api.response_schemas import (
    ExtractionResultContract,
    RegistrySubjectContract,
    project_public_extraction_result,
)
from config.runtime import ExtractionJob
from services import runtime_state_store as runtime_state_module
from services.job_service import create_job, get_job, serialize_job, update_job
from services.registry.schemas import ExtractedCompanyData
from services.runtime_state_store import SQLiteRuntimeStateStore


REGISTRY_SUBJECT_FIELDS = (
    "company_name",
    "registration_number",
    "legal_form",
    "address",
    "seat",
    "status",
    "managing_directors",
)


def _registry_subject() -> dict:
    return ExtractedCompanyData(
        company_name="Synthetic Registry Subject",
        registration_number="SYN-0001",
        legal_form="Synthetic Form",
        address="Synthetic Address",
        seat="Synthetic Seat",
        status=None,
        managing_directors=["Synthetic Director"],
    ).model_dump(mode="json")


def _corporate_result() -> dict:
    provenance = {
        "source_document_id": "synthetic-document-1",
        "source_file": "synthetic-input.txt",
        "page": 1,
        "evidence_text": "Synthetic registry subject assertion",
        "extraction_method": "deterministic_parser",
    }
    entity = {
        "id": "synthetic-company-1",
        "type": "company",
        "name": "Synthetic Registry Subject",
        **provenance,
        "evidence_references": [dict(provenance)],
    }
    upstream_entity = {
        "id": "synthetic-company-2",
        "type": "company",
        "name": "Synthetic Upstream Company",
        **provenance,
        "evidence_references": [dict(provenance)],
    }
    candidate_entity = {
        "id": "synthetic-person-1",
        "type": "person",
        "name": "Synthetic Manager",
        **provenance,
        "evidence_references": [dict(provenance)],
    }
    ubo_analysis = {
        "target_entity": "Synthetic Registry Subject",
        "target_entity_id": "synthetic-company-1",
        "ubo_list": [],
        "ownership_ubos": [],
        "fallback_candidates": [
            {
                "person_name": "Synthetic Manager",
                "control_basis": ["senior_managing_official"],
                "chains": [],
                "is_fallback_ubo": False,
                "confidence": "medium",
                "ubo_entity_id": "synthetic-person-1",
            }
        ],
        "direct_ownership_layer_complete": True,
        "ultimate_ownership_chain_complete": False,
        "resolved_direct_ownership_percent": 100.0,
        "resolved_ultimate_ownership_percent": 0.0,
        "unresolved_upstream_entities": ["Synthetic Upstream Company"],
        "ubo_resolution_status": "fallback_candidate",
    }
    entities = [entity, upstream_entity, candidate_entity]
    quality = {
        "confidence": "medium",
        "evidence_strength": "moderate",
        "evidence_coverage": "partial",
    }
    ai_document_review = {
        "method": "openai_document_review_v1",
        "execution_status": "completed",
        "outcome": "no_supported_discrepancy",
        "sources": [
            {
                "source_document_id": "synthetic-document-1",
                "reviewed_pages": [1],
            }
        ],
        "findings": [],
        "reason": None,
    }
    target = {
        "target_entity_id": "synthetic-company-1",
        "target_scope_id": "synthetic-company-1",
        "source_document_ids": ["synthetic-document-1"],
        "entities": copy.deepcopy(entities),
        "relationships": [],
        "graph": {"target_entity_id": "synthetic-company-1"},
        "ubo_analysis": copy.deepcopy(ubo_analysis),
        "quality": copy.deepcopy(quality),
        "registry_subject": _registry_subject(),
        "ai_document_review": copy.deepcopy(ai_document_review),
        "result_status": "review",
    }
    corporate = {
        "entities": entities,
        "relationships": [],
        "graph": {"target_entity_id": "synthetic-company-1"},
        "ubo_analysis": ubo_analysis,
        "quality": quality,
        "targets": [target],
        "documents": [
            {
                "source_document_id": "synthetic-document-1",
                "target_entity_ids": ["synthetic-company-1"],
                "target_scope_ids": ["synthetic-company-1"],
                "document_kind": "corporate_register_excerpt",
                "issued_at": "2026-01-01",
                "as_of_date": "2026-01-01",
                "registration_date": None,
                "is_historical": False,
                "freshness_status": "current",
                "freshness_age_days": 0,
                "source_label": "Synthetic register excerpt",
                "ai_document_review": copy.deepcopy(ai_document_review),
            }
        ],
        "dossier": {
            "source_document_ids": ["synthetic-document-1"],
            "target_entity_ids": ["synthetic-company-1"],
            "target_scope_ids": ["synthetic-company-1"],
            "target_count": 1,
            "entity_count": 3,
            "relationship_count": 0,
            "result_scope_count": 1,
            "result_status": "review",
            "result_counts": {
                "complete": 0,
                "partial": 0,
                "review": 1,
                "failed": 0,
            },
            "confidence_counts": {
                "high": 0,
                "medium": 1,
                "low": 0,
                "unknown": 0,
            },
        },
    }
    return {
        **copy.deepcopy(corporate),
        "document_result_type": "corporate",
        "corporate_result": corporate,
    }


def _assert_complete_subjects(test_case: unittest.TestCase, result: dict) -> None:
    subjects = (
        result["corporate_result"]["targets"][0]["registry_subject"],
        result["targets"][0]["registry_subject"],
    )
    for subject in subjects:
        test_case.assertEqual(tuple(subject), REGISTRY_SUBJECT_FIELDS)
        test_case.assertIn("status", subject)
        test_case.assertIsNone(subject["status"])


def _assert_enriched_fields(test_case: unittest.TestCase, result: dict) -> None:
    corporate = result["corporate_result"]
    target = corporate["targets"][0]
    for analysis in (corporate["ubo_analysis"], target["ubo_analysis"]):
        test_case.assertTrue(analysis["direct_ownership_layer_complete"])
        test_case.assertFalse(analysis["ultimate_ownership_chain_complete"])
        test_case.assertEqual(analysis["resolved_direct_ownership_percent"], 100.0)
        test_case.assertEqual(analysis["resolved_ultimate_ownership_percent"], 0.0)
        test_case.assertEqual(
            analysis["unresolved_upstream_entities"],
            ["Synthetic Upstream Company"],
        )
        test_case.assertEqual(analysis["ubo_resolution_status"], "fallback_candidate")
        test_case.assertEqual(len(analysis["fallback_candidates"]), 1)
        test_case.assertFalse(analysis["fallback_candidates"][0]["is_fallback_ubo"])
        test_case.assertEqual(
            analysis["fallback_candidates"][0]["ubo_entity_id"],
            "synthetic-person-1",
        )

    document = corporate["documents"][0]
    test_case.assertEqual(document["document_kind"], "corporate_register_excerpt")
    test_case.assertEqual(document["as_of_date"], "2026-01-01")
    test_case.assertIn("registration_date", document)
    test_case.assertIsNone(document["registration_date"])
    test_case.assertEqual(
        document["ai_document_review"],
        target["ai_document_review"],
    )
    test_case.assertEqual(target["result_status"], "review")
    test_case.assertEqual(corporate["dossier"]["result_status"], "review")
    test_case.assertEqual(
        corporate["dossier"]["result_counts"],
        {"complete": 0, "partial": 0, "review": 1, "failed": 0},
    )


class RegistrySubjectContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.database_path = str(Path(self.temporary_directory.name) / "runtime.sqlite3")
        runtime_state_module.reset_runtime_state_store()
        self._install_store()

    def tearDown(self) -> None:
        runtime_state_module.reset_runtime_state_store()
        self.temporary_directory.cleanup()

    def _install_store(self) -> None:
        runtime_state_module._runtime_state_store = SQLiteRuntimeStateStore(self.database_path)

    def test_registry_subject_requires_all_seven_allowlisted_fields(self) -> None:
        subject = _registry_subject()

        self.assertEqual(
            set(RegistrySubjectContract.model_json_schema()["required"]),
            set(REGISTRY_SUBJECT_FIELDS),
        )
        for field_name in REGISTRY_SUBJECT_FIELDS:
            with self.subTest(field_name=field_name), self.assertRaises(ValidationError):
                RegistrySubjectContract.model_validate(
                    {key: value for key, value in subject.items() if key != field_name}
                )

    def test_synchronous_projection_preserves_unknown_status_as_json_null(self) -> None:
        projected = project_public_extraction_result(_corporate_result())
        wire_payload = json.dumps(projected)

        decoded = json.loads(wire_payload)
        _assert_complete_subjects(self, decoded)
        _assert_enriched_fields(self, decoded)
        ExtractionResultContract.model_validate_json(wire_payload)

    def test_persisted_job_serialization_preserves_unknown_status_as_json_null(self) -> None:
        job = ExtractionJob(
            job_id="synthetic-job-1",
            client_id="synthetic-client-1",
            request_id="synthetic-request-1",
            status="queued",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            files=["synthetic-input.txt"],
        )
        create_job(job)
        update_job(job, status="completed", result=_corporate_result())

        # Reload from SQLite so the assertion covers the durable async boundary,
        # not only the request-local dataclass instance.
        runtime_state_module.reset_runtime_state_store()
        self._install_store()
        reloaded_job = get_job(job.job_id)
        self.assertIsNotNone(reloaded_job)

        serialized_result = serialize_job(reloaded_job)["result"]
        wire_payload = json.dumps(serialized_result)

        decoded = json.loads(wire_payload)
        _assert_complete_subjects(self, decoded)
        _assert_enriched_fields(self, decoded)
        ExtractionResultContract.model_validate_json(wire_payload)


if __name__ == "__main__":
    unittest.main()
