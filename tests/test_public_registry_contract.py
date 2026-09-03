from __future__ import annotations

import json
import unittest

import main

from api.response_schemas import JobStatusResponse
from services.registry.contract_examples import (
    agreement_registry_example,
    ambiguous_registry_example,
    completed_job_example,
    failed_job_example,
    not_attempted_registry_example,
    processing_job_example,
    resolved_corrected_registry_example,
    unavailable_registry_example,
)
from services.registry.schemas import RegistryCheckResult


class PublicRegistryContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.openapi = main.app.openapi()

    def test_registry_and_job_openapi_responses_are_typed(self):
        registry_schema = self.openapi["paths"]["/registry/at/check"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
        job_schema = self.openapi["paths"]["/jobs/{job_id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        self.assertNotEqual(registry_schema, {})
        self.assertNotEqual(job_schema, {})
        self.assertIn("RegistryCheckResult", registry_schema["$ref"])
        self.assertIn("JobStatusResponse", job_schema["$ref"])

    def test_target_alias_provenance_is_typed_in_openapi(self):
        schemas = self.openapi["components"]["schemas"]
        target_schema = schemas["CorporateTargetContract"]
        alias_reference = target_schema["properties"]["aliases"]["items"]["$ref"]
        alias_schema = schemas[alias_reference.rsplit("/", 1)[-1]]
        self.assertEqual(
            set(alias_schema["properties"]),
            {"name", "source_document_id"},
        )
        self.assertEqual(
            set(alias_schema["required"]),
            {"name", "source_document_id"},
        )
        self.assertFalse(alias_schema.get("additionalProperties", True))

    def test_automatic_fields_and_fact_layers_are_explicit(self):
        schemas = self.openapi["components"]["schemas"]
        registry = schemas["RegistryCheckResult"]
        for field in (
            "automatic_verification_attempted", "unique_company_resolved", "extracted_facts",
            "registry_observations", "resolved_verified_facts", "resolution_policy_id",
            "resolution_reason", "manual_review_required", "provider_request_count",
        ):
            self.assertIn(field, registry["properties"])
        fact = schemas["CompanyFactLayer"]
        self.assertEqual(
            set(fact["properties"]),
            {"company_name", "registration_number", "legal_form", "status", "address_or_seat"},
        )
        self.assertFalse(fact.get("additionalProperties", True))

    def test_policy_and_reasons_are_closed_safe_values(self):
        schemas = self.openapi["components"]["schemas"]
        serialized = json.dumps(schemas["RegistryCheckResult"])
        self.assertIn("firmenakte_unique_exact_identity_v1", serialized)
        for reason in (
            "provider_not_configured", "valid_fnr_identity_consistent",
            "identity_ambiguous_or_conflicting", "search_pagination_incomplete",
            "prior_attempt_outcome_unknown",
        ):
            self.assertIn(reason, serialized)

    def test_completed_job_paths_and_legacy_job_validate(self):
        resolved = resolved_corrected_registry_example()
        job = completed_job_example(registry_check=resolved)
        serialized = job.model_dump(mode="json")
        self.assertEqual(serialized["result"]["registry_check"]["resolution_policy_id"], "firmenakte_unique_exact_identity_v1")
        self.assertEqual(serialized["result"]["corporate_result"]["registry_check"], serialized["result"]["registry_check"])
        statuses = {
            item["normalized_field"]: item["resolution_status"]
            for item in serialized["result"]["registry_check"]["contradictions"]
        }
        self.assertEqual(statuses["company.registration_number"], "resolved_by_explicit_policy")
        self.assertEqual(statuses["company.registered_address"], "no_action_required")
        self.assertEqual(statuses["company.status"], "no_action_required")

        mixed_payload = serialized
        mixed_payload["result"]["document_result_type"] = "mixed"
        mixed_payload["result"].pop("registry_check")
        mixed_payload["result"]["identity_result"] = {
            "holders": [{"name": "Synthetic Holder"}]
        }
        mixed = JobStatusResponse.model_validate(mixed_payload).model_dump(mode="json", exclude_none=True)
        mixed_statuses = {
            item["normalized_field"]: item["resolution_status"]
            for item in mixed["result"]["corporate_result"]["registry_check"]["contradictions"]
        }
        self.assertEqual(mixed_statuses, statuses)
        legacy = completed_job_example(registry_check=None)
        legacy_serialized = legacy.model_dump(mode="json", exclude_none=True)
        self.assertNotIn("registry_check", legacy_serialized["result"])
        JobStatusResponse.model_validate(legacy_serialized)

    def test_provider_only_contract_entries_are_closed_without_overwriting_extraction(self):
        serialized = resolved_corrected_registry_example().model_dump(mode="json", exclude_none=True)
        closed = {"resolved_by_explicit_policy", "no_action_required"}
        self.assertFalse(serialized["manual_review_required"])
        self.assertTrue(all(item["resolution_status"] in closed for item in serialized["contradictions"]))
        self.assertNotIn("status", serialized["extracted_facts"])
        self.assertNotIn("address_or_seat", serialized["extracted_facts"])
        self.assertIn("status", serialized["registry_observations"])
        self.assertIn("address_or_seat", serialized["registry_observations"])

    def test_all_synthetic_contract_examples_validate(self):
        for result in (
            resolved_corrected_registry_example(), agreement_registry_example(),
            ambiguous_registry_example(), unavailable_registry_example(),
            not_attempted_registry_example(),
        ):
            RegistryCheckResult.model_validate(result.model_dump(mode="json"))
        for job in (completed_job_example(), processing_job_example(), failed_job_example()):
            JobStatusResponse.model_validate(job.model_dump(mode="json", exclude_none=True))
        failed_payload = failed_job_example().model_dump(mode="json", exclude_none=True)
        for status in ("timed_out", "interrupted"):
            with self.subTest(status=status):
                JobStatusResponse.model_validate({**failed_payload, "status": status})

    def test_schema_and_examples_exclude_sensitive_provider_sections(self):
        schemas = self.openapi["components"]["schemas"]
        relevant = {
            key: value
            for key, value in schemas.items()
            if key == "RegistryCheckResult" or key.startswith("Public") or key == "CompanyFactLayer"
        }
        serialized = json.dumps(relevant)
        examples = json.dumps(
            {
                "resolved": resolved_corrected_registry_example().model_dump(mode="json"),
                "ambiguous": ambiguous_registry_example().model_dump(mode="json"),
            }
        )
        for forbidden in (
            "persons", "assignments", "ownership", "ubo", "financial",
            "documents", "gisa", "coordinates", "latitude", "longitude", "hash",
            "raw_source", "api_key", "x-api-key",
        ):
            self.assertNotIn(forbidden, serialized.casefold())
            self.assertNotIn(forbidden, examples.casefold())


if __name__ == "__main__":
    unittest.main()
