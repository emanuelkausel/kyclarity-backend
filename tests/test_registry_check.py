"""Regression tests for Austrian registry matching, reconciliation, and API wiring."""

from __future__ import annotations

import asyncio
import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from services.registry.matching import choose_best_match
from services.registry.mock_provider import MockAustrianRegistryProvider
from services.registry.provider_interface import RegistryProvider, RegistryProviderTransportError
from services.registry.reconciliation import maybe_attach_registry_check, reconcile_company_data, run_austrian_registry_check
from services.registry.schemas import ExtractedCompanyData, RegistryCompanyData


def sample_registry_company(**overrides) -> RegistryCompanyData:
    payload = {
        "company_name": "Acme GmbH",
        "registration_number": "FN 123456 a",
        "legal_form": "Gesellschaft m.b.H.",
        "address": "Musterstrasse 1, 1010 Wien",
        "seat": "Wien",
        "status": "active",
        "managing_directors": ["Alice Example"],
    }
    payload.update(overrides)
    return RegistryCompanyData.model_validate(payload)


class RegistryMatchingTests(unittest.TestCase):
    def test_prefers_exact_registration_number_match(self):
        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme GesmbH",
                "registration_number": "FN123456a",
                "legal_form": "GmbH",
                "seat": "Wien",
            }
        )
        best_match = choose_best_match(extracted, [sample_registry_company()])
        self.assertIsNotNone(best_match)
        self.assertEqual(best_match.matched_by, "registration_number")
        self.assertEqual(best_match.confidence_score, 1.0)

    def test_matches_name_seat_and_legal_form_without_registration_number(self):
        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme GesmbH",
                "legal_form": "GmbH",
                "seat": "Wien",
            }
        )
        best_match = choose_best_match(extracted, [sample_registry_company()])
        self.assertIsNotNone(best_match)
        self.assertGreaterEqual(best_match.confidence_score, 0.8)

    def test_returns_none_for_ambiguous_top_candidates(self):
        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme Holding GmbH",
                "legal_form": "GmbH",
                "seat": "Wien",
            }
        )
        best_match = choose_best_match(
            extracted,
            [
                sample_registry_company(company_name="Acme Holding GmbH", seat="Wien"),
                sample_registry_company(company_name="Acme Holding GesmbH", seat="Wien"),
            ],
        )
        self.assertIsNone(best_match)


class RegistryReconciliationTests(unittest.TestCase):
    def test_marks_missing_and_mismatch_fields(self):
        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme GmbH",
                "registration_number": "FN 123456 a",
                "legal_form": "GmbH",
                "seat": "Wien",
                "status": "inactive",
                "managing_directors": [],
            }
        )
        result = reconcile_company_data(extracted, sample_registry_company(), confidence_score=1.0)
        self.assertEqual(result.overall_status, "mismatch_found")
        statuses = {comparison.field_name: comparison.status for comparison in result.field_comparisons}
        self.assertEqual(statuses["company_name"], "confirmed")
        self.assertEqual(statuses["status"], "mismatch")
        self.assertEqual(statuses["managing_directors"], "missing_in_extraction")
        self.assertIn("managing_directors", result.suggested_enrichments)

    def test_optional_directors_missing_on_both_sides_do_not_degrade_result(self):
        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme GmbH",
                "registration_number": "FN 123456 a",
                "legal_form": "GmbH",
                "seat": "Wien",
                "status": "active",
                "managing_directors": [],
            }
        )
        registry_company = sample_registry_company(managing_directors=[])
        result = reconcile_company_data(extracted, registry_company, confidence_score=1.0)
        statuses = {comparison.field_name: comparison.status for comparison in result.field_comparisons}
        self.assertEqual(statuses["managing_directors"], "confirmed")
        self.assertEqual(result.overall_status, "verified")

    def test_provider_lookup_works_with_mock_provider(self):
        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme GesmbH",
                "registration_number": "FN123456a",
                "legal_form": "GmbH",
                "seat": "Wien",
                "status": "active",
                "managing_directors": ["Alice Example"],
            }
        )
        provider = MockAustrianRegistryProvider([sample_registry_company()])
        result = asyncio.run(run_austrian_registry_check(extracted, provider=provider))
        self.assertEqual(result.overall_status, "verified")
        self.assertEqual(result.confidence_score, 1.0)

    def test_provider_failure_falls_back_to_insufficient_data(self):
        class FailingProvider(RegistryProvider):
            async def search_company(self, query: str) -> list[RegistryCompanyData]:
                raise RegistryProviderTransportError("boom")

            async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
                raise RegistryProviderTransportError("boom")

        extracted = ExtractedCompanyData.model_validate(
            {
                "company_name": "Acme GmbH",
                "registration_number": "FN 123456 a",
            }
        )
        result = asyncio.run(run_austrian_registry_check(extracted, provider=FailingProvider()))
        self.assertEqual(result.overall_status, "insufficient_data")
        self.assertEqual(result.confidence_score, 0.0)
        self.assertEqual(result.field_comparisons, [])


class RegistryEndpointTests(unittest.TestCase):
    def setUp(self):
        os.environ["KYCLARITY_SERVICE_CREDENTIALS_JSON"] = json.dumps(
            {
                "credentials": [
                    {
                        "client_id": "extract-client",
                        "api_key": "test-secret",
                        "scopes": ["extract:run", "jobs:create", "jobs:read"],
                        "rate_limit_per_minute": 1000,
                        "burst_limit": 200,
                    }
                ]
            }
        )
        main.reset_job_worker_state()
        main.reset_job_spool_store()
        main.reset_auth_runtime_state()
        main.reset_runtime_state_store()
        self.client = TestClient(main.app, raise_server_exceptions=False)

    def test_registry_check_endpoint_uses_mock_provider(self):
        provider = MockAustrianRegistryProvider([sample_registry_company()])
        with patch("services.registry.reconciliation.build_austrian_registry_provider", return_value=provider):
            response = self.client.post(
                "/registry/at/check",
                headers={"X-API-Key": "test-secret"},
                json={
                    "company": {
                        "company_name": "Acme GesmbH",
                        "registration_number": "FN123456a",
                        "legal_form": "GmbH",
                        "seat": "Wien",
                    }
                },
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["overall_status"], "partially_verified")
        self.assertEqual(payload["field_comparisons"][0]["field_name"], "company_name")
        self.assertNotIn("raw_source", payload["matched_record"])


class RegistryExtractionIntegrationTests(unittest.TestCase):
    def test_maybe_attach_registry_check_downgrades_provider_failure_without_breaking_payload(self):
        class FailingProvider(RegistryProvider):
            async def search_company(self, query: str) -> list[RegistryCompanyData]:
                raise RuntimeError("unexpected")

            async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
                raise RuntimeError("unexpected")

        corporate_payload = {
            "entities": [
                {
                    "id": "company-1",
                    "type": "company",
                    "name": "Acme GmbH",
                    "registration_number": "FN 123456 a",
                    "address": "Musterstrasse 1, 1010 Wien",
                    "legal_form": "GmbH",
                }
            ],
            "relationships": [],
            "graph": {"target_entity_id": "company-1"},
        }
        with patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True):
            payload = asyncio.run(maybe_attach_registry_check(dict(corporate_payload), provider=FailingProvider()))
        self.assertEqual(payload["entities"][0]["name"], "Acme GmbH")
        self.assertEqual(payload["registry_check"]["overall_status"], "insufficient_data")
        self.assertIn("Unexpected registry-check failure", payload["registry_check"]["notes"][0])


if __name__ == "__main__":
    unittest.main()
