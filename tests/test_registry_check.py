"""Regression tests for Austrian registry matching, mapping, and API wiring."""

from __future__ import annotations

import asyncio
import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from services.registry.austrian_provider import (
    AustrianRegistryHttpProvider,
    ProviderPaths,
    build_austrian_registry_provider,
    extract_registry_companies_from_search_payload,
    map_registry_company_payload,
)
from services.registry.matching import choose_best_match
from services.registry.mock_provider import MockAustrianRegistryProvider
from services.registry.provider_interface import (
    RegistryProvider,
    RegistryProviderConfigurationError,
    RegistryProviderResponseError,
    RegistryProviderTransportError,
)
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
        "shareholders": [],
    }
    payload.update(overrides)
    return RegistryCompanyData.model_validate(payload)


class RegistryMapperTests(unittest.TestCase):
    def test_maps_compass_style_german_payload(self):
        payload = {
            "firma": "Beispiel GmbH",
            "firmenbuchnummer": "FN 123456 a",
            "rechtsform": "GmbH",
            "sitz": "Wien",
            "anschrift": {"full": "Beispielgasse 1, 1010 Wien"},
            "companyStatus": "Aktiv",
            "geschaeftsfuehrer": [{"name": "Max Mustermann"}],
            "gesellschafter": [{"name": "Holding GmbH", "anteil": "75,0%"}],
            "ignored_field": "extra",
        }
        mapped = map_registry_company_payload(payload)
        self.assertEqual(mapped.company_name, "Beispiel GmbH")
        self.assertEqual(mapped.registration_number, "FN 123456 a")
        self.assertEqual(mapped.seat, "Wien")
        self.assertEqual(mapped.address, "Beispielgasse 1, 1010 Wien")
        self.assertEqual(mapped.managing_directors, ["Max Mustermann"])
        self.assertEqual(mapped.shareholders[0]["ownership_percent"], 75.0)

    def test_maps_english_payload_with_nested_organs(self):
        payload = {
            "companyName": "Example GmbH",
            "registrationNumber": "FN 789",
            "legalForm": "Gesellschaft m.b.H.",
            "address": {"full": "Street 1, Vienna"},
            "status": {"name": "Active"},
            "organs": [
                {
                    "role": "Managing Director",
                    "members": [{"fullName": "Jane Example"}],
                }
            ],
            "ownerships": [{"shareholder": {"name": "Parent AG"}, "ownershipPercent": 100}],
        }
        mapped = map_registry_company_payload(payload)
        self.assertEqual(mapped.company_name, "Example GmbH")
        self.assertEqual(mapped.status, "Active")
        self.assertEqual(mapped.managing_directors, ["Jane Example"])
        self.assertEqual(mapped.shareholders[0]["name"], "Parent AG")

    def test_search_response_accepts_list_and_unknown_extra_fields(self):
        payload = {
            "data": [
                {"name": "One GmbH", "fn": "FN 1", "unknown": "x"},
                {"companyName": "Two GmbH", "registrationNumber": "FN 2"},
            ]
        }
        companies = extract_registry_companies_from_search_payload(payload)
        self.assertEqual([company.company_name for company in companies], ["One GmbH", "Two GmbH"])

    def test_missing_optional_fields_are_allowed(self):
        mapped = map_registry_company_payload({"name": "Lean GmbH"})
        self.assertEqual(mapped.company_name, "Lean GmbH")
        self.assertEqual(mapped.managing_directors, [])
        self.assertEqual(mapped.shareholders, [])

    def test_invalid_payload_raises_response_error(self):
        with self.assertRaises(RegistryProviderResponseError):
            map_registry_company_payload({"registrationNumber": "FN 123"})


class RegistryProviderFactoryTests(unittest.TestCase):
    def test_mock_provider_can_be_selected(self):
        with patch("services.registry.austrian_provider.AT_REGISTRY_PROVIDER", "mock"):
            provider = build_austrian_registry_provider()
        self.assertIsInstance(provider, MockAustrianRegistryProvider)

    def test_compass_provider_uses_configurable_paths(self):
        with patch("services.registry.austrian_provider.AT_REGISTRY_PROVIDER", "compass"):
            with patch("services.registry.austrian_provider.AT_REGISTRY_API_URL", "https://provider.example"):
                with patch("services.registry.austrian_provider.AT_REGISTRY_API_KEY", "secret"):
                    with patch("services.registry.austrian_provider.AT_REGISTRY_SEARCH_PATH", "/custom/search"):
                        with patch("services.registry.austrian_provider.AT_REGISTRY_COMPANY_DETAIL_PATH", "/custom/company/{reg_no}"):
                            provider = build_austrian_registry_provider()
        self.assertIsInstance(provider, AustrianRegistryHttpProvider)
        self.assertEqual(provider.provider_name, "compass")

    def test_invalid_detail_path_is_rejected(self):
        with patch("services.registry.austrian_provider.AT_REGISTRY_PROVIDER", "generic"):
            with patch("services.registry.austrian_provider.AT_REGISTRY_API_URL", "https://provider.example"):
                with patch("services.registry.austrian_provider.AT_REGISTRY_API_KEY", "secret"):
                    with patch("services.registry.austrian_provider.AT_REGISTRY_COMPANY_DETAIL_PATH", "/company/detail"):
                        with self.assertRaises(RegistryProviderConfigurationError):
                            build_austrian_registry_provider()

    def test_unsupported_provider_value_is_rejected(self):
        with patch("services.registry.austrian_provider.AT_REGISTRY_PROVIDER", "invalid-provider"):
            with self.assertRaises(RegistryProviderConfigurationError):
                build_austrian_registry_provider()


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
        self.assertTrue(result.registry_check_available)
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
        self.assertTrue(result.registry_check_available)
        self.assertEqual(result.confidence_score, 1.0)

    def test_provider_failure_falls_back_to_insufficient_data(self):
        class FailingProvider(RegistryProvider):
            provider_name = "compass"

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
        self.assertFalse(result.registry_check_available)
        self.assertEqual(result.field_comparisons, [])

    def test_invalid_search_response_falls_back_gracefully(self):
        class InvalidResponseProvider(RegistryProvider):
            provider_name = "generic"

            async def search_company(self, query: str) -> list[RegistryCompanyData]:
                raise RegistryProviderResponseError("bad shape")

            async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
                return None

        extracted = ExtractedCompanyData.model_validate({"company_name": "Acme GmbH"})
        result = asyncio.run(run_austrian_registry_check(extracted, provider=InvalidResponseProvider()))
        self.assertEqual(result.overall_status, "insufficient_data")
        self.assertFalse(result.registry_check_available)

    def test_configuration_error_falls_back_gracefully(self):
        extracted = ExtractedCompanyData.model_validate({"company_name": "Acme GmbH"})
        with patch(
            "services.registry.reconciliation.build_austrian_registry_provider",
            side_effect=RegistryProviderConfigurationError("missing config"),
        ):
            result = asyncio.run(run_austrian_registry_check(extracted))
        self.assertEqual(result.overall_status, "insufficient_data")
        self.assertFalse(result.registry_check_available)

    def test_no_confident_match_keeps_registry_available_true(self):
        extracted = ExtractedCompanyData.model_validate({"company_name": "Acme GmbH", "seat": "Wien"})
        provider = MockAustrianRegistryProvider([sample_registry_company(company_name="Other GmbH", seat="Graz")])
        result = asyncio.run(run_austrian_registry_check(extracted, provider=provider))
        self.assertEqual(result.overall_status, "insufficient_data")
        self.assertTrue(result.registry_check_available)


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
        provider = MockAustrianRegistryProvider(
            [sample_registry_company(shareholders=[{"name": "Parent AG", "ownership_percent": 100.0, "role": None}])]
        )
        with patch("api.routes_registry.ENABLE_AT_REGISTRY_CHECK", True), patch(
            "services.registry.reconciliation.build_austrian_registry_provider", return_value=provider
        ):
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
        self.assertNotIn("shareholders", payload["matched_record"])
        self.assertTrue(payload["registry_check_available"])


class RegistryExtractionIntegrationTests(unittest.TestCase):
    def test_maybe_attach_registry_check_downgrades_provider_failure_without_breaking_payload(self):
        class FailingProvider(RegistryProvider):
            provider_name = "compass"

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
        with patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True):
            payload = asyncio.run(maybe_attach_registry_check(dict(corporate_payload), provider=FailingProvider()))
        self.assertEqual(payload["entities"][0]["name"], "Acme GmbH")
        self.assertEqual(payload["registry_check"]["overall_status"], "insufficient_data")
        self.assertFalse(payload["registry_check"]["registry_check_available"])
        self.assertIn("Unexpected registry-check failure", payload["registry_check"]["notes"][0])


class HttpProviderBehaviorTests(unittest.TestCase):
    def test_http_provider_rejects_invalid_detail_payload(self):
        provider = AustrianRegistryHttpProvider(
            provider_name="generic",
            api_url="https://provider.example",
            api_key="secret",
            paths=ProviderPaths(search_path="/search", company_detail_path="/company/{reg_no}"),
        )

        async def fake_request(*args, **kwargs):
            return {"registrationNumber": "FN 123"}

        provider._request = fake_request  # type: ignore[method-assign]
        with self.assertRaises(RegistryProviderResponseError):
            asyncio.run(provider.get_company_by_registration_number("FN123"))


if __name__ == "__main__":
    unittest.main()
