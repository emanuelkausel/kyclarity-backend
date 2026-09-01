from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

import main
from api.routes_registry import get_firmenakte_client
from services.registry.firmenakte_client import FirmenakteClient
from services.registry.firmenakte_integration import _submitted_snapshot, run_firmenakte_registry_check
from services.registry.schemas import ExtractedCompanyData, RegistryCheckRequest


NOW = datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc)
FAKE_KEY = "synthetic-firmenakte-test-credential"


def provider_payload(*, partial: bool = False) -> dict[str, object]:
    payload: dict[str, object] = {
        "fnr": "765432y",
        "name": "Fiktivtal Geräte GmbH",
        "legalForm": {"code": "GMBH", "text": "Gesellschaft mit beschränkter Haftung"},
        "lastCrawledAt": "2026-08-29T12:00:00Z",
        "isActive": True,
        "addresses": [
            {
                "street": "Testweg",
                "houseNumber": "4",
                "zipCode": "9999",
                "city": "Fiktivtal",
                "country": "Österreich",
            }
        ],
        "assignments": [{"function": "GESCHAEFTSFUEHRER", "name": "Fictional Person"}],
        "shareholders": [{"name": "Fictional Holding", "share": 100}],
        "financials": {"revenue": 1},
        "documents": [{"id": "synthetic"}],
    }
    if partial:
        payload["legalForm"] = None
        payload["addresses"] = []
    return payload


def submitted(**overrides: object) -> ExtractedCompanyData:
    payload: dict[str, object] = {
        "company_name": "Fiktivtal Geräte GmbH",
        "registration_number": "FN 0765432 Y",
        "legal_form": "GmbH",
        "address": "Testweg 4, 9999 Fiktivtal, Österreich",
        "status": "active",
        "managing_directors": ["Submitted Fictional Person"],
    }
    payload.update(overrides)
    return ExtractedCompanyData.model_validate(payload)


def make_client(handler: object) -> tuple[FirmenakteClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return (
        FirmenakteClient(api_key=FAKE_KEY, http_client=http_client, clock=lambda: NOW),
        http_client,
    )


class FirmenakteRegistryServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_corrected_lookup_stays_separate_from_malformed_document_evidence(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, request=request, json=provider_payload())

        client, http_client = make_client(handler)
        original = submitted(registration_number="FN 7654322")
        before = original.model_dump()
        try:
            result = await run_firmenakte_registry_check(
                original,
                client,
                lookup_registration_number="FN 765432 Y",
            )
        finally:
            await client.aclose()
            await http_client.aclose()

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.path, "/api/v1/businesses/765432y")
        self.assertEqual(original.model_dump(), before)
        registration_comparison = next(
            item for item in result.field_comparisons if item.field_name == "registration_number"
        )
        self.assertEqual(registration_comparison.extracted_value, "FN 7654322")
        self.assertEqual(registration_comparison.registry_value, "765432y")
        self.assertEqual(registration_comparison.status, "mismatch")
        contradiction = next(
            item for item in result.contradictions if item["normalized_field"] == "company.registration_number"
        )
        self.assertEqual(contradiction["comparison_type"], "value_mismatch")
        self.assertEqual(contradiction["resolution_status"], "unresolved")
        self.assertEqual(
            contradiction["recommended_escalation"],
            "authoritative_verification_recommended",
        )
        submitted_snapshot = _submitted_snapshot(original, retrieved_at=NOW)
        submitted_registration = next(
            item for item in submitted_snapshot.observations if item.normalized_field == "company.registration_number"
        )
        self.assertEqual(submitted_registration.display_value, "FN 7654322")
        self.assertEqual(submitted_registration.normalized_value, "7654322")
        self.assertNotEqual(submitted_registration.normalized_value, "765432y")
        self.assertEqual(result.suggested_enrichments, {})
        other_statuses = {
            item.field_name: item.status
            for item in result.field_comparisons
            if item.field_name != "registration_number"
        }
        self.assertTrue(other_statuses)
        self.assertEqual(set(other_statuses.values()), {"confirmed"})

    async def test_success_maps_supported_fields_provenance_and_no_winner(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, request=request, json=provider_payload())

        client, http_client = make_client(handler)
        original = submitted()
        before = original.model_dump()
        try:
            result = await run_firmenakte_registry_check(original, client)
        finally:
            await client.aclose()
            await http_client.aclose()
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.path, "/api/v1/businesses/765432y")
        self.assertEqual(original.model_dump(), before)
        self.assertEqual(result.overall_status, "verified")
        self.assertEqual(result.suggested_enrichments, {})
        self.assertIsNotNone(result.source_snapshot)
        self.assertTrue(result.source_snapshot["observations"])
        self.assertTrue(all(item["evidence_locator"] is not None for item in result.source_snapshot["observations"]))
        self.assertTrue(all(item["resolution_status"] == "no_action_required" for item in result.contradictions))
        self.assertEqual(result.matched_record.managing_directors, [])
        serialized = result.model_dump_json()
        for excluded in ("shareholders", "financials", "documents", FAKE_KEY):
            self.assertNotIn(excluded, serialized)

    async def test_mismatch_is_unresolved_and_firmenakte_never_wins(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json=provider_payload())

        client, http_client = make_client(handler)
        try:
            result = await run_firmenakte_registry_check(submitted(company_name="Anders GmbH"), client)
        finally:
            await client.aclose()
            await http_client.aclose()
        mismatch = next(item for item in result.contradictions if item["normalized_field"] == "company.name")
        self.assertEqual(mismatch["comparison_type"], "value_mismatch")
        self.assertEqual(mismatch["resolution_status"], "unresolved")
        self.assertEqual(result.suggested_enrichments, {})

    async def test_old_provider_crawl_is_reported_as_stale(self):
        payload = provider_payload()
        payload["lastCrawledAt"] = "2026-01-01T00:00:00Z"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json=payload)

        client, http_client = make_client(handler)
        try:
            with patch("services.registry.firmenakte_integration.AT_REGISTRY_MAX_SOURCE_AGE_SECONDS", 60):
                result = await run_firmenakte_registry_check(submitted(), client)
        finally:
            await client.aclose()
            await http_client.aclose()
        stale = [item for item in result.contradictions if item["comparison_type"] == "stale_observation"]
        self.assertTrue(stale)
        self.assertTrue(all(item["resolution_status"] == "unresolved" for item in stale))

    async def test_partial_and_provider_failure_results_are_structured(self):
        cases = (
            (200, provider_payload(partial=True), "partial", None),
            (404, {"title": "Not found", "status": 404}, "unavailable", "not_found"),
            (401, {"error": "Unauthorized"}, "unavailable", "unauthorized"),
            (429, {"error": "Rate limited"}, "unavailable", "rate_limited"),
            (418, {}, "unavailable", "unexpected_provider_response"),
        )
        for status, body, availability, failure in cases:
            with self.subTest(status=status):
                def handler(request: httpx.Request, status: int = status, body: object = body) -> httpx.Response:
                    return httpx.Response(status, request=request, json=body)

                client, http_client = make_client(handler)
                try:
                    result = await run_firmenakte_registry_check(submitted(), client)
                finally:
                    await client.aclose()
                    await http_client.aclose()
                self.assertEqual(result.source_snapshot["availability"], availability)
                self.assertEqual(result.source_snapshot["failure_classification"], failure)
                if failure:
                    self.assertEqual(result.source_snapshot["observations"], [])

    async def test_missing_client_and_invalid_identifier_make_no_request(self):
        missing = await run_firmenakte_registry_check(submitted(), None)
        self.assertEqual(missing.source_snapshot["failure_classification"], "not_configured")
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(500, request=request)

        client, http_client = make_client(handler)
        try:
            invalid = await run_firmenakte_registry_check(submitted(registration_number="../invalid"), client)
        finally:
            await client.aclose()
            await http_client.aclose()
        self.assertEqual(calls, 0)
        self.assertEqual(invalid.source_snapshot["failure_classification"], "invalid_response")

    async def test_invalid_lookup_is_rejected_but_invalid_evidence_does_not_block_valid_lookup(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, request=request, json=provider_payload())

        client, http_client = make_client(handler)
        try:
            invalid_lookup = await run_firmenakte_registry_check(
                submitted(),
                client,
                lookup_registration_number="../invalid",
            )
            self.assertEqual(requests, [])
            valid_lookup = await run_firmenakte_registry_check(
                submitted(registration_number="FN 7654322"),
                client,
                lookup_registration_number="765432y",
            )
        finally:
            await client.aclose()
            await http_client.aclose()
        self.assertEqual(invalid_lookup.source_snapshot["failure_classification"], "invalid_response")
        self.assertEqual(len(requests), 1)
        self.assertEqual(valid_lookup.overall_status, "mismatch_found")

        malformed_snapshot = _submitted_snapshot(
            submitted(registration_number="???"),
            retrieved_at=NOW,
        )
        malformed_registration = next(
            item
            for item in malformed_snapshot.observations
            if item.normalized_field == "company.registration_number"
        )
        self.assertEqual(malformed_registration.display_value, "???")
        self.assertEqual(malformed_registration.normalized_value, "invalid_registration_number")

    async def test_explicit_matching_lookup_and_evidence_still_agree(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json=provider_payload())

        client, http_client = make_client(handler)
        try:
            result = await run_firmenakte_registry_check(
                submitted(registration_number="FN 765432 Y"),
                client,
                lookup_registration_number="765432y",
            )
        finally:
            await client.aclose()
            await http_client.aclose()
        registration = next(
            item for item in result.contradictions if item["normalized_field"] == "company.registration_number"
        )
        self.assertEqual(registration["comparison_type"], "agreement")

    async def test_timeout_is_unavailable_without_sensitive_error_content(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("synthetic sensitive upstream message")

        client, http_client = make_client(handler)
        try:
            result = await run_firmenakte_registry_check(submitted(), client)
        finally:
            await client.aclose()
            await http_client.aclose()
        serialized = result.model_dump_json()
        self.assertEqual(result.source_snapshot["failure_classification"], "provider_unavailable")
        self.assertNotIn("sensitive upstream message", serialized)
        self.assertNotIn(FAKE_KEY, serialized)


class FirmenakteRegistryEndpointTests(unittest.TestCase):
    def setUp(self):
        os.environ["KYCLARITY_SERVICE_CREDENTIALS_JSON"] = json.dumps(
            {
                "credentials": [
                    {
                        "client_id": "registry-test-client",
                        "api_key": "synthetic-route-auth",
                        "scopes": ["extract:run"],
                        "rate_limit_per_minute": 1000,
                        "burst_limit": 100,
                    }
                ]
            }
        )
        main.reset_auth_runtime_state()
        self.requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return httpx.Response(200, request=request, json=provider_payload())

        self.firmenakte_client, self.http_client = make_client(handler)
        main.app.dependency_overrides[get_firmenakte_client] = lambda: self.firmenakte_client
        self.client = TestClient(main.app, raise_server_exceptions=False)

    def tearDown(self):
        main.app.dependency_overrides.clear()
        asyncio.run(self.firmenakte_client.aclose())
        asyncio.run(self.http_client.aclose())

    def _post(self, *, authenticated: bool = True, lookup_registration_number: str | None = None):
        headers = {"X-API-Key": "synthetic-route-auth"} if authenticated else {}
        body: dict[str, object] = {"company": submitted().model_dump()}
        if lookup_registration_number is not None:
            body["lookup_registration_number"] = lookup_registration_number
        return self.client.post("/registry/at/check", headers=headers, json=body)

    def test_request_contract_adds_optional_lookup_without_weakening_extra_rejection(self):
        legacy = RegistryCheckRequest(company=submitted())
        explicit = RegistryCheckRequest(
            company=submitted(registration_number="FN 7654322"),
            lookup_registration_number="FN 765432 Y",
        )
        self.assertIsNone(legacy.lookup_registration_number)
        self.assertEqual(explicit.lookup_registration_number, "FN 765432 Y")
        with self.assertRaises(ValidationError):
            RegistryCheckRequest.model_validate(
                {"company": submitted().model_dump(), "unknown_lookup_field": "synthetic"}
            )

    def test_endpoint_passes_explicit_lookup_without_replacing_company_value(self):
        with patch("api.routes_registry.ENABLE_AT_REGISTRY_CHECK", True), patch(
            "api.routes_registry.ENABLE_FIRMENAKTE_PROVIDER", True
        ), patch("api.routes_registry.AT_REGISTRY_PROVIDER", "firmenakte"):
            response = self.client.post(
                "/registry/at/check",
                headers={"X-API-Key": "synthetic-route-auth"},
                json={
                    "lookup_registration_number": "FN 765432 Y",
                    "company": submitted(registration_number="FN 7654322").model_dump(),
                },
            )
        self.assertEqual(response.status_code, 200)
        comparison = next(
            item for item in response.json()["field_comparisons"] if item["field_name"] == "registration_number"
        )
        self.assertEqual(comparison["extracted_value"], "FN 7654322")
        self.assertEqual(comparison["registry_value"], "765432y")
        self.assertEqual(comparison["status"], "mismatch")

    def test_authentication_and_firmenakte_success(self):
        with patch("api.routes_registry.ENABLE_AT_REGISTRY_CHECK", True), patch(
            "api.routes_registry.ENABLE_FIRMENAKTE_PROVIDER", True
        ), patch("api.routes_registry.AT_REGISTRY_PROVIDER", "firmenakte"):
            self.assertEqual(self._post(authenticated=False).status_code, 401)
            response = self._post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(response.json()["source_snapshot"]["source"]["provider_name"], "Firmenakte")

    def test_feature_and_provider_disabled_make_no_request(self):
        for feature_enabled, provider_enabled in ((False, True), (True, False)):
            with self.subTest(feature_enabled=feature_enabled, provider_enabled=provider_enabled), patch(
                "api.routes_registry.ENABLE_AT_REGISTRY_CHECK", feature_enabled
            ), patch("api.routes_registry.ENABLE_FIRMENAKTE_PROVIDER", provider_enabled), patch(
                "api.routes_registry.AT_REGISTRY_PROVIDER", "firmenakte"
            ):
                response = self._post()
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["registry_check_available"])
        self.assertEqual(self.requests, [])

    def test_dependency_override_is_reused_across_requests(self):
        with patch("api.routes_registry.ENABLE_AT_REGISTRY_CHECK", True), patch(
            "api.routes_registry.ENABLE_FIRMENAKTE_PROVIDER", True
        ), patch("api.routes_registry.AT_REGISTRY_PROVIDER", "firmenakte"):
            self.assertEqual(self._post().status_code, 200)
            self.assertEqual(self._post().status_code, 200)
        self.assertEqual(len(self.requests), 2)

    def test_missing_production_key_does_not_break_lifespan_startup(self):
        main.app.dependency_overrides.clear()
        with patch.dict(os.environ, {"FIRMENAKTE_API_KEY": ""}), patch(
            "api.app_factory.ENABLE_AT_REGISTRY_CHECK", True
        ), patch("api.app_factory.ENABLE_FIRMENAKTE_PROVIDER", True), patch(
            "api.app_factory.AT_REGISTRY_PROVIDER", "firmenakte"
        ):
            with TestClient(main.app, raise_server_exceptions=False) as lifecycle_client:
                self.assertIsNone(lifecycle_client.app.state.firmenakte_client)
