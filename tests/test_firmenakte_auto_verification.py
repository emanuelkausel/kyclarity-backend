from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import unittest
from unittest.mock import patch

import httpx

from services.registry.firmenakte_auto_verification import (
    AUTOMATIC_RESOLUTION_POLICY_ID,
    _apply_resolution_policies,
    _candidate_conflicts,
    _decorate,
    run_automatic_firmenakte_verification,
)
from services.registry.firmenakte_client import FirmenakteClient
from services.registry.firmenakte_integration import reconcile_firmenakte_snapshot
from services.registry.firmenakte_mapper import map_firmenakte_response
from services.registry.schemas import ExtractedCompanyData, RegistryCheckResult
from services.registry.reconciliation import automatic_firmenakte_eligibility, maybe_attach_registry_check
from services.runtime_state_store import RuntimeStateUnavailableError
from config.runtime import registry_job_id_ctx


NOW = datetime(2026, 1, 2, tzinfo=timezone.utc)


def company(fnr: str = "123456a", name: str = "Fictional Alpine GmbH", city: str = "Wien") -> dict:
    return {
        "fnr": fnr,
        "name": name,
        "legalForm": {"code": "GMBH", "text": "Gesellschaft mit beschränkter Haftung"},
        "isActive": True,
        "addresses": [{"street": "Testweg", "houseNumber": "1", "zipCode": "1010", "city": city, "country": "Österreich"}],
        # These documented but disallowed sections must never escape.
        "assignments": [{"person": "discard"}],
        "persons": [{"name": "discard"}],
        "ownership": [{"owner": "discard"}],
        "latestKeyFigures": {"employees": 99},
        "documents": [{"key": "discard"}],
        "latitude": 1.0,
        "hash": "discard",
    }


def client_for(handler):
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return FirmenakteClient(api_key="fake-key", http_client=http_client, clock=lambda: NOW), http_client


def target_batch_payload(
    targets: list[tuple[str, str, str, str, list[str]]],
    *,
    processing_errors_by_document: dict[str, list[dict]] | None = None,
) -> dict:
    """Build a private-free dossier with complete target-local graph inputs."""

    processing_errors_by_document = processing_errors_by_document or {}
    target_entries = []
    document_ids: list[str] = []
    for local_id, scope_id, name, registration_number, source_document_ids in targets:
        document_ids.extend(source_document_ids)
        entity = {
            "id": local_id,
            "type": "company",
            "name": name,
            "registration_number": registration_number,
            "legal_form": "GmbH",
            "jurisdiction": "AT",
            "address": "Wien",
            "source_document_id": source_document_ids[0],
        }
        target_entries.append(
            {
                "target_entity_id": local_id,
                "target_scope_id": scope_id,
                "source_document_ids": list(source_document_ids),
                "entities": [entity],
                "relationships": [],
                "graph": {
                    "target_entity_id": local_id,
                    "target_resolution_status": "resolved",
                },
                "ubo_analysis": {"unresolved_ambiguities": []},
                "quality": {
                    "evidence_coverage": "complete",
                    "degraded_mode": False,
                    "ambiguity_flags": [],
                },
                "result_status": "complete",
            }
        )
    stable_document_ids = list(dict.fromkeys(document_ids))
    return {
        "targets": target_entries,
        "documents": [
            {
                "source_document_id": document_id,
                "processing_errors": processing_errors_by_document.get(document_id, []),
            }
            for document_id in stable_document_ids
        ],
        "dossier": {
            "unresolved_source_document_ids": [],
        },
    }


class AutomaticFirmenakteVerificationTests(unittest.TestCase):
    @staticmethod
    def corporate_payload(
        *,
        jurisdiction: str = "AT",
        target_id: str | None = "company-1",
        registration_number: str | None = None,
        source_document_id: str | None = None,
    ) -> dict:
        payload = {
            "entities": [
                {
                    "id": "company-1",
                    "type": "company",
                    "name": "Fictional Alpine GmbH",
                    "registration_number": registration_number,
                    "jurisdiction": jurisdiction,
                    "address": "Wien",
                }
            ],
            "relationships": [],
            "graph": {"target_entity_id": target_id, "target_resolution_status": "resolved"},
            "quality": {
                "evidence_coverage": "complete",
                "degraded_mode": False,
                "ambiguity_flags": [],
            },
            "degraded_mode": False,
            "ubo_analysis": {"unresolved_ambiguities": []},
        }
        if source_document_id is not None:
            payload["entities"][0]["source_document_id"] = source_document_id
            payload["documents"] = [{"source_document_id": source_document_id}]
            payload["targets"] = [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "company-1",
                    "source_document_ids": [source_document_id],
                }
            ]
        return payload

    def test_invalid_fnr_unique_exact_search_resolves_without_mutating_evidence(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            body = {"data": [company(fnr="654321z")], "pageNumber": 1, "pageSize": 100, "totalRecords": 1, "totalPages": 1}
            return httpx.Response(200, headers={"content-type": "application/json"}, content=json.dumps(body))

        client, http_client = client_for(handler)
        extracted = ExtractedCompanyData(
            company_name="Fictional Alpine GmbH",
            registration_number="FN 6543212",
            legal_form="GmbH",
            seat="Wien",
        )
        original = deepcopy(extracted)
        result = asyncio.run(run_automatic_firmenakte_verification(extracted, client))
        asyncio.run(http_client.aclose())

        self.assertEqual(extracted, original)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.path, "/api/v1/businesses")
        self.assertEqual(requests[0].url.params["search"], "Fictional Alpine GmbH")
        self.assertEqual(requests[0].url.params["pageSize"], "100")
        self.assertEqual(requests[0].headers["user-agent"], "KYClarity/1.0")
        self.assertEqual(requests[0].headers["accept"], "application/json")
        self.assertEqual(requests[0].headers["x-api-key"], "fake-key")
        self.assertTrue(result.unique_company_resolved)
        self.assertEqual(result.resolution_policy_id, AUTOMATIC_RESOLUTION_POLICY_ID)
        self.assertEqual(result.extracted_facts["registration_number"], "FN 6543212")
        self.assertEqual(result.registry_observations["registration_number"], "654321z")
        self.assertEqual(result.resolved_verified_facts["registration_number"], "654321z")
        serialized = result.model_dump_json()
        for forbidden in ("fake-key", "assignments", "persons", "ownership", "latestKeyFigures", "documents", "latitude", "hash"):
            self.assertNotIn(forbidden, serialized)
        registration_conflicts = [item for item in result.contradictions if item["normalized_field"] == "company.registration_number"]
        self.assertEqual(registration_conflicts[0]["resolution_status"], "resolved_by_explicit_policy")
        self.assertEqual(registration_conflicts[0]["reason_code"], AUTOMATIC_RESOLUTION_POLICY_ID)

    def test_provider_legal_form_text_can_match_when_code_does_not(self):
        requests: list[httpx.Request] = []
        candidate = company(fnr="654321z")
        candidate["legalForm"] = {
            "code": "SYNTHETIC-OPAQUE-CODE",
            "text": "Gesellschaft mit beschränkter Haftung",
        }
        original_candidate = deepcopy(candidate)

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "data": [candidate],
                    "pageNumber": 1,
                    "pageSize": 100,
                    "totalRecords": 1,
                    "totalPages": 1,
                },
            )

        client, http_client = client_for(handler)
        extracted = ExtractedCompanyData(
            company_name="Fictional Alpine GmbH",
            registration_number="FN 6543212",
            legal_form="GmbH",
        )
        original = deepcopy(extracted)
        result = asyncio.run(run_automatic_firmenakte_verification(extracted, client))
        asyncio.run(http_client.aclose())

        self.assertEqual(extracted, original)
        self.assertEqual(candidate, original_candidate)
        self.assertEqual([request.url.path for request in requests], ["/api/v1/businesses"])
        self.assertEqual(result.provider_request_count, 1)
        self.assertTrue(result.unique_company_resolved)
        self.assertEqual(result.resolution_reason, "unique_exact_name_no_identity_conflict")
        legal_comparisons = [item for item in result.field_comparisons if item.field_name == "legal_form"]
        self.assertEqual(legal_comparisons[0].status, "confirmed")
        minimized = {
            item["normalized_field"]: item
            for item in result.contradictions
        }
        for field in ("company.registered_address", "company.status"):
            self.assertEqual(minimized[field]["comparison_type"], "missing_from_one_source")
            self.assertEqual(minimized[field]["materiality"], "informational")
            self.assertEqual(minimized[field]["resolution_status"], "no_action_required")
            self.assertEqual(minimized[field]["recommended_escalation"], "no_action_required")
            self.assertEqual(minimized[field]["reason_code"], "provider_only_observation")
        self.assertFalse(result.manual_review_required)
        self.assertNotIn("status", result.extracted_facts.model_dump(exclude_none=True))
        self.assertNotIn("address_or_seat", result.extracted_facts.model_dump(exclude_none=True))
        self.assertEqual(result.registry_observations["status"], "active")
        self.assertIsNotNone(result.registry_observations["address_or_seat"])

    def test_document_only_and_genuine_mismatch_remain_open(self):
        scenarios = (
            (None, "active", "missing_from_one_source"),
            (True, "inactive", "value_mismatch"),
        )
        for provider_active, extracted_status, comparison_type in scenarios:
            with self.subTest(comparison_type=comparison_type):
                calls = 0

                def handler(request: httpx.Request) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    candidate = company(fnr="654321z")
                    candidate["isActive"] = provider_active
                    return httpx.Response(
                        200,
                        headers={"content-type": "application/json"},
                        json={
                            "data": [candidate], "pageNumber": 1, "pageSize": 100,
                            "totalRecords": 1, "totalPages": 1,
                        },
                    )

                client, http_client = client_for(handler)
                result = asyncio.run(
                    run_automatic_firmenakte_verification(
                        ExtractedCompanyData(
                            company_name="Fictional Alpine GmbH",
                            registration_number="FN 6543212",
                            legal_form="GmbH",
                            status=extracted_status,
                        ),
                        client,
                    )
                )
                asyncio.run(http_client.aclose())

                status_items = [
                    item for item in result.contradictions
                    if item["normalized_field"] == "company.status"
                ]
                self.assertEqual(calls, 1)
                self.assertTrue(result.unique_company_resolved)
                self.assertTrue(result.manual_review_required)
                self.assertEqual(status_items[0]["comparison_type"], comparison_type)
                self.assertEqual(status_items[0]["resolution_status"], "unresolved")

    def test_unknown_missing_evidence_direction_remains_unresolved(self):
        contradiction = {
            "normalized_field": "company.status",
            "observation_references": ("synthetic-observation",),
            "source_authorities": ({"source_id": "unknown-source", "authority": "unknown"},),
            "comparison_type": "missing_from_one_source",
            "materiality": "review",
            "temporal_relationship": "unknown",
            "resolution_status": "unresolved",
            "reason_code": "field_not_observed",
            "recommended_escalation": "manual_review_recommended",
        }
        resolved = _apply_resolution_policies((contradiction,), identity_resolved=True)
        self.assertEqual(resolved[0]["resolution_status"], "unresolved")
        self.assertEqual(resolved[0]["reason_code"], "field_not_observed")

    def test_resolution_decoration_does_not_mutate_provider_snapshot(self):
        extracted = ExtractedCompanyData(
            company_name="Fictional Alpine GmbH",
            registration_number="FN 6543212",
            legal_form="GmbH",
        )
        snapshot = map_firmenakte_response(
            company(fnr="654321z"),
            retrieved_at=NOW,
            subject_entity_reference="synthetic-subject",
        )
        before = snapshot.model_dump(mode="json")
        reconciled = reconcile_firmenakte_snapshot(extracted, snapshot)
        decorated = _decorate(
            reconciled,
            extracted,
            request_count=1,
            resolved=True,
            reason="unique_exact_name_no_identity_conflict",
        )
        self.assertEqual(snapshot.model_dump(mode="json"), before)
        self.assertFalse(decorated.manual_review_required)

    def test_candidate_legal_form_alternatives_are_fail_closed(self):
        extracted = ExtractedCompanyData(company_name="Fictional Alpine GmbH", legal_form="GmbH")

        matching_code = company()
        matching_code["legalForm"] = {"code": "GmbH", "text": "Synthetic label"}
        self.assertFalse(_candidate_conflicts(extracted, matching_code))

        matching_text = company()
        matching_text["legalForm"] = {
            "code": "SYNTHETIC-OPAQUE-CODE",
            "text": "Gesellschaft mit beschränkter Haftung",
        }
        self.assertFalse(_candidate_conflicts(extracted, matching_text))

        neither_matches = company()
        neither_matches["legalForm"] = {"code": "AG", "text": "Aktiengesellschaft"}
        self.assertTrue(_candidate_conflicts(extracted, neither_matches))

        missing_provider_form = company()
        missing_provider_form["legalForm"] = None
        self.assertFalse(_candidate_conflicts(extracted, missing_provider_form))

        missing_extracted_form = ExtractedCompanyData(company_name="Fictional Alpine GmbH")
        self.assertFalse(_candidate_conflicts(missing_extracted_form, neither_matches))

    def test_multiple_exact_candidates_are_ambiguous_with_one_request(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            body = {"data": [company("111111a"), company("222222b")], "pageNumber": 1, "pageSize": 100, "totalRecords": 2}
            return httpx.Response(200, headers={"content-type": "application/json"}, json=body)

        client, http_client = client_for(handler)
        result = asyncio.run(run_automatic_firmenakte_verification(ExtractedCompanyData(company_name="Fictional Alpine GmbH"), client))
        asyncio.run(http_client.aclose())
        self.assertEqual(calls, 1)
        self.assertFalse(result.unique_company_resolved)
        self.assertTrue(result.manual_review_required)
        self.assertEqual(result.resolution_reason, "identity_ambiguous_or_conflicting")

    def test_fuzzy_only_and_conflicting_location_do_not_resolve(self):
        for candidate in (company(name="Fictional Alp GmbH"), company(city="Graz")):
            def handler(request: httpx.Request, item=candidate) -> httpx.Response:
                return httpx.Response(200, headers={"content-type": "application/json"}, json={"data": [item], "pageNumber": 1, "pageSize": 100, "totalRecords": 1})

            client, http_client = client_for(handler)
            extracted = ExtractedCompanyData(company_name="Fictional Alpine GmbH", legal_form="GmbH", seat="Wien")
            result = asyncio.run(run_automatic_firmenakte_verification(extracted, client))
            asyncio.run(http_client.aclose())
            self.assertFalse(result.unique_company_resolved)

    def test_valid_fnr_agreement_uses_detail_only(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, headers={"content-type": "application/json"}, json=company())

        client, http_client = client_for(handler)
        extracted = ExtractedCompanyData(company_name="Fictional Alpine GmbH", registration_number="FN 123456 a")
        result = asyncio.run(run_automatic_firmenakte_verification(extracted, client))
        asyncio.run(http_client.aclose())
        self.assertEqual([request.url.path for request in requests], ["/api/v1/businesses/123456a"])
        self.assertTrue(result.unique_company_resolved)
        self.assertEqual(result.provider_request_count, 1)

    def test_rate_limit_does_not_retry_or_search(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(429, headers={"content-type": "application/json"}, json={"error": "synthetic"})

        client, http_client = client_for(handler)
        extracted = ExtractedCompanyData(company_name="Fictional Alpine GmbH", registration_number="123456a")
        result = asyncio.run(run_automatic_firmenakte_verification(extracted, client))
        asyncio.run(http_client.aclose())
        self.assertEqual(calls, 1)
        self.assertEqual(result.source_snapshot["failure_classification"], "rate_limited")
        self.assertFalse(result.unique_company_resolved)

    def test_incomplete_search_pagination_never_selects_candidate(self):
        scenarios = (
            ({"totalRecords": 2, "totalPages": 1}, "search_pagination_incomplete"),
            ({"totalRecords": 1, "totalPages": 2}, "search_pagination_inconsistent"),
            ({"totalRecords": 0, "totalPages": 0}, "search_pagination_inconsistent"),
        )
        for pagination, expected_reason in scenarios:
            calls: list[str] = []

            def handler(request: httpx.Request, metadata=pagination) -> httpx.Response:
                calls.append(request.url.path)
                body = {
                    "data": [company()],
                    "pageNumber": 1,
                    "pageSize": 100,
                    **metadata,
                }
                return httpx.Response(200, headers={"content-type": "application/json"}, json=body)

            client, http_client = client_for(handler)
            result = asyncio.run(
                run_automatic_firmenakte_verification(
                    ExtractedCompanyData(company_name="Fictional Alpine GmbH"), client
                )
            )
            asyncio.run(http_client.aclose())
            self.assertEqual(calls, ["/api/v1/businesses"])
            self.assertFalse(result.unique_company_resolved)
            self.assertTrue(result.manual_review_required)
            self.assertEqual(result.provider_request_count, 1)
            self.assertEqual(result.resolution_reason, expected_reason)
            self.assertEqual(result.registry_observations, {})

    def test_missing_required_pagination_is_unresolved_without_second_call(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"data": [company()], "pageNumber": 1, "pageSize": 100},
            )

        client, http_client = client_for(handler)
        result = asyncio.run(
            run_automatic_firmenakte_verification(
                ExtractedCompanyData(company_name="Fictional Alpine GmbH"), client
            )
        )
        asyncio.run(http_client.aclose())
        self.assertEqual(calls, 1)
        self.assertFalse(result.unique_company_resolved)
        self.assertTrue(result.manual_review_required)
        self.assertEqual(result.resolution_reason, "search_unavailable")

    def test_full_page_of_100_is_complete_but_101_total_is_not(self):
        rows = [company(fnr=f"{100000 + index}a", name=f"Synthetic Company {index} GmbH") for index in range(100)]
        for total_records, expected_complete in ((100, True), (101, False)):
            def handler(request: httpx.Request, total=total_records) -> httpx.Response:
                return httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    json={
                        "data": rows,
                        "pageNumber": 1,
                        "pageSize": 100,
                        "totalRecords": total,
                        "totalPages": 1 if total == 100 else 2,
                    },
                )

            client, http_client = client_for(handler)
            search = asyncio.run(client.search_companies("Synthetic Company"))
            asyncio.run(http_client.aclose())
            self.assertEqual(search.result_set_complete, expected_complete)
            self.assertEqual(len(search.candidates), 100 if expected_complete else 0)

    def test_missing_client_is_nonfatal_and_makes_no_request(self):
        result = asyncio.run(
            run_automatic_firmenakte_verification(
                ExtractedCompanyData(company_name="Fictional Alpine GmbH"), None
            )
        )
        self.assertFalse(result.registry_check_available)
        self.assertEqual(result.provider_request_count, 0)
        self.assertEqual(result.source_snapshot["failure_classification"], "not_configured")

    def test_feature_or_provider_disabled_makes_zero_requests(self):
        for auto_enabled, provider_enabled in ((False, True), (True, False)):
            calls = 0

            def handler(request: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                raise AssertionError("transport must not be called")

            client, http_client = client_for(handler)
            with patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", auto_enabled), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch("services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", provider_enabled), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ):
                payload = asyncio.run(maybe_attach_registry_check(self.corporate_payload(), firmenakte_client=client))
            asyncio.run(http_client.aclose())
            self.assertEqual(calls, 0)
            self.assertNotIn("registry_check", payload)

    def test_auto_enabled_but_registry_check_disabled_makes_zero_requests(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise AssertionError("transport must not be called")

        client, http_client = client_for(handler)
        with patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True), patch(
            "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", False
        ), patch("services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True), patch(
            "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
        ):
            payload = asyncio.run(
                maybe_attach_registry_check(self.corporate_payload(), firmenakte_client=client)
            )
        asyncio.run(http_client.aclose())

        self.assertEqual(calls, 0)
        self.assertNotIn("registry_check", payload)

    def test_non_austrian_or_unresolved_target_makes_zero_requests(self):
        for payload in (self.corporate_payload(jurisdiction="DE"), self.corporate_payload(target_id=None)):
            calls = 0

            def handler(request: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                raise AssertionError("transport must not be called")

            client, http_client = client_for(handler)
            with patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch("services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ):
                result_payload = asyncio.run(maybe_attach_registry_check(payload, firmenakte_client=client))
            asyncio.run(http_client.aclose())
            self.assertEqual(calls, 0)
            self.assertNotIn("registry_check", result_payload)

    def test_partial_ownership_completeness_only_remains_eligible_without_transport(self):
        ownership_completeness_codes = (
            "ownership:direct_layer_incomplete",
            "ownership:ultimate_chain_incomplete",
            "ownership:upstream_corporate_chain_unresolved",
        )
        code_sets = tuple((code,) for code in ownership_completeness_codes) + (
            ownership_completeness_codes,
        )

        for codes in code_sets:
            with self.subTest(codes=codes):
                payload = self.corporate_payload(registration_number="FN 123456 a")
                payload["quality"]["evidence_coverage"] = "partial"
                payload["quality"]["ambiguity_flags"] = list(codes[:1])
                payload["ubo_analysis"]["unresolved_ambiguities"] = list(codes[1:])

                extracted, reason = automatic_firmenakte_eligibility(payload)

                self.assertIsNotNone(extracted)
                self.assertEqual(reason, "eligible")

        high_confidence_payload = self.corporate_payload()
        high_confidence_payload["quality"].update(
            evidence_coverage="partial",
            ambiguity_flags=list(ownership_completeness_codes),
        )
        high_confidence_payload["graph"]["confidence_dimensions"] = {
            "target_entity_factual_confidence": "high"
        }
        extracted, reason = automatic_firmenakte_eligibility(high_confidence_payload)
        self.assertIsNotNone(extracted)
        self.assertEqual(reason, "eligible")

    def test_partial_eligibility_exceptions_stop_before_credentials_and_transport(self):
        ownership_completeness_codes = [
            "ownership:direct_layer_incomplete",
            "ownership:ultimate_chain_incomplete",
            "ownership:upstream_corporate_chain_unresolved",
        ]
        cases = []

        def add(name: str, expected_reason: str, mutate) -> None:
            payload = self.corporate_payload()
            payload["quality"].update(
                evidence_coverage="partial",
                ambiguity_flags=list(ownership_completeness_codes),
            )
            mutate(payload)
            cases.append((name, expected_reason, payload))

        add(
            "additional_ambiguity",
            "evidence_incomplete",
            lambda p: p["quality"]["ambiguity_flags"].append("ubo:fallback_candidate"),
        )
        add(
            "degraded",
            "extraction_degraded",
            lambda p: p["quality"].update(degraded_mode=True),
        )
        add(
            "processing_error",
            "extraction_incomplete",
            lambda p: p.update(processing_errors=[{"type": "synthetic_processing_error"}]),
        )
        add(
            "minimal_coverage",
            "evidence_incomplete",
            lambda p: p["quality"].update(evidence_coverage="minimal"),
        )
        add(
            "low_confidence_name_only_target",
            "target_identity_weak",
            lambda p: p["graph"].update(
                confidence_dimensions={"target_entity_factual_confidence": "low"}
            ),
        )

        for name, expected_reason, payload in cases:
            with self.subTest(name=name):
                extracted, reason = automatic_firmenakte_eligibility(deepcopy(payload))
                self.assertIsNone(extracted)
                self.assertEqual(reason, expected_reason)

                with patch(
                    "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT",
                    True,
                ), patch(
                    "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK",
                    True,
                ), patch(
                    "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER",
                    True,
                ), patch(
                    "services.registry.reconciliation.AT_REGISTRY_PROVIDER",
                    "firmenakte",
                ), patch(
                    "services.registry.reconciliation.get_runtime_state_store",
                    side_effect=AssertionError("ineligible result must not access state"),
                ), patch(
                    "services.registry.reconciliation.FirmenakteClient.from_environment",
                    side_effect=AssertionError("ineligible result must not access credentials"),
                ), patch(
                    "services.registry.reconciliation.run_automatic_firmenakte_verification",
                    side_effect=AssertionError("ineligible result must not call transport"),
                ) as transport:
                    result_payload = asyncio.run(
                        maybe_attach_registry_check(deepcopy(payload))
                    )

                transport.assert_not_awaited()
                self.assertNotIn("registry_check", result_payload)

    def test_ineligible_results_touch_neither_transport_credential_nor_marker(self):
        cases = []

        def add(name: str, mutate) -> None:
            payload = self.corporate_payload()
            mutate(payload)
            cases.append((name, payload))

        add("status_unresolved", lambda p: p["graph"].update(target_resolution_status="unresolved"))
        add("status_ambiguous", lambda p: p["graph"].update(target_resolution_status="ambiguous"))
        add("missing_target_id", lambda p: p["graph"].update(target_entity_id=None))
        add("unknown_target_id", lambda p: p["graph"].update(target_entity_id="missing"))
        add("duplicate_target_id", lambda p: p["entities"].append(dict(p["entities"][0])))
        add("foundation", lambda p: p["entities"][0].update(type="foundation"))
        add("person", lambda p: p["entities"][0].update(type="person"))
        add("other_type", lambda p: p["entities"][0].update(type="association"))
        add("partial", lambda p: p["quality"].update(evidence_coverage="partial"))
        add("top_level_partial", lambda p: p.update(partial=True))
        add("processing_errors", lambda p: p.update(processing_errors=[{"type": "synthetic"}]))
        add("missing_coverage", lambda p: p["quality"].pop("evidence_coverage"))
        add("top_degraded", lambda p: p.update(degraded_mode=True))
        add("quality_degraded", lambda p: p["quality"].update(degraded_mode=True))
        add("target_ambiguity", lambda p: p["quality"]["ambiguity_flags"].append("target_entity:ambiguous"))
        add("unresolved_target_ambiguity", lambda p: p["ubo_analysis"]["unresolved_ambiguities"].append("target_entity:ambiguous"))
        add("missing_identity", lambda p: p["entities"][0].update(name=None, registration_number=None))
        add("non_austrian", lambda p: p["entities"][0].update(jurisdiction="DE"))

        class MarkerStore:
            def get(self, key: str):
                raise AssertionError("ineligible result must not read an idempotency marker")

            def set_with_ttl(self, key: str, value: object, ttl_seconds: float) -> None:
                raise AssertionError("ineligible result must not write an idempotency marker")

        for name, payload in cases:
            calls = 0

            def handler(request: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                raise AssertionError("ineligible result must not call transport")

            client, http_client = client_for(handler)
            token = registry_job_id_ctx.set(f"job-{name}")
            try:
                with patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True), patch(
                    "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
                ), patch("services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True), patch(
                    "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
                ), patch(
                    "services.registry.reconciliation.get_runtime_state_store", return_value=MarkerStore()
                ), patch(
                    "services.registry.reconciliation.FirmenakteClient.from_environment",
                    side_effect=AssertionError("ineligible result must not access credentials"),
                ):
                    result_payload = asyncio.run(
                        maybe_attach_registry_check(payload, firmenakte_client=client)
                    )
            finally:
                registry_job_id_ctx.reset(token)
                asyncio.run(http_client.aclose())
            self.assertEqual(calls, 0, name)
            self.assertNotIn("registry_check", result_payload, name)

    def test_worker_and_synchronous_contexts_share_eligibility_function(self):
        payload = self.corporate_payload()
        decisions = []
        for job_id in ("sync-job", "worker-job"):
            token = registry_job_id_ctx.set(job_id)
            try:
                extracted, reason = automatic_firmenakte_eligibility(deepcopy(payload))
                decisions.append((extracted.model_dump() if extracted else None, reason))
            finally:
                registry_job_id_ctx.reset(token)
        self.assertEqual(decisions[0], decisions[1])
        self.assertEqual(decisions[0][1], "eligible")

    def test_same_job_and_target_reuses_minimized_result(self):
        calls = 0
        state: dict[str, object] = {}

        class Store:
            def get(self, key: str):
                return state.get(key)

            def set_with_ttl(self, key: str, value: object, ttl_seconds: float) -> None:
                state[key] = value

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, headers={"content-type": "application/json"}, json={"data": [company()], "pageNumber": 1, "pageSize": 100, "totalRecords": 1})

        client, http_client = client_for(handler)
        token = registry_job_id_ctx.set("synthetic-job")
        try:
            flags = (
                patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True),
                patch("services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True),
                patch("services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True),
                patch("services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"),
                patch("services.registry.reconciliation.get_runtime_state_store", return_value=Store()),
            )
            with flags[0], flags[1], flags[2], flags[3], flags[4]:
                first = asyncio.run(maybe_attach_registry_check(self.corporate_payload(), firmenakte_client=client))
                second = asyncio.run(maybe_attach_registry_check(self.corporate_payload(), firmenakte_client=client))
        finally:
            registry_job_id_ctx.reset(token)
            asyncio.run(http_client.aclose())
        self.assertEqual(calls, 1)
        self.assertEqual(first["registry_check"], second["registry_check"])

    def test_completed_marker_rebinds_current_scope_and_secondary_facts(self):
        calls = 0
        state: dict[str, object] = {}

        class Store:
            def get(self, key: str):
                return state.get(key)

            def set_with_ttl(self, key: str, value: object, ttl_seconds: float) -> None:
                state[key] = value

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=company(),
            )

        source_document_id = "document-synthetic-marker"
        initial_payload = self.corporate_payload(
            registration_number="FN 123456 a",
            source_document_id=source_document_id,
        )
        replay_payload = target_batch_payload(
            [
                (
                    "company-1",
                    f"{source_document_id}::company-1",
                    "Fictional Alpine GmbH",
                    "FN 123456 a",
                    [source_document_id],
                )
            ]
        )
        replay_payload["targets"][0]["entities"][0].update(
            address="Graz",
            status="inactive",
        )

        client, http_client = client_for(handler)
        token = registry_job_id_ctx.set("synthetic-marker-rebind-job")
        try:
            with patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT",
                True,
            ), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK",
                True,
            ), patch(
                "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER",
                True,
            ), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER",
                "firmenakte",
            ), patch(
                "services.registry.reconciliation.get_runtime_state_store",
                return_value=Store(),
            ):
                initial = asyncio.run(
                    maybe_attach_registry_check(initial_payload, firmenakte_client=client)
                )
                replay = asyncio.run(
                    maybe_attach_registry_check(replay_payload, firmenakte_client=client)
                )
        finally:
            registry_job_id_ctx.reset(token)
            asyncio.run(http_client.aclose())

        self.assertEqual(calls, 1)
        self.assertEqual(initial["registry_check"]["target_entity_id"], "company-1")
        replay_check = replay["targets"][0]["registry_check"]
        self.assertEqual(
            replay_check["target_entity_id"],
            f"{source_document_id}::company-1",
        )
        self.assertEqual(
            replay_check["requested_target_entity_id"],
            f"{source_document_id}::company-1",
        )
        self.assertEqual(replay_check["extracted_facts"]["status"], "inactive")
        status_comparison = next(
            comparison
            for comparison in replay_check["field_comparisons"]
            if comparison["field_name"] == "status"
        )
        self.assertEqual(status_comparison["extracted_value"], "inactive")
        self.assertEqual(status_comparison["status"], "mismatch")

    def test_started_provider_exception_keeps_scope_count_and_cached_safe_result(self):
        sensitive_marker = "PRIVATE-PROVIDER-MESSAGE-MUST-NOT-ESCAPE"
        calls = 0
        state: dict[str, object] = {}

        class Store:
            def get(self, key: str):
                return state.get(key)

            def set_with_ttl(self, key: str, value: object, ttl_seconds: float) -> None:
                state[key] = value

        class FailingClient:
            async def lookup_company(self, registration_number: str):
                nonlocal calls
                calls += 1
                raise RuntimeError(sensitive_marker)

        payload = self.corporate_payload(
            registration_number="FN 123456 a",
            source_document_id="document-synthetic-1",
        )
        token = registry_job_id_ctx.set("synthetic-exception-job")
        try:
            with patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True
            ), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch(
                "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True
            ), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ), patch(
                "services.registry.reconciliation.get_runtime_state_store", return_value=Store()
            ), patch(
                "services.registry.firmenakte_auto_verification.log_event"
            ) as failure_log:
                first = asyncio.run(
                    maybe_attach_registry_check(deepcopy(payload), firmenakte_client=FailingClient())
                )
                second = asyncio.run(
                    maybe_attach_registry_check(deepcopy(payload), firmenakte_client=FailingClient())
                )
        finally:
            registry_job_id_ctx.reset(token)

        self.assertEqual(calls, 1)
        result = first["registry_check"]
        self.assertEqual(result, second["registry_check"])
        self.assertTrue(result["automatic_verification_attempted"])
        self.assertEqual(result["provider_request_count"], 1)
        self.assertEqual(result["target_entity_id"], "company-1")
        self.assertEqual(result["source_document_id"], "document-synthetic-1")
        self.assertEqual(result["requested_target_entity_id"], "company-1")
        self.assertEqual(result["requested_source_document_id"], "document-synthetic-1")
        self.assertEqual(result["scope_binding_status"], "server_bound")
        self.assertEqual(result["source_snapshot"]["failure_classification"], "provider_error")
        self.assertEqual(result["resolution_reason"], "direct_lookup_unavailable")
        self.assertNotIn(sensitive_marker, json.dumps(result))
        self.assertNotIn(sensitive_marker, repr(failure_log.call_args_list))

    def test_replay_after_completed_marker_write_failure_keeps_attempt_count(self):
        sensitive_marker = "SYNTHETIC-PROVIDER-FAILURE-MUST-NOT-ESCAPE"
        calls = 0
        state: dict[str, object] = {}

        class Store:
            def get(self, key: str):
                return state.get(key)

            def set_with_ttl(self, key: str, value: object, ttl_seconds: float) -> None:
                if isinstance(value, dict) and value.get("state") == "completed":
                    raise RuntimeStateUnavailableError("synthetic completed write failure")
                state[key] = value

        class FailingClient:
            async def lookup_company(self, registration_number: str):
                nonlocal calls
                calls += 1
                raise RuntimeError(sensitive_marker)

        payload = self.corporate_payload(
            registration_number="FN 123456 a",
            source_document_id="document-synthetic-1",
        )
        token = registry_job_id_ctx.set("synthetic-marker-write-failure-job")
        try:
            with patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True
            ), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch(
                "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True
            ), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ), patch(
                "services.registry.reconciliation.get_runtime_state_store", return_value=Store()
            ), patch(
                "services.registry.firmenakte_auto_verification.log_event"
            ):
                first = asyncio.run(
                    maybe_attach_registry_check(deepcopy(payload), firmenakte_client=FailingClient())
                )
                replay = asyncio.run(
                    maybe_attach_registry_check(deepcopy(payload), firmenakte_client=FailingClient())
                )
        finally:
            registry_job_id_ctx.reset(token)

        self.assertEqual(calls, 1)
        self.assertTrue(first["registry_check"]["automatic_verification_attempted"])
        self.assertEqual(first["registry_check"]["provider_request_count"], 1)
        replay_result = replay["registry_check"]
        self.assertTrue(replay_result["automatic_verification_attempted"])
        self.assertEqual(replay_result["provider_request_count"], 1)
        self.assertEqual(replay_result["resolution_reason"], "prior_attempt_outcome_unknown")
        self.assertEqual(replay_result["target_entity_id"], "company-1")
        self.assertEqual(replay_result["source_document_id"], "document-synthetic-1")
        self.assertEqual(replay_result["scope_binding_status"], "server_bound")
        RegistryCheckResult.model_validate(replay_result)
        self.assertNotIn(sensitive_marker, json.dumps(replay_result))

    def test_target_batch_checks_each_target_without_following_upstream_companies(self):
        requests: list[str] = []
        payload = target_batch_payload(
            [
                (
                    "company-alpha",
                    "document-alpha::company-alpha",
                    "Synthetic Alpha GmbH",
                    "FN 111111 a",
                    ["document-alpha"],
                ),
                (
                    "company-beta",
                    "document-beta::company-beta",
                    "Synthetic Beta GmbH",
                    "FN 222222 b",
                    ["document-beta"],
                ),
            ]
        )
        payload["targets"][0]["entities"].append(
            {
                "id": "upstream-company",
                "type": "company",
                "name": "Synthetic Upstream GmbH",
                "registration_number": "FN 999999 z",
                "legal_form": "GmbH",
                "jurisdiction": "AT",
                "address": "Wien",
                "source_document_id": "document-alpha",
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)
            response_by_fnr = {
                "111111a": company(fnr="111111a", name="Synthetic Alpha GmbH"),
                "222222b": company(fnr="222222b", name="Synthetic Beta GmbH"),
            }
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=response_by_fnr[request.url.path.rsplit("/", 1)[-1]],
            )

        client, http_client = client_for(handler)
        try:
            with patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True
            ), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch(
                "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True
            ), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ):
                result_payload = asyncio.run(
                    maybe_attach_registry_check(payload, firmenakte_client=client)
                )
        finally:
            asyncio.run(http_client.aclose())

        self.assertCountEqual(
            requests,
            ["/api/v1/businesses/111111a", "/api/v1/businesses/222222b"],
        )
        self.assertNotIn("/api/v1/businesses/999999z", requests)
        self.assertNotIn("registry_check", result_payload)
        for target in result_payload["targets"]:
            check = target["registry_check"]
            self.assertEqual(check["target_entity_id"], target["target_scope_id"])
            self.assertEqual(check["source_document_id"], target["source_document_ids"][0])
            self.assertEqual(check["scope_binding_status"], "server_bound")
            self.assertTrue(check["automatic_verification_attempted"])
            RegistryCheckResult.model_validate(check)

    def test_target_batch_deduplicates_fnr_and_rebinds_each_target_scope(self):
        calls = 0
        payload = target_batch_payload(
            [
                (
                    "company-one",
                    "document-one::company-one",
                    "Synthetic Shared GmbH",
                    "FN 333333 c",
                    ["document-one"],
                ),
                (
                    "company-two",
                    "document-two::company-two",
                    "Synthetic Shared GmbH",
                    "333333c",
                    ["document-two"],
                ),
            ]
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=company(fnr="333333c", name="Synthetic Shared GmbH"),
            )

        client, http_client = client_for(handler)
        try:
            with patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True
            ), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch(
                "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True
            ), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ):
                result_payload = asyncio.run(
                    maybe_attach_registry_check(payload, firmenakte_client=client)
                )
        finally:
            asyncio.run(http_client.aclose())

        self.assertEqual(calls, 1)
        first, second = result_payload["targets"]
        self.assertEqual(first["registry_check"]["target_entity_id"], first["target_scope_id"])
        self.assertEqual(second["registry_check"]["target_entity_id"], second["target_scope_id"])
        self.assertEqual(first["registry_check"]["source_document_id"], "document-one")
        self.assertEqual(second["registry_check"]["source_document_id"], "document-two")
        self.assertEqual(first["registry_check"]["provider_request_count"], 1)
        self.assertEqual(second["registry_check"]["provider_request_count"], 1)

    def test_target_batch_isolates_document_failure_and_mirrors_single_target(self):
        payload = target_batch_payload(
            [
                (
                    "company-ready",
                    "document-ready::company-ready",
                    "Synthetic Ready GmbH",
                    "FN 444444 d",
                    ["document-ready"],
                ),
                (
                    "company-failed",
                    "document-failed::company-failed",
                    "Synthetic Failed GmbH",
                    "FN 555555 e",
                    ["document-failed"],
                ),
                (
                    "company-foreign",
                    "document-foreign::company-foreign",
                    "Synthetic Foreign GmbH",
                    "DE-SYNTHETIC",
                    ["document-foreign"],
                ),
            ],
            processing_errors_by_document={
                "document-failed": [{"type": "synthetic_processing_error"}]
            },
        )
        payload["targets"][2]["entities"][0]["jurisdiction"] = "DE"
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=company(fnr="444444d", name="Synthetic Ready GmbH"),
            )

        client, http_client = client_for(handler)
        try:
            with patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True
            ), patch(
                "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
            ), patch(
                "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True
            ), patch(
                "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
            ):
                result_payload = asyncio.run(
                    maybe_attach_registry_check(payload, firmenakte_client=client)
                )
        finally:
            asyncio.run(http_client.aclose())

        self.assertEqual(calls, 1)
        self.assertTrue(
            result_payload["targets"][0]["registry_check"]["automatic_verification_attempted"]
        )
        failed_check = result_payload["targets"][1]["registry_check"]
        self.assertFalse(failed_check["automatic_verification_attempted"])
        self.assertEqual(failed_check["resolution_reason"], "extraction_incomplete")
        foreign_check = result_payload["targets"][2]["registry_check"]
        self.assertFalse(foreign_check["automatic_verification_attempted"])
        self.assertEqual(foreign_check["resolution_reason"], "target_not_austrian")

        single_payload = target_batch_payload(
            [
                (
                    "company-single",
                    "document-single::company-single",
                    "Synthetic Single GmbH",
                    "FN 666666 f",
                    ["document-current", "document-history"],
                )
            ]
        )
        with patch(
            "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", False
        ):
            single_result = asyncio.run(maybe_attach_registry_check(single_payload))
        target_check = single_result["targets"][0]["registry_check"]
        self.assertEqual(single_result["registry_check"], target_check)
        self.assertIsNone(target_check["source_document_id"])
        self.assertEqual(target_check["target_entity_id"], "document-single::company-single")
        self.assertEqual(target_check["resolution_reason"], "automatic_check_disabled")


if __name__ == "__main__":
    unittest.main()
