"""Synthetic regression tests for target-scoped manual registry checks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from pydantic import ValidationError

from api.routes_registry import check_austrian_registry_route
from services.extraction_service import extract
from services.registry.firmenakte_integration import (
    _submitted_snapshot,
    run_firmenakte_registry_check,
)
from services.registry.mock_provider import MockAustrianRegistryProvider
from services.registry.provider_interface import RegistryProvider, RegistryProviderTransportError
from services.registry.reconciliation import run_austrian_registry_check
from services.registry.schemas import (
    ExtractedCompanyData,
    RegistryCheckRequest,
    RegistryCheckResult,
    RegistryCompanyData,
)


TARGET_ID = "company-synthetic-target"
DOCUMENT_ID = "document-synthetic-1"


def synthetic_company() -> ExtractedCompanyData:
    return ExtractedCompanyData(
        company_name="Synthetic Example GmbH",
        registration_number="FN 765432 y",
        legal_form="GmbH",
        seat="Wien",
    )


def synthetic_registry_company() -> RegistryCompanyData:
    return RegistryCompanyData(
        company_name="Synthetic Example GmbH",
        registration_number="FN 765432 y",
        legal_form="GmbH",
        seat="Wien",
    )


class _FailingProvider(RegistryProvider):
    provider_name = "synthetic-failing-provider"

    async def search_company(self, query: str) -> list[RegistryCompanyData]:
        raise RegistryProviderTransportError("synthetic failure")

    async def get_company_by_registration_number(
        self, registration_number: str
    ) -> RegistryCompanyData | None:
        raise RegistryProviderTransportError("synthetic failure")


class _SyntheticFirmenakteClient:
    def __init__(self, company_data: ExtractedCompanyData | None = None) -> None:
        self.registration_numbers: list[str] = []
        self.company_data = company_data or synthetic_company()
        self.closed = False

    async def lookup_company(self, registration_number: str):
        self.registration_numbers.append(registration_number)
        snapshot = _submitted_snapshot(
            self.company_data,
            retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        return SimpleNamespace(snapshot=snapshot)

    async def aclose(self) -> None:
        self.closed = True


class RegistryTargetScopeTests(unittest.IsolatedAsyncioTestCase):
    def test_legacy_result_keeps_scope_fields_nullable(self):
        result = RegistryCheckResult(
            overall_status="insufficient_data",
            confidence_score=0.0,
            registry_check_available=False,
        )

        self.assertIsNone(result.target_entity_id)
        self.assertIsNone(result.source_document_id)
        self.assertIsNone(result.requested_target_entity_id)
        self.assertIsNone(result.requested_source_document_id)
        self.assertEqual(result.scope_binding_status, "not_requested")

    async def test_austrian_provider_success_and_failure_echo_scope(self):
        success = await run_austrian_registry_check(
            synthetic_company(),
            provider=MockAustrianRegistryProvider([synthetic_registry_company()]),
            target_entity_id=TARGET_ID,
            source_document_id=DOCUMENT_ID,
        )
        failure = await run_austrian_registry_check(
            synthetic_company(),
            provider=_FailingProvider(),
            target_entity_id=TARGET_ID,
            source_document_id=DOCUMENT_ID,
        )

        self.assertTrue(success.registry_check_available)
        self.assertEqual(success.target_entity_id, TARGET_ID)
        self.assertEqual(success.source_document_id, DOCUMENT_ID)
        self.assertEqual(success.requested_target_entity_id, TARGET_ID)
        self.assertEqual(success.requested_source_document_id, DOCUMENT_ID)
        self.assertEqual(success.scope_binding_status, "unverified")
        self.assertFalse(failure.registry_check_available)
        self.assertEqual(failure.target_entity_id, TARGET_ID)
        self.assertEqual(failure.source_document_id, DOCUMENT_ID)
        self.assertEqual(failure.scope_binding_status, "unverified")

    async def test_firmenakte_success_and_unavailable_echo_scope_without_broadening_query(self):
        client = _SyntheticFirmenakteClient()
        success = await run_firmenakte_registry_check(
            synthetic_company(),
            client,  # type: ignore[arg-type]
            target_entity_id=TARGET_ID,
            source_document_id=DOCUMENT_ID,
        )
        unavailable = await run_firmenakte_registry_check(
            synthetic_company(),
            None,
            target_entity_id=TARGET_ID,
            source_document_id=DOCUMENT_ID,
        )

        self.assertEqual(client.registration_numbers, ["765432y"])
        for result in (success, unavailable):
            self.assertEqual(result.target_entity_id, TARGET_ID)
            self.assertEqual(result.source_document_id, DOCUMENT_ID)
        self.assertTrue(success.registry_check_available)
        self.assertFalse(unavailable.registry_check_available)

    async def test_route_propagates_explicit_scope_to_firmenakte_success(self):
        captured: dict[str, str | None] = {}

        async def fake_check(company, client, **kwargs):
            captured.update(kwargs)
            return RegistryCheckResult(
                overall_status="verified",
                confidence_score=1.0,
                target_entity_id=kwargs.get("target_entity_id"),
                source_document_id=kwargs.get("source_document_id"),
            )

        request = RegistryCheckRequest(
            company=synthetic_company(),
            target_entity_id=TARGET_ID,
            source_document_id=DOCUMENT_ID,
        )
        with patch("api.routes_registry.ENABLE_AT_REGISTRY_CHECK", True), patch(
            "api.routes_registry.ENABLE_FIRMENAKTE_PROVIDER", True
        ), patch("api.routes_registry.AT_REGISTRY_PROVIDER", "firmenakte"), patch(
            "api.routes_registry.run_firmenakte_registry_check", new=fake_check
        ):
            response = await check_austrian_registry_route(request, None)

        self.assertEqual(captured["target_entity_id"], TARGET_ID)
        self.assertEqual(captured["source_document_id"], DOCUMENT_ID)
        self.assertEqual(response["target_entity_id"], TARGET_ID)
        self.assertEqual(response["source_document_id"], DOCUMENT_ID)
        self.assertEqual(response["requested_target_entity_id"], TARGET_ID)
        self.assertEqual(response["requested_source_document_id"], DOCUMENT_ID)
        self.assertEqual(response["scope_binding_status"], "unverified")

    async def test_disabled_route_paths_echo_scope_without_provider_call(self):
        request = RegistryCheckRequest(
            company=synthetic_company(),
            target_entity_id=TARGET_ID,
            source_document_id=DOCUMENT_ID,
        )
        settings = ((False, True), (True, False))

        for registry_enabled, provider_enabled in settings:
            with self.subTest(
                registry_enabled=registry_enabled,
                provider_enabled=provider_enabled,
            ), patch(
                "api.routes_registry.ENABLE_AT_REGISTRY_CHECK", registry_enabled
            ), patch(
                "api.routes_registry.ENABLE_FIRMENAKTE_PROVIDER", provider_enabled
            ), patch(
                "api.routes_registry.AT_REGISTRY_PROVIDER", "firmenakte"
            ), patch(
                "api.routes_registry.run_firmenakte_registry_check"
            ) as registry_check:
                response = await check_austrian_registry_route(request, None)

            registry_check.assert_not_called()
            self.assertFalse(response["registry_check_available"])
            self.assertEqual(response["target_entity_id"], TARGET_ID)
            self.assertEqual(response["source_document_id"], DOCUMENT_ID)
            self.assertEqual(response["scope_binding_status"], "unverified")

    def test_requested_aliases_are_backward_compatible_and_conflicts_fail(self):
        request = RegistryCheckRequest(
            company=synthetic_company(),
            requested_target_entity_id=TARGET_ID,
            requested_source_document_id=DOCUMENT_ID,
        )
        self.assertEqual(request.target_entity_id, TARGET_ID)
        self.assertEqual(request.source_document_id, DOCUMENT_ID)

        result = RegistryCheckResult(
            overall_status="verified",
            confidence_score=1.0,
            requested_target_entity_id=TARGET_ID,
            requested_source_document_id=DOCUMENT_ID,
        )
        self.assertEqual(result.target_entity_id, TARGET_ID)
        self.assertEqual(result.source_document_id, DOCUMENT_ID)
        self.assertEqual(result.scope_binding_status, "unverified")

        bound = RegistryCheckResult(
            overall_status="verified",
            confidence_score=1.0,
            requested_target_entity_id=TARGET_ID,
            scope_binding_status="server_bound",
        )
        self.assertEqual(bound.scope_binding_status, "server_bound")

        with self.assertRaises(ValidationError):
            RegistryCheckRequest(
                company=synthetic_company(),
                target_entity_id=TARGET_ID,
                requested_target_entity_id="different-target",
            )

    async def test_extract_route_keeps_automatic_firmenakte_scope_server_bound(self):
        fixture_path = (
            Path(__file__).resolve().parent
            / "fixtures"
            / "phase2_golden"
            / "at_equal_three_owners_fn_confusion.txt"
        )
        raw = fixture_path.read_bytes()
        upload = MagicMock(
            filename=fixture_path.name,
            content_type="text/plain",
        )
        client = _SyntheticFirmenakteClient(
            ExtractedCompanyData(
                company_name="Nordlicht Werkstatt Synthetic GmbH",
                registration_number="FN 610002 z",
                legal_form="GmbH",
                seat="Musterstadt",
            )
        )
        upstream_guards = (
            AsyncMock(side_effect=AssertionError("single-call LLM path must stay offline")),
            AsyncMock(side_effect=AssertionError("chunked LLM path must stay offline")),
            AsyncMock(side_effect=AssertionError("structured LLM path must stay offline")),
            AsyncMock(side_effect=AssertionError("chunk LLM path must stay offline")),
            AsyncMock(side_effect=AssertionError("OpenAI retry path must stay offline")),
            Mock(side_effect=AssertionError("OpenAI provider must stay offline")),
            Mock(side_effect=AssertionError("upstream readiness path must stay offline")),
        )

        with patch(
            "services.extraction_service.read_upload_bytes",
            new=AsyncMock(return_value=raw),
        ), patch(
            "services.extraction_service.validate_upload"
        ), patch(
            "services.extraction_service._requires_async_job_processing",
            return_value=(False, None),
        ), patch(
            "services.extraction_service.purge_expired_jobs"
        ), patch(
            "services.extraction_service.process_single_document_call",
            new=upstream_guards[0],
        ), patch(
            "services.extraction_service.process_chunked_document_call",
            new=upstream_guards[1],
        ), patch(
            "services.extraction_service.execute_structured_extraction_call",
            new=upstream_guards[2],
        ), patch(
            "services.extraction_service.llm_process_chunk",
            new=upstream_guards[3],
        ), patch(
            "services.extraction_service.retry_openai_call",
            new=upstream_guards[4],
        ), patch(
            "services.extraction_service.call_openai_structured",
            new=upstream_guards[5],
        ), patch(
            "services.extraction_service.ensure_upstream_ready",
            new=upstream_guards[6],
        ), patch(
            "services.registry.reconciliation.ENABLE_AT_REGISTRY_AUTO_ENRICHMENT", True
        ), patch(
            "services.registry.reconciliation.ENABLE_AT_REGISTRY_CHECK", True
        ), patch(
            "services.registry.reconciliation.ENABLE_FIRMENAKTE_PROVIDER", True
        ), patch(
            "services.registry.reconciliation.AT_REGISTRY_PROVIDER", "firmenakte"
        ), patch(
            "services.registry.reconciliation.FirmenakteClient.from_environment",
            return_value=client,
        ):
            response = await extract([upload])

        public_payload = json.loads(response.body)
        corporate = public_payload["corporate_result"]
        result = corporate["registry_check"]
        target_id = corporate["graph"]["target_entity_id"]
        source_document_id = corporate["targets"][0]["source_document_ids"][0]

        self.assertEqual(client.registration_numbers, ["610002z"])
        self.assertTrue(client.closed)
        self.assertEqual(result["target_entity_id"], target_id)
        self.assertEqual(result["requested_target_entity_id"], target_id)
        self.assertEqual(result["source_document_id"], source_document_id)
        self.assertEqual(result["requested_source_document_id"], source_document_id)
        self.assertEqual(result["scope_binding_status"], "server_bound")
        self.assertTrue(result["automatic_verification_attempted"])
        self.assertEqual(result["provider_request_count"], 1)
        for guard in upstream_guards[:5]:
            guard.assert_not_awaited()
        for guard in upstream_guards[5:]:
            guard.assert_not_called()

    def test_attempt_flag_and_request_count_cannot_diverge(self):
        with self.assertRaisesRegex(
            ValidationError,
            "automatic_verification_attempted must match provider_request_count",
        ):
            RegistryCheckResult(
                overall_status="insufficient_data",
                confidence_score=0.0,
                automatic_verification_attempted=False,
                provider_request_count=1,
            )


if __name__ == "__main__":
    unittest.main()
