from __future__ import annotations

import asyncio
import ast
import logging
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx

from services.registry.firmenakte_client import (
    FIRMENAKTE_API_ORIGIN,
    FIRMENAKTE_MAX_RESPONSE_BYTES,
    FIRMENAKTE_USER_AGENT,
    FirmenakteClient,
    FirmenakteConfigurationError,
    FirmenakteInputError,
    normalize_firmenakte_lookup_fnr,
)


RETRIEVED_AT = datetime(2026, 8, 22, 10, 0, tzinfo=timezone.utc)
SYNTHETIC_KEY = "synthetic-test-credential"


def company_payload(*, partial: bool = False) -> dict[str, object]:
    payload: dict[str, object] = {
        "fnr": "987654z",
        "name": "Fiktivtal Technik GmbH",
        "legalForm": {"code": "GMBH", "text": "Gesellschaft mit beschränkter Haftung"},
        "lastCrawledAt": "2026-08-21T08:00:00Z",
        "isActive": True,
        "addresses": [
            {
                "street": "Musterweg",
                "houseNumber": "7",
                "zipCode": "9999",
                "city": "Fiktivtal",
                "country": "Österreich",
            }
        ],
        "assignments": [],
    }
    if partial:
        payload["legalForm"] = None
        payload["addresses"] = []
    return payload


class FirmenakteClientConfigurationTests(unittest.TestCase):
    def test_missing_and_blank_environment_configuration_fail_closed(self):
        for environ in ({}, {"FIRMENAKTE_API_KEY": "   "}):
            with self.subTest(environ=environ), self.assertRaisesRegex(
                FirmenakteConfigurationError, "not configured"
            ):
                FirmenakteClient.from_environment(environ=environ)

    def test_credential_is_absent_from_repr_exceptions_and_logs(self):
        client = FirmenakteClient(api_key=SYNTHETIC_KEY)
        try:
            self.assertNotIn(SYNTHETIC_KEY, repr(client))
            with self.assertRaises(FirmenakteInputError) as context:
                normalize_firmenakte_lookup_fnr("not/a/company")
            self.assertNotIn(SYNTHETIC_KEY, str(context.exception))
            with self.assertLogs(level=logging.CRITICAL) as captured:
                logging.critical("transport security test")
            self.assertNotIn(SYNTHETIC_KEY, " ".join(captured.output))
        finally:
            asyncio.run(client.aclose())

    def test_input_normalization_accepts_safe_human_forms(self):
        forms = ("34853f", "FN 34853f", " fn 034853 F ", "34853 f")
        self.assertEqual({normalize_firmenakte_lookup_fnr(value) for value in forms}, {"34853f"})

    def test_malformed_path_query_and_control_inputs_are_rejected(self):
        for value in ("", "../34853f", "34853f?x=1", "34853f/other", "AT34853f", "34853f\n"):
            with self.subTest(value=value), self.assertRaises(FirmenakteInputError):
                normalize_firmenakte_lookup_fnr(value)


class FirmenakteClientAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def _lookup(
        self,
        handler: object,
        registration_number: str = "FN 0987654 Z",
    ) -> tuple[object, httpx.AsyncClient, FirmenakteClient]:
        transport = httpx.MockTransport(handler)
        http_client = httpx.AsyncClient(transport=transport)
        client = FirmenakteClient(
            api_key=SYNTHETIC_KEY,
            http_client=http_client,
            clock=lambda: RETRIEVED_AT,
        )
        result = await client.lookup_company(registration_number)
        return result, http_client, client

    async def test_success_uses_exact_method_origin_path_and_headers(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, request=request, json=company_payload())

        result, http_client, client = await self._lookup(handler)
        try:
            self.assertEqual(len(captured), 1)
            request = captured[0]
            self.assertEqual(request.method, "GET")
            self.assertEqual(str(request.url), f"{FIRMENAKTE_API_ORIGIN}/api/v1/businesses/987654z")
            self.assertEqual(request.url.query, b"")
            self.assertEqual(request.headers["x-api-key"], SYNTHETIC_KEY)
            self.assertEqual(request.headers["accept"], "application/json")
            self.assertEqual(request.headers["user-agent"], "KYClarity/1.0")
            self.assertEqual(request.headers["user-agent"], FIRMENAKTE_USER_AGENT)
            self.assertNotIn(SYNTHETIC_KEY, str(request.url))
            self.assertEqual(result.http_status, 200)
            self.assertEqual(result.snapshot.retrieved_at, RETRIEVED_AT)
            self.assertEqual(result.snapshot.availability, "available")
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_complete_and_partial_results_use_existing_mapper(self):
        for partial, expected in ((False, "available"), (True, "partial")):
            with self.subTest(partial=partial):
                def handler(request: httpx.Request, partial: bool = partial) -> httpx.Response:
                    return httpx.Response(200, request=request, json=company_payload(partial=partial))

                with patch(
                    "services.registry.firmenakte_client.map_firmenakte_response",
                    wraps=__import__(
                        "services.registry.firmenakte_client", fromlist=["map_firmenakte_response"]
                    ).map_firmenakte_response,
                ) as mapper:
                    result, http_client, client = await self._lookup(handler)
                    try:
                        self.assertEqual(result.snapshot.availability, expected)
                        self.assertEqual(mapper.call_count, 1)
                        self.assertEqual(mapper.call_args.args[0]["fnr"], "987654z")
                    finally:
                        await client.aclose()
                        await http_client.aclose()

    async def test_result_retains_no_raw_response_or_credential(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json=company_payload())

        result, http_client, client = await self._lookup(handler)
        try:
            serialized = result.snapshot.model_dump_json()
            self.assertNotIn(SYNTHETIC_KEY, repr(result))
            self.assertNotIn(SYNTHETIC_KEY, serialized)
            self.assertFalse(hasattr(result, "response"))
            self.assertFalse(hasattr(result.snapshot, "raw_response"))
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_mapping_is_deterministic_for_fixed_clock(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json=company_payload())

        first, first_http, first_client = await self._lookup(handler)
        second, second_http, second_client = await self._lookup(handler)
        try:
            self.assertEqual(first.snapshot.model_dump_json(), second.snapshot.model_dump_json())
        finally:
            await first_client.aclose()
            await second_client.aclose()
            await first_http.aclose()
            await second_http.aclose()

    async def test_documented_statuses_map_without_observations(self):
        cases = (
            (400, {"title": "Invalid request", "status": 400}, "invalid_response"),
            (401, {"error": "Unauthorized"}, "unauthorized"),
            (404, {"title": "Not found", "status": 404}, "not_found"),
            (429, {"error": "Rate limited"}, "rate_limited"),
            (500, {"title": "Server error", "status": 500}, "provider_unavailable"),
        )
        for status, body, classification in cases:
            with self.subTest(status=status):
                def handler(request: httpx.Request, status: int = status, body: object = body) -> httpx.Response:
                    media_type = "application/json" if status in {401, 429} else "application/problem+json"
                    return httpx.Response(status, request=request, json=body, headers={"content-type": media_type})

                result, http_client, client = await self._lookup(handler)
                try:
                    self.assertEqual(result.snapshot.failure_classification, classification)
                    self.assertEqual(result.snapshot.observations, ())
                finally:
                    await client.aclose()
                    await http_client.aclose()

    async def test_user_agent_is_fixed_despite_injected_client_defaults(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, request=request, json=company_payload())

        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            headers={"User-Agent": "caller-controlled-value"},
        )
        client = FirmenakteClient(
            api_key=SYNTHETIC_KEY,
            http_client=http_client,
            clock=lambda: RETRIEVED_AT,
        )
        try:
            result = await client.lookup_company("987654z")
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].headers["user-agent"], FIRMENAKTE_USER_AGENT)
            self.assertNotIn("caller-controlled-value", result.snapshot.model_dump_json())
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_cloudflare_403_is_access_denied_without_body_read_or_retry(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                403,
                request=request,
                content=b"synthetic-cloudflare-body-that-must-not-escape",
                headers={"content-type": "text/html", "cf-ray": "synthetic-ray"},
            )

        result, http_client, client = await self._lookup(handler)
        try:
            serialized = result.snapshot.model_dump_json()
            self.assertEqual(len(requests), 1)
            self.assertEqual(result.http_status, 403)
            self.assertEqual(result.snapshot.failure_classification, "access_denied")
            self.assertEqual(result.snapshot.observations, ())
            self.assertNotIn("synthetic-cloudflare-body", serialized)
            self.assertNotIn("synthetic-ray", serialized)
            self.assertNotIn(SYNTHETIC_KEY, serialized)
            self.assertNotIn(FIRMENAKTE_USER_AGENT, serialized)
            self.assertNotIn("x-api-key", serialized.lower())
            self.assertNotIn("user-agent", serialized.lower())
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_timeout_and_transport_failures_map_to_unavailable(self):
        exceptions = (
            httpx.ReadTimeout("synthetic timeout"),
            httpx.ConnectError("synthetic DNS failure"),
            httpx.TransportError("synthetic TLS failure"),
        )
        for exception in exceptions:
            with self.subTest(exception=type(exception).__name__):
                def handler(request: httpx.Request, exception: Exception = exception) -> httpx.Response:
                    raise exception

                result, http_client, client = await self._lookup(handler)
                try:
                    self.assertIsNone(result.http_status)
                    self.assertEqual(result.snapshot.failure_classification, "provider_unavailable")
                    self.assertEqual(result.snapshot.observations, ())
                finally:
                    await client.aclose()
                    await http_client.aclose()

    async def test_invalid_json_wrong_content_type_and_schema_failure(self):
        responses = (
            lambda request: httpx.Response(
                200, request=request, content=b"not-json", headers={"content-type": "application/json"}
            ),
            lambda request: httpx.Response(
                200, request=request, content=b"{}", headers={"content-type": "text/plain"}
            ),
            lambda request: httpx.Response(200, request=request, json={"fnr": "987654z", "name": 123}),
        )
        for handler in responses:
            with self.subTest(handler=handler):
                result, http_client, client = await self._lookup(handler)
                try:
                    self.assertEqual(result.snapshot.failure_classification, "invalid_response")
                    self.assertEqual(result.snapshot.observations, ())
                finally:
                    await client.aclose()
                    await http_client.aclose()

    async def test_oversized_declared_response_is_rejected_before_parsing(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                request=request,
                content=b"{}",
                headers={
                    "content-type": "application/json",
                    "content-length": str(FIRMENAKTE_MAX_RESPONSE_BYTES + 1),
                },
            )

        result, http_client, client = await self._lookup(handler)
        try:
            self.assertEqual(result.snapshot.failure_classification, "invalid_response")
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_success_does_not_emit_excluded_business_observations(self):
        payload = company_payload()
        payload["assignments"] = [{"function": "GESCHAEFTSFUEHRER", "name": "Fictional Person"}]
        payload["shareholders"] = [{"name": "Fictional Holding", "share": 100}]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json=payload)

        result, http_client, client = await self._lookup(handler)
        try:
            excluded = ("managing_director", "ownership", "shareholder", "ubo")
            observed_fields = {item.normalized_field for item in result.snapshot.observations}
            self.assertFalse(any(term in field for term in excluded for field in observed_fields))
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_unexpected_status_and_redirect_are_not_followed(self):
        for status in (418, 302):
            requests: list[httpx.Request] = []

            def handler(request: httpx.Request, status: int = status) -> httpx.Response:
                requests.append(request)
                headers = {"location": "https://example.invalid/credential-target"} if status == 302 else {}
                return httpx.Response(status, request=request, headers=headers, content=b"")

            with self.subTest(status=status):
                result, http_client, client = await self._lookup(handler)
                try:
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(result.snapshot.failure_classification, "unexpected_provider_response")
                    self.assertEqual(result.snapshot.observations, ())
                finally:
                    await client.aclose()
                    await http_client.aclose()

    async def test_invalid_input_causes_no_request(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(500, request=request)

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = FirmenakteClient(api_key=SYNTHETIC_KEY, http_client=http_client)
        try:
            with self.assertRaises(FirmenakteInputError):
                await client.lookup_company("../../secret")
            self.assertEqual(requests, [])
        finally:
            await client.aclose()
            await http_client.aclose()

    async def test_owned_client_closes_deterministically(self):
        client = FirmenakteClient(api_key=SYNTHETIC_KEY)
        self.assertFalse(client._closed)
        await client.aclose()
        self.assertTrue(client._closed)
        await client.aclose()


class FirmenakteClientBoundaryTests(unittest.TestCase):
    def test_client_is_not_imported_by_production_flows(self):
        repository_root = Path(__file__).resolve().parents[1]
        forbidden_roots = (
            repository_root / "main.py",
            repository_root / "services" / "extraction_service.py",
            repository_root / "services" / "ubo_service.py",
        )
        for path in forbidden_roots:
            if not path.exists():
                continue
            with self.subTest(path=path.relative_to(repository_root)):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                imports = {
                    node.module
                    for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) and node.module is not None
                }
                self.assertNotIn("services.registry.firmenakte_client", imports)
