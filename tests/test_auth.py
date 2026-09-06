"""High-signal regression tests for extraction flow, hardening, and UBO logic.

The suite intentionally mixes endpoint tests and targeted helper tests because
many regressions only show up when parsing, routing, and post-processing are
composed together.
"""

import asyncio
import hashlib
import io
import json
import os
import time
import unittest
import uuid
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError, APITimeoutError
from PIL import Image

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import main
from config.jurisdictions import JURISDICTIONS_CONFIG
from parsers import share_capital as share_capital_parser
from schemas import ChunkExtractionResult, Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.auth_service import get_auth_observability_snapshot, validate_auth_configuration
from services import extraction_service as extraction_service_module
from services.ingestion_service import extract_text_from_chart_visual_pages
from services.postprocess_service import (
    _condense_organigram_graph,
    _is_organigram_like_document,
    build_identity_response_payload,
)


def make_openai_response(content: str):
    """Build a minimal fake Responses API object for unit tests."""

    return SimpleNamespace(
        output_text=content,
        output=[],
    )


def sample_entity(**overrides):
    payload = {
        "entity_id": "entity-1",
        "entity_type": "company",
        "name": "Acme GmbH",
        "canonical_name": "acme gmbh",
        "jurisdiction": "AT",
        "registration_number": None,
        "address": None,
        "source_file": "test.txt",
        "page": None,
        "evidence_text": "Acme GmbH",
        "confidence": "high",
    }
    payload.update(overrides)
    return Entity.model_validate(payload)


def sample_relationship(**overrides):
    payload = {
        "relationship_id": "rel-1",
        "from_entity_name": "Alice Example",
        "to_entity_name": "Acme GmbH",
        "relationship_type": "owns",
        "ownership_percent": 75.0,
        "ownership_basis": "direct",
        "source_file": "test.txt",
        "page": None,
        "evidence_text": "Alice Example owns 75% of Acme GmbH",
        "confidence": "high",
    }
    payload.update(overrides)
    return Relationship.model_validate(payload)


async def fake_llm_process_chunk(_chunk):
    return ChunkExtractionResult(
        entities=[
            sample_entity(entity_id="entity-1", name="Acme GmbH", canonical_name="acme gmbh"),
            sample_entity(
                entity_id="entity-2",
                entity_type="person",
                name="Alice Example",
                canonical_name="alice example",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Alice Example",
            ),
        ],
        relationships=[sample_relationship()],
        ambiguities=[],
    )


async def fake_process_single_document_call(_segments, _visual_pages=None):
    return await fake_llm_process_chunk(None)


async def fake_process_chunked_document_call(_segments):
    return await fake_llm_process_chunk(None)


async def fake_extract_payload_from_uploads(_file_payloads, **_execution_options):
    provenance = {
        "source_document_id": "document_0001",
        "source_file": "synthetic.txt",
        "page": 1,
        "evidence_text": "Acme GmbH synthetic source assertion",
        "extraction_method": "deterministic_parser",
    }
    corporate_result = {
        "entities": [
            {
                "id": "entity-1",
                "type": "company",
                "name": "Acme GmbH",
                "canonical_name": "acme gmbh",
                **provenance,
                "evidence_references": [dict(provenance)],
            }
        ],
        "relationships": [],
        "ubo_analysis": {
            "target_entity": None,
            "ubo_list": [],
            "ownership_ubos": [],
            "foundation_ubos": [],
            "control_ubos": [],
            "fallback_ubos": [],
            "chains": [],
            "notes": [],
            "unresolved_ambiguities": [],
        },
    }
    return {
        **corporate_result,
        "document_result_type": "corporate",
        "corporate_result": corporate_result,
    }


def sample_visual_page(**overrides):
    payload = {
        "source_file": "test.png",
        "page": 1,
        "mime_type": "image/png",
        "data_url": "data:image/png;base64,ZmFrZQ==",
    }
    payload.update(overrides)
    return main.VisualDocumentPage(**payload)


def make_png_bytes():
    buffer = io.BytesIO()
    image = Image.new("RGB", (4, 4), color="white")
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_noisy_png_bytes(width: int = 2400, height: int = 2400):
    buffer = io.BytesIO()
    image = Image.effect_noise((width, height), 100).convert("RGB")
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_job_contract_headers(
    *,
    correlation_id: str,
    filename: str,
    raw: bytes,
    content_type: str,
    api_key: str = "test-secret",
) -> dict[str, str]:
    job_id_bytes = bytearray(hashlib.sha256(correlation_id.encode("utf-8")).digest()[:16])
    job_id_bytes[6] = (job_id_bytes[6] & 0x0F) | 0x40
    job_id_bytes[8] = (job_id_bytes[8] & 0x3F) | 0x80
    manifest = {
        "version": 1,
        "files": [{
            "index": 0,
            "name": filename,
            "size": len(raw),
            "type": content_type,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }],
    }
    return {
        "X-API-Key": api_key,
        "X-Request-ID": correlation_id,
        "X-Job-ID": str(uuid.UUID(bytes=bytes(job_id_bytes))),
        "X-Upload-Intent-Digest": hashlib.sha256(
            json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


class ExtractHardeningTests(unittest.TestCase):
    def setUp(self):
        # The default patches keep endpoint tests focused on backend orchestration
        # rather than external OpenAI calls or file parsing side effects.
        os.environ["KYCLARITY_SERVICE_CREDENTIALS_JSON"] = json.dumps(
            {
                "credentials": [
                    {
                        "client_id": "extract-client",
                        "api_key": "test-secret",
                        "scopes": ["extract:run", "jobs:create", "jobs:read"],
                        "rate_limit_per_minute": 1000,
                        "burst_limit": 200,
                        "max_concurrent_jobs": 2,
                    },
                    {
                        "client_id": "admin-client",
                        "api_key": "admin-secret",
                        "scopes": ["admin:ops", "jobs:read"],
                        "rate_limit_per_minute": 1000,
                        "burst_limit": 200,
                    },
                    {
                        "client_id": "debug-client",
                        "api_key": "debug-secret",
                        "scopes": ["debug:read"],
                        "rate_limit_per_minute": 1000,
                        "burst_limit": 200,
                    },
                    {
                        "client_id": "partner-client",
                        "api_key": "partner-secret",
                        "scopes": ["jobs:read"],
                        "rate_limit_per_minute": 1000,
                        "burst_limit": 200,
                    },
                    {
                        "client_id": "disabled-client",
                        "api_key": "disabled-secret",
                        "scopes": ["extract:run"],
                        "enabled": False,
                    },
                    {
                        "client_id": "limited-client",
                        "api_key": "limited-secret",
                        "scopes": ["extract:run"],
                        "rate_limit_per_minute": 1,
                        "burst_limit": 1,
                    },
                ]
            }
        )
        os.environ.pop("AUTH_LEGACY_SHARED_KEY_ENABLED", None)
        os.environ.pop("KYCLARITY_API_KEY", None)
        main.reset_job_worker_state()
        main.reset_job_spool_store()
        main.reset_auth_runtime_state()
        main.reset_runtime_state_store()
        main.upstream_health_state.clear()
        main.extraction_jobs.clear()
        main.request_id_job_index.clear()
        main.extraction_result_cache.clear()
        # Keep one AnyIO portal alive for the whole test. Embedded workers are
        # application-lifespan tasks; using a TestClient without entering its
        # context creates a short-lived event loop per request and cancels the
        # worker as soon as the POST response is returned.
        self.client = TestClient(main.app, raise_server_exceptions=False)
        self.client.__enter__()
        self.base_headers = {"X-API-Key": "test-secret"}
        self.admin_headers = {"X-API-Key": "admin-secret"}
        self.debug_headers = {"X-API-Key": "debug-secret"}
        self.partner_headers = {"X-API-Key": "partner-secret"}
        self.disabled_headers = {"X-API-Key": "disabled-secret"}
        self.limited_headers = {"X-API-Key": "limited-secret"}
        self.default_patches = [
            patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5),
            patch.object(main, "process_single_document_call", fake_process_single_document_call),
            patch.object(main, "process_chunked_document_call", fake_process_chunked_document_call),
        ]
        for patcher in self.default_patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()
        self.client.__exit__(None, None, None)
        os.environ.pop("KYCLARITY_SERVICE_CREDENTIALS_JSON", None)
        os.environ.pop("AUTH_LEGACY_SHARED_KEY_ENABLED", None)
        os.environ.pop("AUTH_ALLOW_LEGACY_IN_PRODUCTION", None)
        os.environ.pop("KYCLARITY_API_KEY", None)
        os.environ.pop("ENV", None)
        main.reset_job_worker_state()
        main.reset_job_spool_store()
        main.reset_auth_runtime_state()
        main.reset_runtime_state_store()
        main.upstream_health_state.clear()
        main.extraction_jobs.clear()
        main.request_id_job_index.clear()
        main.extraction_result_cache.clear()

    def upload(self, *, files=None, headers=None):
        return self.client.post(
            "/extract",
            headers=self.base_headers if headers is None else headers,
            files=files if files is not None else {"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )

    def create_job(self, *, files=None, headers=None, params=None):
        return self.client.post(
            "/jobs",
            params=params,
            headers=self.base_headers if headers is None else headers,
            files=files if files is not None else {"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )

    def create_job_v2(self, *, files=None, headers=None, params=None):
        upload_files = files if files is not None else {
            "files": ("test.txt", io.BytesIO(b"abc"), "text/plain")
        }
        request_headers = dict(self.base_headers if headers is None else headers)
        correlation_id = request_headers.get("X-Request-ID") or str(uuid.uuid4())
        request_headers.setdefault("X-Request-ID", correlation_id)
        file_tuple = upload_files["files"]
        filename, stream, content_type = file_tuple
        position = stream.tell()
        raw = stream.read()
        stream.seek(position)
        contract_headers = make_job_contract_headers(
            correlation_id=correlation_id,
            filename=filename,
            raw=raw,
            content_type=content_type,
            api_key=request_headers.get("X-API-Key", "test-secret"),
        )
        request_headers.setdefault("X-Job-ID", contract_headers["X-Job-ID"])
        request_headers.setdefault(
            "X-Upload-Intent-Digest", contract_headers["X-Upload-Intent-Digest"]
        )
        return self.client.post(
            "/v2/jobs",
            params=params,
            headers=request_headers,
            files=upload_files,
        )

    def wait_for_job(self, job_id: str, *, headers=None, timeout_seconds: float = 1.0):
        deadline = time.time() + timeout_seconds
        last_response = None
        while time.time() < deadline:
            last_response = self.client.get(
                f"/jobs/{job_id}",
                headers=self.base_headers if headers is None else headers,
            )
            self.assertEqual(last_response.status_code, 200)
            payload = last_response.json()
            if payload["status"] in {"completed", "failed", "timed_out"}:
                return payload
            time.sleep(0.01)
        self.fail(f"Job {job_id} did not reach a terminal state. Last response: {last_response.json() if last_response else None}")

    def assert_error(self, response, status_code, code, message):
        self.assertEqual(response.status_code, status_code)
        payload = response.json()
        self.assertEqual(payload["error"]["code"], code)
        self.assertEqual(payload["error"]["message"], message)
        self.assertTrue(payload["error"]["request_id"])
        self.assertEqual(response.headers["X-Request-ID"], payload["error"]["request_id"])

    def test_extract_missing_header_returns_401(self):
        response = self.upload(headers={})
        self.assert_error(response, 401, "unauthorized", "Invalid or missing credential.")

    def test_extract_wrong_key_returns_401(self):
        response = self.upload(headers={"X-API-Key": "wrong-secret"})
        self.assert_error(response, 401, "unauthorized", "Invalid or missing credential.")

    def test_extract_accepts_x_api_key(self):
        response = self.upload(headers={"X-API-Key": "test-secret"})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("entities", payload)
        self.assertIn("relationships", payload)
        self.assertIn("ubo_analysis", payload)
        self.assertIn("id", payload["entities"][0])
        self.assertIn("type", payload["entities"][0])
        self.assertNotIn("entity_id", payload["entities"][0])
        self.assertNotIn("entity_type", payload["entities"][0])
        self.assertIn("id", payload["relationships"][0])
        self.assertIn("from", payload["relationships"][0])
        self.assertIn("to", payload["relationships"][0])
        self.assertIn("type", payload["relationships"][0])
        self.assertNotIn("relationship_id", payload["relationships"][0])
        self.assertNotIn("from_entity_name", payload["relationships"][0])
        self.assertNotIn("to_entity_name", payload["relationships"][0])
        self.assertNotIn("relationship_type", payload["relationships"][0])
        self.assertTrue(response.headers["X-Request-ID"])

    def test_extract_accepts_bearer_auth(self):
        response = self.upload(headers={"Authorization": "Bearer test-secret"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("ubo_analysis", response.json())
        self.assertTrue(response.headers["X-Request-ID"])

    def test_request_id_header_is_preserved(self):
        response = self.upload(headers={"X-API-Key": "test-secret", "X-Request-ID": "req-123"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Request-ID"], "req-123")

    def test_sensitive_request_id_header_is_replaced_before_public_error(self):
        presented = "P<AUTSYNTHETIC<<<<<<<<<<<<<<<<<<<<X1234567"
        response = self.client.post(
            "/extract",
            headers={"X-API-Key": "test-secret", "X-Request-ID": presented},
        )

        self.assertEqual(response.status_code, 422)
        serialized = json.dumps(response.json())
        self.assertNotEqual(response.headers["X-Request-ID"], presented)
        self.assertNotIn("X1234567", serialized)
        self.assertNotIn("P<AUTSYNTHETIC", serialized)

    def test_invalid_request_returns_422_with_request_id(self):
        response = self.client.post("/extract", headers=self.base_headers)
        self.assert_error(response, 422, "validation_error", "Invalid request payload.")

    def test_empty_upload_returns_400(self):
        response = self.upload(files={"files": ("empty.txt", io.BytesIO(b""), "text/plain")})
        self.assert_error(response, 400, "bad_request", "Uploaded file is empty.")

    def test_wrong_file_type_returns_415(self):
        response = self.upload(files={"files": ("malware.exe", io.BytesIO(b"abc"), "application/octet-stream")})
        self.assert_error(
            response,
            415,
            "unsupported_media_type",
            "Uploaded file has an unsupported file type.",
        )

    def test_wrong_content_type_returns_415(self):
        response = self.upload(files={"files": ("valid.txt", io.BytesIO(b"abc"), "application/xml")})
        self.assert_error(
            response,
            415,
            "unsupported_media_type",
            "Uploaded file has an unsupported content type.",
        )

    def test_oversized_upload_returns_413(self):
        with patch.object(main, "MAX_UPLOAD_SIZE_BYTES", 5):
            response = self.upload(files={"files": ("large.txt", io.BytesIO(b"123456"), "text/plain")})
        self.assert_error(
            response,
            413,
            "payload_too_large",
            "Uploaded file exceeds the maximum allowed size.",
        )

    def test_extract_rejects_chart_documents_and_requires_async_jobs(self):
        chart_plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=[],
            relevant_segments=[],
            visual_pages=[sample_visual_page(source_file="IMFARR.png", page=1)],
            document_class="organigram_or_structure_chart",
            decision_trace=["organigram terminology detected"],
        )
        with patch.object(main, "route_uploaded_file", return_value=chart_plan):
            response = self.upload(files={"files": ("IMFARR.png", io.BytesIO(make_png_bytes()), "image/png")})

        self.assert_error(
            response,
            409,
            "conflict",
            "The request conflicts with the current processing mode.",
        )

    def test_upstream_timeout_returns_504(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
            with patch.object(main.client.responses, "create", side_effect=APITimeoutError(request)):
                response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertTrue(payload["degraded"]["upstream_failure"])
        self.assertEqual(payload["processing_errors"][0]["stage"], "entity_extraction")
        self.assertEqual(payload["processing_errors"][0]["upstream_service"], "openai")
        self.assertEqual(payload["processing_errors"][0]["type"], "timeout")
        self.assertEqual(payload["processing_errors"][0]["failure_category"], "timeout")
        self.assertEqual(payload["processing_errors"][0]["model"], "gpt-5.2")

    def test_upstream_connection_error_returns_503(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
            with patch.object(main.client.responses, "create", side_effect=APIConnectionError(request=request)):
                response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertTrue(payload["degraded"]["upstream_failure"])
        self.assertEqual(payload["processing_errors"][0]["upstream_service"], "openai")
        self.assertEqual(payload["processing_errors"][0]["type"], "connection")
        self.assertEqual(payload["processing_errors"][0]["failure_category"], "availability_failure")

    def test_upstream_rate_limit_retries_then_returns_partial(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        upstream_response = httpx.Response(429, request=request, json={"error": {"message": "Rate limit hit"}})
        error = APIStatusError("rate limited", response=upstream_response, body={"error": {"message": "Rate limit hit"}})
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "OPENAI_MAX_RETRIES", 1):
            with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                with patch.object(main, "OPENAI_RETRY_JITTER_SECONDS", 0.0):
                    with patch.object(
                        main.client.responses,
                        "create",
                        side_effect=[error, error],
                    ) as create_mock:
                        response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertEqual(payload["processing_errors"][0]["type"], "rate_limit")
        self.assertEqual(payload["processing_errors"][0]["failure_category"], "rate_limit")
        self.assertEqual(payload["processing_errors"][0]["upstream_status_code"], 429)
        self.assertEqual(payload["processing_errors"][0]["retry_attempt"], 2)
        self.assertEqual(create_mock.call_count, 2)

    def test_upstream_status_error_omits_provider_body(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        upstream_response = httpx.Response(500, request=request, json={"error": {"message": "upstream exploded"}})
        error = APIStatusError("upstream exploded", response=upstream_response, body={"error": {"message": "upstream exploded"}})
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "OPENAI_MAX_RETRIES", 0):
            with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                with patch.object(main.client.responses, "create", side_effect=error):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertEqual(payload["processing_errors"][0]["type"], "connection")
        self.assertEqual(payload["processing_errors"][0]["upstream_service"], "openai")
        self.assertEqual(payload["processing_errors"][0]["upstream_status_code"], 500)
        self.assertNotIn("details", payload["processing_errors"][0])
        self.assertNotIn("upstream exploded", json.dumps(payload))

    def test_upstream_status_error_returns_502(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        upstream_response = httpx.Response(500, request=request)
        error = APIStatusError("upstream exploded", response=upstream_response, body=None)
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
            with patch.object(main.client.responses, "create", side_effect=error):
                response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertEqual(payload["processing_errors"][0]["type"], "connection")
        self.assertEqual(payload["processing_errors"][0]["upstream_service"], "openai")

    def test_openai_calls_use_configured_model_and_service_tier(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()

        chunk_json = json_string(
            {
                "entities": [
                    sample_entity(
                        entity_id="entity-2",
                        entity_type="person",
                        name="Alice Example",
                        canonical_name="alice example",
                        source_file="test.txt",
                        evidence_text="Alice Example",
                    ).model_dump(mode="json")
                ],
                "relationships": [],
                "ambiguities": [],
            }
        )
        with patch.object(main, "OPENAI_MODEL", "gpt-5.2"):
            with patch.object(main, "OPENAI_SERVICE_TIER", "flex"):
                with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                    with patch.object(
                        main.client.responses,
                        "create",
                        side_effect=[make_openai_response(chunk_json)],
                    ) as create_mock:
                        response = self.upload()

        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(create_mock.call_count, 1)
        for call in create_mock.call_args_list:
            self.assertEqual(call.kwargs["model"], "gpt-5.2")
            self.assertEqual(call.kwargs["service_tier"], "flex")

    def test_schema_validation_failure_retries_and_returns_502(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()

        invalid_chunk = json_string({"entities": [{}], "relationships": [], "ambiguities": []})
        chunked_metrics = main.ProcessingStrategyMetrics(
            relevant_char_count=20000,
            page_count=6,
            segment_count=8,
            ocr_noise_score=0.1,
            complexity_score=5.0,
        )
        with patch.object(main, "OPENAI_MAX_RETRIES", 1):
            with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                with patch.object(main, "choose_processing_strategy", return_value=("chunked", chunked_metrics)):
                    with patch.object(
                        main.client.responses,
                        "create",
                        side_effect=[make_openai_response(invalid_chunk), make_openai_response(invalid_chunk)],
                    ):
                        response = self.upload()

        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertEqual(payload["processing_errors"][0]["type"], "invalid_response")

    def test_invalid_upstream_json_returns_partial(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()

        invalid_json = "{not-json"
        # The single-call path performs one validation retry and then falls
        # back to chunked extraction, which itself gets one validation retry.
        with patch.object(main, "OPENAI_MAX_RETRIES", 0):
            with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                with patch.object(
                    main.client.responses,
                    "create",
                    side_effect=[
                        make_openai_response(invalid_json),
                        make_openai_response(invalid_json),
                        make_openai_response(invalid_json),
                        make_openai_response(invalid_json),
                    ],
                ):
                    response = self.upload()

        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertEqual(payload["processing_errors"][0]["type"], "invalid_response")
        self.assertEqual(payload["processing_errors"][0]["failure_category"], "malformed_response")

    def test_extract_preserves_parser_facts_when_upstream_step_fails(self):
        parser_result = ChunkExtractionResult(
            entities=[
                sample_entity(
                    entity_id="parser-entity-1",
                    name="Structured Target GmbH",
                    canonical_name="structured target gmbh",
                    evidence_text="FIRMA Structured Target GmbH",
                )
            ],
            relationships=[],
            ambiguities=["parser_register: subject entity found but no high-confidence structured relationships extracted"],
        )
        single_mock = AsyncMock(
            side_effect=main.UpstreamServiceError(
                status_code=503,
                message="Upstream connection error during document analysis.",
                stage="llm_single",
                upstream_service="openai",
                error_kind="connection",
                details="OpenAI connection error.",
                upstream_status_code=503,
                model="gpt-5.2",
                retry_attempt=1,
                failure_category="availability_failure",
                retryable=True,
                execution_mode="single_call",
                timeout_profile="single_text",
            )
        )
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(
            main,
            "build_deterministic_document_facts",
            return_value=(parser_result, False, parser_result.ambiguities),
        ):
            with patch.object(main, "process_single_document_call", single_mock):
                with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "unstructured but short document"):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["partial"])
        self.assertTrue(payload["degraded"]["upstream_failure"])
        entity_names = {entity["name"] for entity in payload["entities"]}
        self.assertIn("Structured Target GmbH", entity_names)

    def test_upstream_retry_succeeds_before_partial_fallback(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()
        chunk_json = json_string(fake_chunk_payload())
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        with patch.object(main, "OPENAI_MAX_RETRIES", 2):
            # Keep the retry test's successful model evidence locally bindable.
            # Unrelated fabricated evidence is intentionally dropped by the
            # public provenance boundary and is covered by dedicated tests.
            source_text = (
                "Acme GmbH\n"
                "Alice Example\n"
                "Alice Example owns 75% of Acme GmbH\n"
            )
            with patch.object(main, "extract_text_from_generic_bytes", lambda *_: source_text):
                with patch.object(
                    main.client.responses,
                    "create",
                    side_effect=[APIConnectionError(request=request), make_openai_response(chunk_json)],
                ) as create_mock:
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertNotIn("partial", payload)
        self.assertEqual(create_mock.call_count, 2)

    def test_health_endpoint_exposes_openai_state(self):
        response = self.client.get("/health/upstreams", headers=self.admin_headers)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("openai", payload["upstreams"])
        self.assertIn("configured", payload["upstreams"]["openai"])
        self.assertIn("reachable", payload["upstreams"]["openai"])
        self.assertIn("circuit_open", payload["upstreams"]["openai"])
        self.assertNotIn("last_error_message", payload["upstreams"]["openai"])
        self.assertIn("auth", payload)
        self.assertIn("configured_auth_modes", payload["auth"])
        self.assertIn("counters", payload["auth"])
        self.assertEqual(payload["job_protocol"]["protocol_version"], "v2")
        self.assertTrue(payload["job_protocol"]["ready"])
        self.assertEqual(payload["job_protocol"]["result_retention_seconds"]["completed"], 900)
        self.assertEqual(payload["job_protocol"]["tombstone_retention_seconds"], 7200)
        self.assertEqual(
            set(payload["job_worker"]),
            {"configured", "active", "age_seconds", "status"},
        )
        self.assertFalse(payload["job_worker"]["configured"])
        self.assertEqual(
            set(payload["job_housekeeping"]),
            {
                "configured",
                "active",
                "last_success_age_seconds",
                "last_completed_cycle",
                "last_scanned",
                "last_removed",
                "backlog",
                "status",
            },
        )
        self.assertFalse(payload["job_housekeeping"]["configured"])

    def test_health_endpoint_forbids_non_admin_client(self):
        response = self.client.get("/health/upstreams", headers=self.base_headers)
        self.assert_error(response, 403, "http_error", "Forbidden: insufficient scope.")

    def test_create_job_returns_202_and_completed_result(self):
        with patch(
            "services.job_worker.execute_job_extraction",
            fake_extract_payload_from_uploads,
        ):
            response = self.create_job(headers={"X-API-Key": "test-secret", "X-Request-ID": "job-req-1"})
            self.assertEqual(response.status_code, 202)
            payload = response.json()
            self.assertEqual(payload["status"], "queued")
            self.assertEqual(payload["request_id"], "job-req-1")
            terminal_payload = self.wait_for_job(payload["job_id"])
            self.assertEqual(terminal_payload["status"], "completed")
            self.assertIn("result", terminal_payload)
            self.assertIn("entities", terminal_payload["result"])
            self.assertEqual(terminal_payload["request_id"], "job-req-1")

    def test_create_job_requires_strict_caller_uuid_and_intent_digest_headers(self):
        missing = self.client.post(
            "/v2/jobs",
            headers=self.base_headers,
            files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )
        self.assert_error(
            missing,
            400,
            "invalid_job_identity",
            "A canonical job UUID and upload intent digest are required.",
        )

        headers = make_job_contract_headers(
            correlation_id="strict-contract",
            filename="test.txt",
            raw=b"abc",
            content_type="text/plain",
        )
        headers["X-Job-ID"] = headers["X-Job-ID"].upper()
        noncanonical = self.client.post(
            "/v2/jobs",
            headers=headers,
            files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )
        self.assert_error(
            noncanonical,
            400,
            "invalid_job_identity",
            "A canonical job UUID and upload intent digest are required.",
        )
        self.assertNotIn(headers["X-Job-ID"], noncanonical.text)

        private_canary = "PRIVATE-CUSTOMER-CANARY"
        malformed = self.client.post(
            "/v2/jobs",
            headers={
                **self.base_headers,
                "X-Job-ID": private_canary,
                "X-Upload-Intent-Digest": private_canary,
            },
            files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )
        self.assert_error(
            malformed,
            400,
            "invalid_job_identity",
            "A canonical job UUID and upload intent digest are required.",
        )
        self.assertNotIn(private_canary, malformed.text)

    def test_create_job_returns_caller_uuid_and_rejects_conflicting_digest(self):
        headers = make_job_contract_headers(
            correlation_id="caller-owned-job",
            filename="test.txt",
            raw=b"abc",
            content_type="text/plain",
        )
        with patch("services.job_handlers.JOB_WORKER_MODE", "external"):
            accepted = self.client.post(
                "/v2/jobs",
                headers=headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
            self.assertEqual(accepted.status_code, 202)
            self.assertEqual(accepted.json()["job_id"], headers["X-Job-ID"])
            self.assertEqual(accepted.json()["protocol_version"], "v2")

            conflicting_headers = dict(headers)
            conflicting_headers["X-Upload-Intent-Digest"] = "cd" * 32
            conflict = self.client.post(
                "/v2/jobs",
                headers=conflicting_headers,
                files={"files": ("test.txt", io.BytesIO(b"different"), "text/plain")},
            )
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["error"]["code"], "idempotency_conflict")

    def test_legacy_create_never_replays_or_reprocesses_v2_request_identity(self):
        headers = make_job_contract_headers(
            correlation_id="cross-version-request",
            filename="test.txt",
            raw=b"abc",
            content_type="text/plain",
        )
        legacy_headers = {
            "X-API-Key": headers["X-API-Key"],
            "X-Request-ID": headers["X-Request-ID"],
        }
        with patch("services.job_handlers.JOB_WORKER_MODE", "external"):
            accepted = self.client.post(
                "/v2/jobs",
                headers=headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
            self.assertEqual(accepted.status_code, 202)
            job_id = accepted.json()["job_id"]
            live_before = self.client.get(f"/v2/jobs/{job_id}", headers=self.base_headers)

            live_conflict = self.create_job(headers=legacy_headers)
            self.assertEqual(live_conflict.status_code, 409)
            self.assertEqual(
                live_conflict.json(),
                {
                    "error": {
                        "code": "idempotency_conflict",
                        "message": (
                            "The request identity is already bound to an "
                            "incompatible job protocol."
                        ),
                        "request_id": headers["X-Request-ID"],
                        "retryable": False,
                    }
                },
            )
            self.assertEqual(
                self.client.get(f"/v2/jobs/{job_id}", headers=self.base_headers).json(),
                live_before.json(),
            )

            job = main._job_service_module.get_job(job_id)
            self.assertIsNotNone(job)
            main._job_service_module.update_job(
                job,
                status="completed",
                result=asyncio.run(fake_extract_payload_from_uploads([])),
            )
            terminal_before = self.client.get(
                f"/v2/jobs/{job_id}", headers=self.base_headers
            )
            terminal_conflict = self.create_job(
                headers=legacy_headers,
                params={"force_reprocess": "true"},
            )

        self.assertEqual(terminal_conflict.status_code, 409)
        self.assertEqual(terminal_conflict.json(), live_conflict.json())
        self.assertEqual(
            self.client.get(f"/v2/jobs/{job_id}", headers=self.base_headers).json(),
            terminal_before.json(),
        )
        self.assertNotIn(job_id, terminal_conflict.text)

    def test_create_job_replay_ignores_rotated_correlation_but_request_index_stays_unique(self):
        headers = make_job_contract_headers(
            correlation_id="correlation-original",
            filename="test.txt",
            raw=b"abc",
            content_type="text/plain",
        )
        with patch("services.job_handlers.JOB_WORKER_MODE", "external"):
            accepted = self.client.post(
                "/v2/jobs",
                headers=headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
            self.assertEqual(accepted.status_code, 202)

            mismatched_body = self.client.post(
                "/v2/jobs",
                headers=headers,
                files={"files": ("test.txt", io.BytesIO(b"different"), "text/plain")},
            )
            self.assertEqual(mismatched_body.status_code, 409)
            self.assertEqual(
                mismatched_body.json()["error"]["code"],
                "idempotency_conflict",
            )
            self.assertNotIn("different", mismatched_body.text)

            replay_headers = dict(headers)
            replay_headers["X-Request-ID"] = "correlation-retry"
            replay = self.client.post(
                "/v2/jobs",
                headers=replay_headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
            self.assertEqual(replay.status_code, 200)
            self.assertEqual(replay.json()["job_id"], accepted.json()["job_id"])
            self.assertEqual(replay.json()["request_id"], "correlation-original")

            second_job_headers = make_job_contract_headers(
                correlation_id="correlation-second-job",
                filename="test.txt",
                raw=b"abc",
                content_type="text/plain",
            )
            second_job = self.client.post(
                "/v2/jobs",
                headers=second_job_headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
            self.assertEqual(second_job.status_code, 202)

            cross_index_headers = dict(headers)
            cross_index_headers["X-Request-ID"] = "correlation-second-job"
            cross_index_conflict = self.client.post(
                "/v2/jobs",
                headers=cross_index_headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
            self.assertEqual(cross_index_conflict.status_code, 409)
            self.assertEqual(
                cross_index_conflict.json()["error"]["code"],
                "idempotency_conflict",
            )

            conflicting_headers = dict(headers)
            conflicting_headers["X-Job-ID"] = "22222222-2222-4222-8222-222222222222"
            conflict = self.client.post(
                "/v2/jobs",
                headers=conflicting_headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )

        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["error"]["code"], "idempotency_conflict")

    def test_create_job_accepts_chart_documents_for_async_processing(self):
        response = self.create_job(files={"files": ("IMFARR.png", io.BytesIO(make_png_bytes()), "image/png")})
        self.assertEqual(response.status_code, 202)
        payload = response.json()
        self.assertEqual(payload["status"], "queued")

    def test_create_job_reuses_existing_job_for_same_request_id(self):
        headers = {"X-API-Key": "test-secret", "X-Request-ID": "job-req-idempotent"}
        with patch.object(main, "extract_payload_from_uploads", fake_extract_payload_from_uploads):
            with patch("services.job_worker.execute_job_extraction", fake_extract_payload_from_uploads):
                first_response = self.create_job(headers=headers)
                self.assertEqual(first_response.status_code, 202)
                first_payload = first_response.json()
                first_terminal = self.wait_for_job(first_payload["job_id"], headers=headers, timeout_seconds=2.0)
                self.assertEqual(first_terminal["status"], "completed")
                second_response = self.create_job(headers=headers)
                self.assertEqual(second_response.status_code, 200)
                second_payload = second_response.json()
                self.assertEqual(second_payload["job_id"], first_payload["job_id"])
                self.assertEqual(
                    second_payload["result"]["result_version"],
                    main._job_service_module.CURRENT_RESULT_VERSION,
                )

    def test_create_job_denies_reuse_when_result_version_changes(self):
        headers = {"X-API-Key": "test-secret", "X-Request-ID": "job-req-versioned"}
        version_kwargs_v1 = {
            "CURRENT_RESULT_VERSION": "test-version-v1",
            "CURRENT_EXTRACTOR_VERSION": "test-version-v1",
            "CURRENT_RESPONSE_SCHEMA_VERSION": "test-version-v1",
            "CURRENT_PIPELINE_VERSION": "test-version-v1",
            "CURRENT_POSTPROCESS_VERSION": "test-version-v1",
        }
        version_kwargs_v2 = {
            "CURRENT_RESULT_VERSION": "test-version-v2",
            "CURRENT_EXTRACTOR_VERSION": "test-version-v2",
            "CURRENT_RESPONSE_SCHEMA_VERSION": "test-version-v2",
            "CURRENT_PIPELINE_VERSION": "test-version-v2",
            "CURRENT_POSTPROCESS_VERSION": "test-version-v2",
        }
        with patch.object(main, "extract_payload_from_uploads", fake_extract_payload_from_uploads):
            with patch("services.job_worker.execute_job_extraction", fake_extract_payload_from_uploads):
                with patch.multiple(main._job_service_module, **version_kwargs_v1):
                    first_response = self.create_job(headers=headers)
                    self.assertEqual(first_response.status_code, 202)
                    first_payload = first_response.json()
                    first_terminal = self.wait_for_job(first_payload["job_id"], headers=headers, timeout_seconds=2.0)
                    self.assertEqual(first_terminal["result"]["result_version"], "test-version-v1")
                with patch.multiple(main._job_service_module, **version_kwargs_v2):
                    second_response = self.create_job(headers=headers)
                    self.assertEqual(second_response.status_code, 202)
                    second_payload = second_response.json()
                    self.assertNotEqual(second_payload["job_id"], first_payload["job_id"])
                    second_terminal = self.wait_for_job(second_payload["job_id"], headers=headers, timeout_seconds=2.0)
                    self.assertEqual(second_terminal["result"]["result_version"], "test-version-v2")

    def test_create_job_force_reprocess_bypasses_compatible_reuse(self):
        headers = {"X-API-Key": "test-secret", "X-Request-ID": "job-req-force"}
        with patch.object(main, "extract_payload_from_uploads", fake_extract_payload_from_uploads):
            with patch("services.job_worker.execute_job_extraction", fake_extract_payload_from_uploads):
                first_response = self.create_job(headers=headers)
                self.assertEqual(first_response.status_code, 202)
                first_payload = first_response.json()
                self.wait_for_job(first_payload["job_id"], headers=headers, timeout_seconds=2.0)

                second_response = self.create_job(headers=headers, params={"force_reprocess": "true"})
                self.assertEqual(second_response.status_code, 202)
                second_payload = second_response.json()
                self.assertNotEqual(second_payload["job_id"], first_payload["job_id"])
                self.wait_for_job(second_payload["job_id"], headers=headers, timeout_seconds=2.0)

    def test_create_job_external_mode_stays_queued_without_embedded_worker(self):
        headers = {"X-API-Key": "test-secret", "X-Request-ID": "job-req-external"}
        with patch("services.job_handlers.JOB_WORKER_MODE", "external"):
            with patch("services.job_handlers.ensure_job_worker_started") as worker_start:
                response = self.create_job(headers=headers)

        self.assertEqual(response.status_code, 202)
        payload = response.json()
        self.assertEqual(payload["status"], "queued")
        worker_start.assert_not_called()

    def test_ensure_job_worker_started_skips_external_mode(self):
        import services.job_worker as job_worker

        with patch.object(job_worker, "JOB_WORKER_MODE", "external"):
            with patch.object(job_worker, "start_job_worker") as start_worker:
                job_worker.ensure_job_worker_started()

        start_worker.assert_not_called()

    def test_get_job_returns_404_for_unknown_job(self):
        response = self.client.get("/jobs/does-not-exist", headers=self.base_headers)
        self.assertEqual(response.status_code, 404)

    def test_job_failure_persists_failed_status(self):
        async def boom(_file_payloads, **_execution_options):
            raise RuntimeError("worker exploded; Document number X1234567; P<AUTSECRET<<<<<<<<")

        with patch("services.job_worker.execute_job_extraction", boom):
            response = self.create_job(headers={"X-API-Key": "test-secret", "X-Request-ID": "job-req-failed"})
            terminal_payload = self.wait_for_job(response.json()["job_id"])

        self.assertEqual(response.status_code, 202)
        self.assertEqual(terminal_payload["status"], "failed")
        self.assertEqual(terminal_payload["last_error"]["type"], "processing_failure")
        self.assertEqual(terminal_payload["last_error"]["message"], "Document processing failed.")
        self.assertNotIn("details", terminal_payload["last_error"])
        self.assertNotIn("worker exploded", json.dumps(terminal_payload["last_error"]))
        self.assertNotIn("X1234567", json.dumps(terminal_payload["last_error"]))

    def test_job_timeout_persists_timed_out_status(self):
        async def very_slow(_file_payloads, **_execution_options):
            raise asyncio.TimeoutError()

        with patch("services.job_worker.execute_job_extraction", very_slow):
            response = self.create_job(headers={"X-API-Key": "test-secret", "X-Request-ID": "job-req-timeout"})
            self.assertEqual(response.status_code, 202)
            terminal_payload = self.wait_for_job(response.json()["job_id"])

        self.assertEqual(terminal_payload["status"], "timed_out")
        self.assertEqual(terminal_payload["last_error"]["type"], "timeout")

    def test_job_http_timeout_persists_timed_out_status(self):
        async def upstream_timeout(_file_payloads, **_execution_options):
            raise main.HTTPException(status_code=504, detail="Upstream timed out.")

        with patch("services.job_worker.execute_job_extraction", upstream_timeout):
            response = self.create_job(headers={"X-API-Key": "test-secret", "X-Request-ID": "job-req-http-timeout"})
            terminal_payload = self.wait_for_job(response.json()["job_id"])

        self.assertEqual(response.status_code, 202)
        self.assertEqual(terminal_payload["status"], "timed_out")
        self.assertEqual(terminal_payload["last_error"]["type"], "upstream_timeout")

    def test_multimodal_payload_guardrail_returns_413(self):
        large_encoded = "A" * (1024 * 8)
        for patcher in reversed(self.default_patches):
            patcher.stop()
        plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=[],
            relevant_segments=[],
            visual_pages=[sample_visual_page(data_url=f"data:image/png;base64,{large_encoded}")],
        )
        with patch.object(main, "route_uploaded_file", return_value=plan):
            with patch.object(main, "OPENAI_MAX_BASE64_BYTES", 16):
                response = self.upload(files={"files": ("test.png", io.BytesIO(make_png_bytes()), "image/png")})
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 413)
        payload = response.json()
        self.assertEqual(payload["error"]["code"], "payload_too_large")

    def test_build_visual_page_from_image_compresses_large_images_below_guardrail(self):
        raw = make_noisy_png_bytes()
        with patch.object(main, "OPENAI_MAX_BASE64_BYTES", 250_000):
            page = main.build_visual_page_from_image(raw, "large.png")
        payload_bytes = main.extract_base64_bytes_from_data_url(page.data_url)
        self.assertLessEqual(payload_bytes, 250_000)
        self.assertIn(page.mime_type, {"image/png", "image/jpeg"})

    def test_debug_pipeline_is_disabled_by_default(self):
        response = self.client.post(
            "/debug/pipeline?stage=ingestion",
            headers=self.base_headers,
            files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )
        self.assertEqual(response.status_code, 404)

    def test_debug_pipeline_ingestion_stage_returns_summary_when_enabled(self):
        with patch.object(main, "DEBUG_ENDPOINTS_ENABLED", True):
            response = self.client.post(
                "/debug/pipeline?stage=ingestion",
                headers=self.debug_headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["stage"], "ingestion")
        self.assertIn("pipeline", payload)

    def test_debug_pipeline_requires_debug_scope(self):
        with patch.object(main, "DEBUG_ENDPOINTS_ENABLED", True):
            response = self.client.post(
                "/debug/pipeline?stage=ingestion",
                headers=self.base_headers,
                files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
            )
        self.assert_error(response, 403, "http_error", "Forbidden: insufficient scope.")

    def test_debug_pipeline_requires_debug_token_when_configured(self):
        with patch.object(main, "DEBUG_ENDPOINTS_ENABLED", True):
            with patch.object(main, "DEBUG_ENDPOINTS_TOKEN", "operator-token"):
                response = self.client.post(
                    "/debug/pipeline?stage=ingestion",
                    headers=self.debug_headers,
                    files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
                )
        self.assert_error(response, 403, "http_error", "Invalid or missing debug token.")

    def test_disabled_credential_is_rejected(self):
        response = self.upload(headers=self.disabled_headers)
        self.assert_error(response, 403, "http_error", "Credential disabled.")

    def test_legacy_shared_key_is_transitional_and_opt_in(self):
        os.environ["AUTH_LEGACY_SHARED_KEY_ENABLED"] = "true"
        os.environ["KYCLARITY_API_KEY"] = "legacy-secret"
        main.reset_auth_runtime_state()
        response = self.upload(headers={"X-API-Key": "legacy-secret"})
        self.assertEqual(response.status_code, 200)

    def test_production_like_runtime_requires_scoped_credentials(self):
        os.environ["ENV"] = "production"
        os.environ.pop("KYCLARITY_SERVICE_CREDENTIALS_JSON", None)
        main.reset_auth_runtime_state()

        with self.assertRaisesRegex(RuntimeError, "require scoped credentials"):
            validate_auth_configuration()

    def test_legacy_shared_key_is_rejected_by_default_in_production_like_runtime(self):
        os.environ["ENV"] = "production"
        main.reset_auth_runtime_state()

        response = self.upload(headers={"X-API-Key": "legacy-secret"})
        self.assert_error(response, 401, "unauthorized", "Invalid or missing credential.")

    def test_production_like_runtime_rejects_legacy_mode_enablement(self):
        os.environ["ENV"] = "production"
        os.environ["AUTH_LEGACY_SHARED_KEY_ENABLED"] = "true"
        os.environ["KYCLARITY_API_KEY"] = "legacy-secret"
        main.reset_auth_runtime_state()

        with self.assertRaisesRegex(RuntimeError, "disabled in production-like environments"):
            validate_auth_configuration()

    def test_production_like_runtime_allows_explicit_legacy_break_glass_only_when_flagged(self):
        os.environ["ENV"] = "production"
        os.environ["AUTH_LEGACY_SHARED_KEY_ENABLED"] = "true"
        os.environ["AUTH_ALLOW_LEGACY_IN_PRODUCTION"] = "true"
        os.environ["KYCLARITY_API_KEY"] = "legacy-secret"
        main.reset_auth_runtime_state()

        validate_auth_configuration()
        response = self.upload(headers={"X-API-Key": "legacy-secret"})
        self.assertEqual(response.status_code, 200)

    def test_auth_observability_tracks_scoped_usage(self):
        scoped = self.upload(headers=self.base_headers)
        self.assertEqual(scoped.status_code, 200)
        snapshot = get_auth_observability_snapshot()
        self.assertIn("scoped_api_key.ok", snapshot["counters"])
        self.assertFalse(snapshot["legacy_enabled"])

    def test_auth_observability_tracks_legacy_usage_when_explicitly_enabled(self):
        os.environ["AUTH_LEGACY_SHARED_KEY_ENABLED"] = "true"
        os.environ["KYCLARITY_API_KEY"] = "legacy-secret"
        main.reset_auth_runtime_state()
        legacy = self.upload(headers={"X-API-Key": "legacy-secret"})
        self.assertEqual(legacy.status_code, 200)

        snapshot = get_auth_observability_snapshot()
        self.assertIn("legacy_shared_key.ok", snapshot["counters"])
        self.assertTrue(snapshot["legacy_enabled"])

    def test_rate_limiting_is_enforced_per_client(self):
        first = self.upload(headers=self.limited_headers)
        second = self.upload(headers=self.limited_headers)
        self.assertEqual(first.status_code, 200)
        self.assert_error(second, 429, "rate_limited", "Rate limit exceeded.")

    def test_jobs_are_isolated_per_client(self):
        with patch(
            "services.job_worker.execute_job_extraction",
            fake_extract_payload_from_uploads,
        ):
            response = self.create_job(headers={"X-API-Key": "test-secret", "X-Request-ID": "job-req-owned"})
            self.assertEqual(response.status_code, 202)
            job_id = response.json()["job_id"]
            terminal_payload = self.wait_for_job(job_id)
            self.assertEqual(terminal_payload["status"], "completed")
        forbidden = self.client.get(f"/jobs/{job_id}", headers=self.partner_headers)
        self.assert_error(forbidden, 403, "http_error", "Forbidden: cannot access another client's job.")

    def test_auth_logs_do_not_expose_secret_values(self):
        with patch.object(main.logger, "log") as log_mock:
            response = self.upload(headers={"X-API-Key": "super-secret-token"})
        self.assertEqual(response.status_code, 401)
        rendered = " ".join(str(arg) for call in log_mock.call_args_list for arg in (*call.args, *call.kwargs.values()))
        self.assertNotIn("super-secret-token", rendered)

    def test_extract_payload_separates_mixed_identity_and_corporate_plans(self):
        mixed_plan = main.FileIngestionPlan(
            pipeline="text",
            segments=[
                main.DocumentSegment(
                    source_file="mixed.txt",
                    page=1,
                    text="Firma: Example Holding GmbH\nGesellschafter: Dana Example 100%",
                ),
                main.DocumentSegment(
                    source_file="mixed.txt",
                    page=2,
                    text="Passport No P1234567\nP<AUTEXAMPLE<<DANA<<<<<<<<<<<<<<<<<<<<",
                ),
                main.DocumentSegment(
                    source_file="mixed.txt",
                    page=3,
                    text="Appendix cover sheet without relevant ownership or identity markers",
                ),
            ],
            relevant_segments=[],
            visual_pages=[],
            document_class="generic_unstructured_document",
            decision_trace=["synthetic mixed document"],
        )
        calls: list[tuple[str | None, str]] = []

        async def fake_class_aware_call(segments, _visual_pages=None, *, document_class=None):
            text = "\n".join(segment.text for segment in segments)
            calls.append((document_class, text))
            self.assertFalse(
                document_class == "corporate_support_document" and "Passport No" in text,
                "passport content must not enter corporate extraction",
            )
            if document_class == "corporate_support_document":
                return main.ChunkExtractionResult(
                    entities=[
                        sample_entity(
                            entity_id="corp-1",
                            name="Example Holding GmbH",
                            canonical_name="example holding gmbh",
                            evidence_text="Example Holding GmbH",
                        )
                    ],
                    relationships=[],
                    ambiguities=[],
                )
            return main.ChunkExtractionResult(entities=[], relationships=[], ambiguities=["ignored_other"])

        file_payload = main.UploadedFilePayload(filename="mixed.txt", content_type="text/plain", raw=b"mixed")
        with patch.dict(
            main.extract_payload_from_uploads.__globals__,
            {
                "route_uploaded_file": lambda *_args, **_kwargs: mixed_plan,
                "process_single_document_call": fake_class_aware_call,
            },
        ):
                payload = asyncio.run(main.extract_payload_from_uploads([file_payload]))

        self.assertEqual(payload["document_result_type"], "mixed")
        self.assertIn("corporate_result", payload)
        self.assertIn("identity_result", payload)
        self.assertIsNotNone(payload["corporate_result"])
        self.assertIsNotNone(payload["identity_result"])
        self.assertEqual(payload["routing"]["pages_by_class"]["corporate"], 1)
        self.assertEqual(payload["routing"]["pages_by_class"]["identity"], 1)
        self.assertEqual(payload["routing"]["pages_by_class"]["other"], 1)
        self.assertEqual(payload["identity_result"]["documents"][0]["document_number"], "P1234567")
        self.assertTrue(any(document_class == "corporate_support_document" for document_class, _ in calls))

    def test_extract_payload_identity_only_uses_identity_schema(self):
        identity_plan = main.FileIngestionPlan(
            pipeline="text",
            segments=[
                main.DocumentSegment(
                    source_file="passport.txt",
                    page=1,
                    text="Passport No P1234567\nP<AUTEXAMPLE<<DANA<<<<<<<<<<<<<<<<<<<<",
                )
            ],
            relevant_segments=[],
            visual_pages=[],
            document_class="identity_document",
            decision_trace=["synthetic identity document"],
        )
        file_payload = main.UploadedFilePayload(filename="passport.txt", content_type="text/plain", raw=b"identity")
        with patch.dict(
            main.extract_payload_from_uploads.__globals__,
            {"route_uploaded_file": lambda *_args, **_kwargs: identity_plan},
        ):
            payload = asyncio.run(main.extract_payload_from_uploads([file_payload]))

        self.assertEqual(payload["document_result_type"], "identity")
        self.assertIn("identity_result", payload)
        self.assertNotIn("entities", payload)
        self.assertIn("graph", payload)
        self.assertIn("graph", payload["identity_result"])
        self.assertIsNone(payload["graph"]["target_entity_id"])
        self.assertEqual(payload["graph"]["target_resolution_status"], "unresolved")
        self.assertEqual(len(payload["identity_result"]["holders"]), 1)
        self.assertIsNone(payload["identity_result"]["documents"][0].get("evidence_text"))
        self.assertEqual(payload["identity_result"]["documents"][0]["document_number"], "P1234567")

    def test_extract_payload_identity_vision_only_uses_identity_schema(self):
        identity_plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=[],
            relevant_segments=[],
            visual_pages=[sample_visual_page(source_file="Reisepass EK.pdf", page=1)],
            document_class="identity_document",
            decision_trace=["identity document terminology detected in filename"],
        )
        file_payload = main.UploadedFilePayload(filename="Reisepass EK.pdf", content_type="application/pdf", raw=b"identity")
        llm_result = main.ChunkExtractionResult.model_validate(
            {
                "entities": [
                    {
                        "entity_id": "person-1",
                        "entity_type": "person",
                        "name": "KAUSEL EMANUEL",
                        "canonical_name": "kausel emanuel",
                        "jurisdiction": "AT",
                        "registration_number": None,
                        "address": None,
                        "source_file": "Reisepass EK.pdf",
                        "page": 1,
                        "evidence_text": "KAUSEL EMANUEL",
                        "confidence": "high",
                    },
                    {
                        "entity_id": "document-1",
                        "entity_type": "document",
                        "name": "Pass-Nr/Passport No. U 6825315",
                        "canonical_name": "pass-nr/passport no. u 6825315",
                        "jurisdiction": "AT",
                        "registration_number": "U 6825315",
                        "address": None,
                        "source_file": "Reisepass EK.pdf",
                        "page": 1,
                        "evidence_text": "Pass-Nr/Passport No. U 6825315",
                        "confidence": "high",
                    },
                ],
                "relationships": [],
                "ambiguities": [],
            }
        )
        with patch.dict(
            main.extract_payload_from_uploads.__globals__,
            {"route_uploaded_file": lambda *_args, **_kwargs: identity_plan},
        ):
            with patch.object(main, "process_single_document_call", AsyncMock(return_value=llm_result)):
                payload = asyncio.run(main.extract_payload_from_uploads([file_payload]))

        self.assertEqual(payload["document_result_type"], "identity")
        self.assertIn("identity_result", payload)
        self.assertNotIn("other_result", payload)
        self.assertEqual(payload["graph"]["target_resolution_status"], "unresolved")
        self.assertEqual(payload["identity_result"]["holders"][0]["name"], "KAUSEL EMANUEL")

    def test_extract_payload_identity_only_uses_identity_quality_as_top_level_quality(self):
        identity_plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=[],
            relevant_segments=[],
            visual_pages=[sample_visual_page(source_file="Reisepass EK.pdf", page=1)],
            document_class="identity_document",
            decision_trace=["identity document terminology detected in filename"],
        )
        file_payload = main.UploadedFilePayload(filename="Reisepass EK.pdf", content_type="application/pdf", raw=b"identity")
        llm_result = main.ChunkExtractionResult.model_validate(
            {
                "entities": [
                    {
                        "entity_id": "person-1",
                        "entity_type": "person",
                        "name": "EMANUEL ESSLEEIESESSELSEE KAUSEL",
                        "canonical_name": "emanuel essleeiesesselsee kausel",
                        "jurisdiction": "AUT",
                        "registration_number": None,
                        "address": None,
                        "source_file": "Reisepass EK.pdf",
                        "page": 1,
                        "evidence_text": "P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<",
                        "confidence": "high",
                    },
                    {
                        "entity_id": "document-1",
                        "entity_type": "document",
                        "name": "Austrian Passport U6825315, exp. 30.06.2032",
                        "canonical_name": "austrian passport u6825315 exp 30 06 2032",
                        "jurisdiction": "AUT",
                        "registration_number": "U6825315",
                        "address": None,
                        "source_file": "Reisepass EK.pdf",
                        "page": 1,
                        "evidence_text": "Pass-Nr/Passport No. U 6825315",
                        "confidence": "high",
                    },
                ],
                "relationships": [],
                "ambiguities": [],
            }
        )
        with patch.dict(
            main.extract_payload_from_uploads.__globals__,
            {"route_uploaded_file": lambda *_args, **_kwargs: identity_plan},
        ):
            with patch.object(main, "process_single_document_call", AsyncMock(return_value=llm_result)):
                payload = asyncio.run(main.extract_payload_from_uploads([file_payload]))

        self.assertEqual(payload["document_result_type"], "identity")
        self.assertEqual(payload["identity_result"]["confidence"], "low")
        self.assertEqual(payload["confidence"], "low")
        self.assertEqual(payload["evidence_strength"], "weak")
        self.assertEqual(payload["evidence_coverage"], "partial")
        self.assertIn("identity_holder_name:ocr_suspected", payload["ambiguity_flags"])

    def test_split_plan_for_operational_classes_isolates_unclassified_pages(self):
        plan = main.FileIngestionPlan(
            pipeline="text",
            segments=[
                main.DocumentSegment(source_file="mixed.txt", page=1, text="Firma: Example GmbH\nStammkapital EUR 35.000"),
                main.DocumentSegment(source_file="mixed.txt", page=2, text="Passport No P1234567"),
                main.DocumentSegment(source_file="mixed.txt", page=3, text="Appendix cover sheet"),
            ],
            relevant_segments=[],
            visual_pages=[],
            document_class="generic_unstructured_document",
        )
        split_plans = main.split_plan_for_operational_classes(plan)
        classes = {split_plan.document_class for split_plan in split_plans}
        self.assertIn("corporate_support_document", classes)
        self.assertIn("identity_document", classes)
        self.assertIn("generic_unstructured_document", classes)
        corporate_plan = next(split_plan for split_plan in split_plans if split_plan.document_class == "corporate_support_document")
        self.assertEqual({segment.page for segment in corporate_plan.segments}, {1})

    def test_debug_pipeline_blocks_identity_extraction_stages_when_split_detected(self):
        mixed_plan = main.FileIngestionPlan(
            pipeline="text",
            segments=[
                main.DocumentSegment(source_file="mixed.txt", page=1, text="Firma: Example GmbH\nGesellschafter Dana Example 100%"),
                main.DocumentSegment(source_file="mixed.txt", page=2, text="Passport No P1234567"),
            ],
            relevant_segments=[],
            visual_pages=[],
            document_class="generic_unstructured_document",
        )
        with patch.object(main, "DEBUG_ENDPOINTS_ENABLED", True):
            with patch.object(main, "route_uploaded_file", return_value=mixed_plan):
                response = self.client.post(
                    "/debug/pipeline?stage=llm_extraction",
                    headers=self.debug_headers,
                    files={"files": ("mixed.txt", io.BytesIO(b"abc"), "text/plain")},
                )
        self.assert_error(response, 403, "http_error", "Identity-document debug extraction stages are disabled.")

    def test_purge_expired_jobs_removes_terminal_jobs(self):
        old_timestamp = datetime.fromtimestamp(time.time() - 3600, timezone.utc).isoformat()
        job = main.ExtractionJob(
            job_id="job-1",
            client_id="extract-client",
            request_id="req-1",
            status="completed",
            created_at=old_timestamp,
            updated_at=old_timestamp,
            completed_at=old_timestamp,
            files=["a.pdf"],
            result={"entities": []},
        )
        main.extraction_jobs["job-1"] = job
        main.request_id_job_index[("extract-client", "req-1")] = "job-1"
        with patch.object(main, "JOB_RETENTION_COMPLETED_SECONDS", 1):
            main.purge_expired_jobs()
        self.assertNotIn("job-1", main.extraction_jobs)
        self.assertNotIn(("extract-client", "req-1"), main.request_id_job_index)

    def test_build_error_response_redacts_sensitive_details(self):
        with patch.object(main, "PUBLIC_ERROR_INCLUDE_DETAILS", False):
            response = main.build_error_response(
                502,
                "upstream_error",
                "Upstream failure.",
                "req-1",
                extra_error_fields={"details": "Authorization: Bearer secret-token Alice Example 30.06.1997 EUR 12.000"},
            )
        payload = response.body.decode("utf-8")
        self.assertNotIn("secret-token", payload)
        self.assertNotIn("Alice", payload)
        self.assertNotIn("12.000", payload)

    def test_call_openai_structured_sets_store_false(self):
        response = make_openai_response('{"entities":[],"relationships":[],"ambiguities":[]}')
        with patch.object(main.client.responses, "create", return_value=response) as create_mock:
            main.call_openai_structured(
                instructions="Extract",
                input_payload="hello",
                schema_model=ChunkExtractionResult,
                schema_name="chunk_extraction_result",
                step="llm_single",
            )
        self.assertIn("store", create_mock.call_args.kwargs)
        self.assertFalse(create_mock.call_args.kwargs["store"])

    def test_prompt_caching_is_opt_in(self):
        response = make_openai_response('{"entities":[],"relationships":[],"ambiguities":[]}')
        with patch.object(main, "OPENAI_ENABLE_PROMPT_CACHING", False):
            with patch.object(main.client.responses, "create", return_value=response) as create_mock:
                main.call_openai_structured(
                    instructions="Extract",
                    input_payload="hello",
                    schema_model=ChunkExtractionResult,
                    schema_name="chunk_extraction_result",
                    step="llm_single",
                )
        self.assertNotIn("prompt_cache_key", create_mock.call_args.kwargs)
        self.assertNotIn("prompt_cache_retention", create_mock.call_args.kwargs)

    def test_deduplicates_entities_and_relationships(self):
        duplicate_entities = [
            sample_entity(entity_id="a", name="Acme GmbH", canonical_name="acme gmbh", confidence="medium"),
            sample_entity(entity_id="b", name="ACME  GmbH", canonical_name="acme gmbh", confidence="high"),
        ]
        duplicate_relationships = [
            sample_relationship(relationship_id="rel-1", confidence="medium"),
            sample_relationship(relationship_id="rel-2", confidence="high"),
        ]

        merged_entities = main.merge_entities(duplicate_entities)
        merged_relationships = main.merge_relationships(duplicate_relationships)

        self.assertEqual(len(merged_entities), 1)
        self.assertEqual(merged_entities[0].confidence, "high")
        self.assertEqual(len(merged_relationships), 1)
        self.assertEqual(merged_relationships[0].confidence, "high")

    def test_semantic_entity_dedupe_merges_company_case_and_suffix_variants(self):
        entities = [
            sample_entity(entity_id="a", name="ACME GmbH", canonical_name="acme gmbh"),
            sample_entity(entity_id="b", name="Acme GMBH", canonical_name="acme gmbh", confidence="high"),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 1)

    def test_semantic_entity_dedupe_merges_transliterated_company_name(self):
        entities = [
            sample_entity(entity_id="a", name="Müller Holdings Ltd.", canonical_name="muller holdings ltd"),
            sample_entity(entity_id="b", name="Mueller Holdings Limited", canonical_name="mueller holdings limited"),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 1)

    def test_semantic_entity_dedupe_merges_person_with_middle_initial_difference(self):
        entities = [
            sample_entity(entity_id="a", entity_type="person", name="John A Smith", canonical_name="john a smith"),
            sample_entity(entity_id="b", entity_type="person", name="John Smith", canonical_name="john smith"),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 1)

    def test_semantic_entity_dedupe_keeps_person_suffix_distinction(self):
        entities = [
            sample_entity(entity_id="a", entity_type="person", name="John Smith", canonical_name="john smith"),
            sample_entity(entity_id="b", entity_type="person", name="John Smith Jr", canonical_name="john smith jr"),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 2)

    def test_semantic_entity_dedupe_merges_ocr_person_last_name_variant_with_same_birth_date(self):
        entities = [
            sample_entity(
                entity_id="a",
                entity_type="person",
                name="Casey Exampel",
                canonical_name="casey exampel",
                evidence_text="Casey Exampel, geb. 30.06.1997",
                address=None,
            ),
            sample_entity(
                entity_id="b",
                entity_type="person",
                name="Casey Example",
                canonical_name="casey example",
                evidence_text="Casey Example, geb. 30.06.1997",
                address="Sample Street 1, 1010 Example City",
            ),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].name, "Casey Example")
        self.assertEqual(deduped[0].canonical_name, "casey example")
        self.assertEqual(deduped[0].address, "Sample Street 1, 1010 Example City")

    def test_semantic_entity_dedupe_merges_diacritic_name_variant_with_same_birth_date(self):
        entities = [
            sample_entity(
                entity_id="ascii-name",
                entity_type="person",
                name="Joerg Beispiel",
                canonical_name="joerg beispiel",
                evidence_text="Joerg Beispiel, geb. 03.04.1988",
            ),
            sample_entity(
                entity_id="source-spelling",
                entity_type="person",
                name="Jörg Beispiel",
                canonical_name="joerg beispiel",
                evidence_text="Jörg Beispiel, geb. 03.04.1988",
            ),
        ]

        deduped = main.deduplicate_entities(entities)

        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].name, "Jörg Beispiel")

    def test_semantic_entity_dedupe_blocks_conflicting_registration_numbers(self):
        entities = [
            sample_entity(entity_id="a", registration_number="FN-1"),
            sample_entity(entity_id="b", registration_number="FN-2", name="ACME GMBH"),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 2)

    def test_entity_merge_keeps_conflicting_registered_addresses_separate(self):
        entities = [
            sample_entity(
                entity_id="address-a",
                registration_number="FN 123456 a",
                registered_seat="Vienna",
                registered_address="First Synthetic Street 1, Vienna",
            ),
            sample_entity(
                entity_id="address-b",
                registration_number="FN 123456 a",
                registered_seat="Graz",
                registered_address="Second Synthetic Street 2, Graz",
            ),
        ]

        deduped = main.deduplicate_entities(entities)
        merged = main.merge_entities(deduped)

        self.assertEqual(len(merged), 2)

    def test_entity_merge_keeps_same_name_companies_with_conflicting_registration_numbers(self):
        entities = [
            sample_entity(entity_id="company-a", registration_number="FN 111111 a"),
            sample_entity(entity_id="company-b", registration_number="FN 222222 b"),
        ]

        deduped = main.deduplicate_entities(entities)

        self.assertEqual(len(deduped), 2)
        self.assertEqual(len(main.merge_entities(deduped)), 2)
        self.assertEqual(len(main.merge_entities(entities)), 2)

    def test_entity_merge_treats_registration_format_variants_as_the_same_identifier(self):
        entities = [
            sample_entity(entity_id="company-a", registration_number="FN 111111 a"),
            sample_entity(entity_id="company-b", registration_number="fn111111A"),
        ]

        deduped = main.deduplicate_entities(entities)

        self.assertEqual(len(deduped), 1)
        self.assertEqual(len(main.merge_entities(entities)), 1)

    def test_entity_dedupe_keeps_same_name_people_with_conflicting_birth_dates(self):
        entities = [
            sample_entity(
                entity_id="person-a",
                entity_type="person",
                name="Alex Example",
                canonical_name="alex example",
                evidence_text="Alex Example, geb. 01.01.1980",
            ),
            sample_entity(
                entity_id="person-b",
                entity_type="person",
                name="Alex Example",
                canonical_name="alex example",
                evidence_text="Alex Example, geb. 02.02.1990",
            ),
        ]

        deduped = main.deduplicate_entities(entities)

        self.assertEqual(len(deduped), 2)
        self.assertEqual(len(main.merge_entities(deduped)), 2)
        self.assertEqual(len(main.merge_entities(entities)), 2)

    def test_entity_dedupe_does_not_treat_role_event_dates_as_birth_dates(self):
        entities = [
            sample_entity(
                entity_id="person-a",
                entity_type="person",
                name="Alex Example",
                canonical_name="alex example",
                evidence_text="Alex Example bestellt am 01.01.2020",
            ),
            sample_entity(
                entity_id="person-b",
                entity_type="person",
                name="Alex Example",
                canonical_name="alex example",
                evidence_text="Alex Example vertritt seit 02.02.2021 selbständig",
            ),
        ]

        deduped = main.deduplicate_entities(entities)

        self.assertEqual(len(deduped), 1)
        self.assertEqual(len(main.merge_entities(entities)), 1)

    def test_public_entity_ids_are_unique_and_stable_when_hard_conflicts_remain(self):
        entities = [
            sample_entity(
                entity_id="person-at",
                entity_type="person",
                name="Alex Example",
                canonical_name="alex example",
                jurisdiction="AT",
                evidence_text="Alex Example",
            ),
            sample_entity(
                entity_id="person-us",
                entity_type="person",
                name="Alex Example",
                canonical_name="alex example",
                jurisdiction="US",
                evidence_text="Alex Example",
            ),
        ]

        def public_ids(items):
            result = FinalUBOResult(
                entities=main.merge_entities(main.deduplicate_entities(items)),
                relationships=[],
                ubo_analysis=UBOAnalysis(
                    ubo_list=[],
                    chains=[],
                    notes=[],
                    unresolved_ambiguities=[],
                ),
            )
            return {
                entity["jurisdiction"]: entity["id"]
                for entity in main.build_response_payload(
                    result,
                    public_id_key=b"synthetic-conflict-dossier-key",
                )["entities"]
            }

        forward_ids = public_ids(entities)
        reverse_ids = public_ids(list(reversed(entities)))

        self.assertEqual(len(set(forward_ids.values())), 2)
        self.assertEqual(forward_ids, reverse_ids)

    def test_semantic_entity_dedupe_preserves_best_metadata(self):
        entities = [
            sample_entity(entity_id="a", registration_number=None, confidence="medium", evidence_text="Acme"),
            sample_entity(
                entity_id="b",
                name="ACME GmbH",
                registration_number="FN-123",
                address="Vienna",
                confidence="high",
                evidence_text="Acme GmbH FN-123 Vienna",
            ),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].registration_number, "FN-123")
        self.assertEqual(deduped[0].address, "Vienna")

    def test_semantic_entity_dedupe_keeps_weak_person_match_with_conflicting_metadata(self):
        entities = [
            sample_entity(
                entity_id="a",
                entity_type="person",
                name="John Smith",
                canonical_name="john smith",
                jurisdiction="AT",
                address="Vienna",
            ),
            sample_entity(
                entity_id="b",
                entity_type="person",
                name="John Smith",
                canonical_name="john smith",
                jurisdiction="US",
                address="New York",
            ),
        ]
        deduped = main.deduplicate_entities(entities)
        self.assertEqual(len(deduped), 2)

    def test_semantic_relationship_dedupe_merges_duplicate_relationship(self):
        relationships = [
            sample_relationship(relationship_id="r1", from_entity_name="ACME GmbH", to_entity_name="Müller Holdings Ltd."),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Acme GMBH",
                to_entity_name="Mueller Holdings Limited",
                evidence_text="Alice Example owns 75% of Acme GmbH according to the shareholder register excerpt.",
            ),
        ]
        deduped = main.deduplicate_relationships(relationships)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(
            deduped[0].evidence_text,
            "Alice Example owns 75% of Acme GmbH according to the shareholder register excerpt.",
        )

    def test_semantic_relationship_dedupe_keeps_different_percent(self):
        relationships = [
            sample_relationship(relationship_id="r1", ownership_percent=60.0),
            sample_relationship(relationship_id="r2", ownership_percent=75.0),
        ]
        deduped = main.deduplicate_relationships(relationships)
        self.assertEqual(len(deduped), 2)

    def test_semantic_relationship_dedupe_keeps_different_type(self):
        relationships = [
            sample_relationship(relationship_id="r1", relationship_type="owns"),
            sample_relationship(relationship_id="r2", relationship_type="controls"),
        ]
        deduped = main.deduplicate_relationships(relationships)
        self.assertEqual(len(deduped), 2)

    def test_semantic_relationship_dedupe_preserves_better_provenance(self):
        relationships = [
            sample_relationship(relationship_id="r1", source_file=None, page=None, confidence="medium"),
            sample_relationship(relationship_id="r2", source_file="test.txt", page=2, confidence="high"),
        ]
        deduped = main.deduplicate_relationships(relationships)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].page, 2)

    def test_normalize_ownership_percent_handles_common_formats(self):
        self.assertEqual(main.normalize_ownership_percent("75%"), 75.0)
        self.assertEqual(main.normalize_ownership_percent("12,5 %"), 12.5)
        self.assertEqual(main.normalize_ownership_percent("12.5 percent"), 12.5)
        self.assertEqual(main.normalize_ownership_percent(100), 100.0)
        self.assertIsNone(main.normalize_ownership_percent("150%"))

    def test_normalize_relationship_normalizes_percent_and_endpoints(self):
        relationship = sample_relationship().model_copy(
            update={
                "from_entity_name": " Alice Holdings Ltd. ",
                "to_entity_name": " Beta GmbH ",
                "ownership_percent": "12,5 %",
            }
        )
        normalized = main.normalize_relationship(relationship)
        self.assertEqual(normalized.from_entity_name, "Alice Holdings Ltd.")
        self.assertEqual(normalized.to_entity_name, "Beta GmbH")
        self.assertEqual(normalized.ownership_percent, 12.5)

    def test_merge_relationship_prefers_record_with_ownership_percent(self):
        without_percent = sample_relationship(relationship_id="r1", ownership_percent=None, confidence="high")
        with_percent = sample_relationship(relationship_id="r2", ownership_percent=60.0, confidence="medium")
        merged = main.merge_relationship_pair(without_percent, with_percent)
        self.assertEqual(merged.ownership_percent, 60.0)

    def test_merge_relationship_keeps_evidence_with_percentage(self):
        plain = sample_relationship(
            relationship_id="r1",
            ownership_percent=60.0,
            evidence_text="Alice Holdings Ltd owns Beta GmbH.",
        )
        percent = sample_relationship(
            relationship_id="r2",
            ownership_percent=60.0,
            evidence_text="Alice Holdings Ltd owns 60% of Beta GmbH according to the register.",
        )
        merged = main.merge_relationship_pair(plain, percent)
        self.assertIn("60%", merged.evidence_text)

    def test_semantic_relationship_dedupe_keeps_conflicting_percentages(self):
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Alice Holdings Ltd",
                to_entity_name="Beta GmbH",
                ownership_percent=60.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Alice Holdings Ltd.",
                to_entity_name="Beta GmbH",
                ownership_percent=70.0,
            ),
        ]
        deduped = main.deduplicate_relationships(relationships)
        self.assertEqual(len(deduped), 2)

    def test_ownership_heavy_segment_scores_high(self):
        segment = main.DocumentSegment(
            source_file="register.txt",
            page=1,
            text="Shareholder | Percentage\nAlice Holdings Ltd | 60%\nBob Capital GmbH | 40%",
        )
        self.assertGreater(main.score_segment_relevance(segment), 0)

    def test_split_text_for_chunking_keeps_shareholder_table_grouped(self):
        text = (
            "[source_file=doc.pdf page=1]\n"
            "Shareholder | Percentage\nAlice Holdings Ltd | 60%\nBob Capital GmbH | 40%\n\n"
            "Other section text"
        )
        blocks = main.split_text_for_chunking(text)
        self.assertTrue(any("Alice Holdings Ltd | 60%" in block and "Bob Capital GmbH | 40%" in block for block in blocks))

    def test_pipeline_runs_semantic_dedupe_before_exact_merge(self):
        with patch.object(main, "deduplicate_entities", wraps=main.deduplicate_entities) as entity_dedupe_mock:
            with patch.object(main, "deduplicate_relationships", wraps=main.deduplicate_relationships) as rel_dedupe_mock:
                response = self.upload(headers={"X-API-Key": "test-secret"})
        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(entity_dedupe_mock.call_count, 1)
        self.assertGreaterEqual(rel_dedupe_mock.call_count, 1)

    def test_extract_share_capital_from_german_registry_text(self):
        segments = [main.DocumentSegment(source_file="fb.txt", page=1, text="Stammkapital EUR 35.000,00")]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 35000.0)
        self.assertIn("Stammkapital", evidence)

    def test_parse_money_amount_supports_usd_and_eur_formats(self):
        parsed_usd = main.parse_money_amount("USD 35,000.00")
        parsed_eur = main.parse_money_amount("35.000,00 EUR")
        self.assertEqual(parsed_usd.amount, 35000.0)
        self.assertEqual(parsed_usd.currency, "USD")
        self.assertEqual(parsed_eur.amount, 35000.0)
        self.assertEqual(parsed_eur.currency, "EUR")

    def test_detect_currency_recognizes_symbols_and_codes(self):
        self.assertEqual(main.detect_currency("€ 35.000,00"), "EUR")
        self.assertEqual(main.detect_currency("CHF 20'000.00"), "CHF")
        self.assertEqual(main.detect_currency("$35,000.00"), "USD")

    def test_extract_share_capital_from_english_document(self):
        segments = [main.DocumentSegment(source_file="uk.txt", page=1, text="Issued share capital: USD 35,000.00")]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 35000.0)
        self.assertIn("share capital", evidence.lower())

    def test_extract_share_capital_from_french_document(self):
        segments = [main.DocumentSegment(source_file="fr.txt", page=1, text="Capital social: EUR 35 000,00")]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 35000.0)
        self.assertIn("capital social", evidence.lower())

    def test_extract_share_capital_from_italian_document(self):
        segments = [main.DocumentSegment(source_file="it.txt", page=1, text="Capitale sociale EUR 35.000,00")]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 35000.0)
        self.assertIn("capitale sociale", evidence.lower())

    def test_extract_share_capital_from_austrian_firmenbuch_kapital_and_summe(self):
        segments = [
            main.DocumentSegment(source_file="fb.pdf", page=1, text="KAPITAL\n36 EUR 36.836,42"),
            main.DocumentSegment(source_file="fb.pdf", page=3, text="Summen: EUR 36.836,42 EUR 36.836,42"),
        ]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 36836.42)
        self.assertIn("KAPITAL", evidence.upper())

    def test_post_process_calculates_ownership_percent_from_firmenbuch_kapital(self):
        segments = [
            main.DocumentSegment(source_file="fb.pdf", page=1, text="KAPITAL\n36 EUR 36.836,42"),
            main.DocumentSegment(
                source_file="fb.pdf",
                page=2,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "B Dana Example, geb. 14.08.1965\n"
                    "36 ....................... EUR 34.626,23\n"
                    "C Riley Example, geb. 11.03.1966\n"
                    "36 ........................ EUR 2.210,19"
                ),
            ),
            main.DocumentSegment(source_file="fb.pdf", page=3, text="Summen: EUR 36.836,42 EUR 36.836,42"),
        ]
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="c1", name="Sample Family Holding GmbH", canonical_name="sample family holding gmbh"),
                sample_entity(entity_id="p1", entity_type="person", name="Dana Example", canonical_name="dana example"),
                sample_entity(entity_id="p2", entity_type="person", name="Riley Example", canonical_name="riley example"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Dana Example",
                    to_entity_name="Sample Family Holding GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="Dana Example ... EUR 34.626,23",
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Riley Example",
                    to_entity_name="Sample Family Holding GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="Riley Example ... EUR 2.210,19",
                ),
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )
        processed = main.post_process_final_output(final_output, segments, [])
        ownership_by_name = {relationship.from_entity_name: relationship.ownership_percent for relationship in processed.relationships}
        self.assertEqual(ownership_by_name["Dana Example"], 94.0)
        self.assertEqual(ownership_by_name["Riley Example"], 6.0)
        ubo_by_name = {item.person_name: item.total_effective_ownership_percent for item in processed.ubo_analysis.ubo_list}
        self.assertEqual(ubo_by_name["Dana Example"], 94.0)
        self.assertNotIn("Riley Example", ubo_by_name)

    def test_post_process_calculates_ownership_percent_from_stammkapital(self):
        segments = [
            main.DocumentSegment(source_file="fb.txt", page=1, text="Stammkapital EUR 35.000,00"),
            main.DocumentSegment(
                source_file="fb.txt",
                page=1,
                text="GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\nAlice Holdings Ltd EUR 26.250,00",
            ),
        ]
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="c1", name="Beta GmbH", canonical_name="beta gmbh", registration_number="FN 12345a"),
                sample_entity(
                    entity_id="p1",
                    entity_type="person",
                    name="Alice Holdings Ltd",
                    canonical_name="alice holdings ltd",
                    jurisdiction=None,
                    source_file="fb.txt",
                    evidence_text="Alice Holdings Ltd",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Alice Holdings Ltd",
                    to_entity_name="Beta GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="Alice Holdings Ltd EUR 26.250,00",
                )
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )
        processed = main.post_process_final_output(final_output, segments, [])
        self.assertEqual(processed.relationships[0].ownership_percent, 75.0)
        self.assertEqual(processed.ubo_analysis.ubo_list[0].total_effective_ownership_percent, 75.0)
        self.assertEqual(processed.ubo_analysis.chains[0].effective_ownership_percent, 75.0)

    def test_post_process_recovers_percentages_from_llm_evidence_when_source_segments_are_empty(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="c1", name="Sample Workshop GmbH", canonical_name="sample workshop gmbh", registration_number="FN 100001 a"),
                sample_entity(entity_id="c2", name="Northwind Sample Holdings GmbH", canonical_name="northwind sample holdings gmbh", registration_number="FN 100002 b"),
                sample_entity(entity_id="c3", name="Sample Film Holding GmbH", canonical_name="sample film holding gmbh", registration_number="FN 100003 c"),
                sample_entity(
                    entity_id="p1",
                    entity_type="person",
                    name="Casey Example, geb. 30.06.1997",
                    canonical_name="casey example",
                    jurisdiction=None,
                    source_file="synthetic_register_extract.pdf",
                    evidence_text="C Casey Example, geb. 30.06.1997",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Northwind Sample Holdings GmbH",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN\nA  Northwind Sample Holdings GmbH",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Sample Film Holding GmbH",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN\nB  Sample Film Holding GmbH",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r3",
                    from_entity_name="Casey Example, geb. 30.06.1997",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN\nC  Casey Example, geb. 30.06.1997",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )
        ambiguities = [
            "Stammkapital EUR 36.000,00.",
            "The shareholders' capital contributions (STAMMEINLAGE) are shown as EUR 12.000 each for A, B, and C.",
        ]

        processed = main.post_process_final_output(final_output, [], ambiguities)

        ownership_by_name = {relationship.from_entity_name: relationship.ownership_percent for relationship in processed.relationships}
        self.assertAlmostEqual(ownership_by_name["Northwind Sample Holdings GmbH"], 33.3333, places=4)
        self.assertAlmostEqual(ownership_by_name["Sample Film Holding GmbH"], 33.3333, places=4)
        self.assertAlmostEqual(ownership_by_name["Casey Example"], 33.3333, places=4)
        self.assertTrue(any("geb. 30.06.1997" in entity.evidence_text for entity in processed.entities))
        self.assertTrue(any("Stammkapital erkannt" in note for note in processed.ubo_analysis.notes))
        self.assertNotIn("EUR 36.000,00", " ".join(processed.ubo_analysis.notes))

    def test_post_process_derives_capital_from_multiple_contribution_rows_when_capital_line_missing(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="e0", entity_type="company", name="Sample Workshop GmbH", canonical_name="sample workshop gmbh"),
                sample_entity(entity_id="e1", entity_type="company", name="Northwind Sample Holdings GmbH", canonical_name="northwind sample holdings gmbh"),
                sample_entity(entity_id="e2", entity_type="company", name="Sample Film Holding GmbH", canonical_name="sample film holding gmbh"),
                sample_entity(entity_id="e3", entity_type="person", name="Casey Example, geb. 30.06.1997", canonical_name="casey example"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Northwind Sample Holdings GmbH",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN        STAMMEINLAGE\nA  Northwind Sample Holdings GmbH .......... EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Sample Film Holding GmbH",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN        STAMMEINLAGE\nB  Sample Film Holding GmbH .......... EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r3",
                    from_entity_name="Casey Example, geb. 30.06.1997",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN        STAMMEINLAGE\nC  Casey Example, geb. 30.06.1997 .......... EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )

        processed = main.post_process_final_output(final_output, [], [])

        ownership_by_name = {relationship.from_entity_name: relationship.ownership_percent for relationship in processed.relationships}
        self.assertAlmostEqual(ownership_by_name["Northwind Sample Holdings GmbH"], 33.3333, places=4)
        self.assertAlmostEqual(ownership_by_name["Sample Film Holding GmbH"], 33.3333, places=4)
        self.assertAlmostEqual(ownership_by_name["Casey Example"], 33.3333, places=4)
        self.assertTrue(any("Stammkapital erkannt" in note for note in processed.ubo_analysis.notes))

    def test_post_process_recovers_equal_contributions_from_generic_shareholder_note(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="e0", entity_type="company", name="Sample Workshop GmbH", canonical_name="sample workshop gmbh"),
                sample_entity(entity_id="e1", entity_type="company", name="Northwind Sample Holdings GmbH", canonical_name="northwind sample holdings gmbh"),
                sample_entity(entity_id="e2", entity_type="company", name="Sample Film Holding GmbH", canonical_name="sample film holding gmbh"),
                sample_entity(entity_id="e3", entity_type="person", name="Casey Example", canonical_name="casey example"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Northwind Sample Holdings GmbH",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN\nA   Northwind Sample Holdings GmbH",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Sample Film Holding GmbH",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN\nB\nSample Film Holding GmbH",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r3",
                    from_entity_name="Casey Example",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="GESELLSCHAFTER/IN\nC\nCasey Example, geb. 30.06.1997",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )
        ambiguities = [
            "The table lists 'STAMMEINLAGE' amounts (EUR 12.000 each) for shareholders but does not explicitly state ownership percentages; therefore no 'owns' relationships with ownership_percent were extracted.",
        ]

        processed = main.post_process_final_output(final_output, [], ambiguities)

        ownership_by_name = {relationship.from_entity_name: relationship.ownership_percent for relationship in processed.relationships}
        self.assertAlmostEqual(ownership_by_name["Northwind Sample Holdings GmbH"], 33.3333, places=4)
        self.assertAlmostEqual(ownership_by_name["Sample Film Holding GmbH"], 33.3333, places=4)
        self.assertAlmostEqual(ownership_by_name["Casey Example"], 33.3333, places=4)
        self.assertTrue(any("Stammkapital erkannt" in note for note in processed.ubo_analysis.notes))
        ownership_targets = {
            (relationship.from_entity_name, relationship.to_entity_name): relationship.ownership_percent
            for relationship in processed.relationships
            if relationship.relationship_type == "owns"
        }
        self.assertIn(("Northwind Sample Holdings GmbH", "Sample Workshop GmbH"), ownership_targets)
        self.assertNotIn(("Northwind Sample Holdings GmbH", "Northwind Sample Holdings GmbH"), ownership_targets)
        self.assertEqual(processed.ubo_analysis.target_entity, "Sample Workshop GmbH")
        self.assertEqual(len(processed.ubo_analysis.ownership_ubos), 1)
        self.assertEqual(processed.ubo_analysis.ownership_ubos[0].person_name, "Casey Example")
        self.assertAlmostEqual(processed.ubo_analysis.ownership_ubos[0].total_effective_ownership_percent, 33.3333, places=4)

    def test_extract_shareholder_contributions_supports_name_then_amount_layout(self):
        segments = [
            main.DocumentSegment(
                source_file="intl.txt",
                page=1,
                text="Shareholders / Capital Contributions\nAlice Example\nUSD 21,000.00",
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(contributions[0]["name"], "Alice Example")
        self.assertEqual(contributions[0]["amount"], 21000.0)

    def test_extract_shareholder_contributions_supports_name_and_amount_same_line(self):
        segments = [
            main.DocumentSegment(
                source_file="intl.txt",
                page=1,
                text="Shareholder register\nAlice Example USD 21,000.00\nBob Example USD 14,000.00",
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(len(contributions), 2)
        self.assertEqual(contributions[0]["amount"], 21000.0)
        self.assertEqual(contributions[1]["amount"], 14000.0)

    def test_extract_shareholder_contributions_supports_person_with_dob_and_amount_same_line(self):
        segments = [
            main.DocumentSegment(
                source_file="fb.txt",
                page=1,
                text="GESELLSCHAFTER/IN STAMMEINLAGE\nC Casey Example, geb. 30.06.1997 .......... EUR 12.000",
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0]["name"], "Casey Example")
        self.assertEqual(contributions[0]["amount"], 12000.0)

    def test_extract_shareholder_contributions_ignores_leading_line_number_as_amount(self):
        segments = [
            main.DocumentSegment(
                source_file="fb.txt",
                page=1,
                text="GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\nB Dana Example\n36 ....................... EUR 34.626,23",
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(contributions[0]["amount"], 34626.23)

    def test_extract_shareholder_contributions_does_not_assign_total_line_to_last_holder(self):
        segments = [
            main.DocumentSegment(
                source_file="intl.txt",
                page=1,
                text=(
                    "Shareholder register\nAlice Example USD 21,000.00\n"
                    "Bob Example USD 14,000.00\nTotal: USD 35,000.00"
                ),
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(len(contributions), 2)
        self.assertEqual({item["name"] for item in contributions}, {"Alice Example", "Bob Example"})

    def test_extract_shareholder_contributions_ignores_administrative_lines(self):
        segments = [
            main.DocumentSegment(
                source_file="fb.pdf",
                page=3,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "Seite 2 von 3\n"
                    "Antrag auf Änderung eingelangt am 30.10.2007\n"
                    "zum 17.12.2025 gültige EUID: ATBRA.154350-000\n"
                ),
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(contributions, [])

    def test_extract_share_capital_scopes_single_line_ocr_page_to_capital_label(self):
        segments = [
            main.DocumentSegment(
                source_file="fb.pdf",
                page=1,
                text=(
                    "JUSTIZ FIRMENBUCH FIRMA Sample Workshop GmbH KAPITAL 1 EUR 36.000 "
                    "STICHTAG für JAHRESABSCHLUSS 31. Dezember Gesellschaftsvertrag vom 20.11.2023 001 "
                    "GESCHÄFTSFÜHRER/IN Casey Example"
                ),
            )
        ]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 36000.0)
        self.assertIn("KAPITAL", (evidence or "").upper())
        self.assertNotIn("20.11.2023 001", evidence or "")

    def test_extract_shareholder_contributions_supports_single_line_ocr_register_block(self):
        segments = [
            main.DocumentSegment(
                source_file="synthetic_register_extract.pdf",
                page=1,
                text=(
                    "JUSTIZ FIRMENBUCH Sample Workshop GmbH KAPITAL 1 EUR 36.000 "
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET "
                    "A Northwind Sample Holdings Gmbit u Ben EOR 12.000 BUR 12.000 "
                    "B Sample Film Holdng GmbH Kesussssesnsesse EUR 12.000 BUR 12.000 "
                    "C Casey Exampx, geb. 30.06.1997 BUR 12.000 R 12.000 "
                    "Summen EUR 36.000 BUR 36.000 PERSONEN"
                ),
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        percentages = main.compute_share_percentages(36000.0, contributions)

        self.assertEqual(len(contributions), 3)
        self.assertEqual(sorted(item["amount"] for item in contributions), [12000.0, 12000.0, 12000.0])
        self.assertTrue(any("northwind sample holdings" in item["name"].lower() for item in contributions))
        self.assertTrue(any("sample film" in item["name"].lower() for item in contributions))
        self.assertTrue(any("casey" in item["name"].lower() for item in contributions))
        self.assertEqual(sorted(round(value, 4) for value in percentages.values()), [33.3333, 33.3333, 33.3333])

    def test_extract_shareholder_contributions_normalizes_common_ocr_company_noise(self):
        segments = [
            main.DocumentSegment(
                source_file="synthetic_register_extract.pdf",
                page=1,
                text=(
                    "JUSTIZ FIRMENBUCH Sample Workshop GmbH KAPITAL 1 EUR 36.000 "
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET "
                    "A Northwind Sample Holdings Gmbit u Ben EOR 12.000 BUR 12.000 "
                    "B Sample Film Holdng GmbH Kesussssesnsesse EUR 12.000 BUR 12.000 "
                    "Summen EUR 36.000 BUR 36.000 PERSONEN"
                ),
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(contributions[0]["name"], "Northwind Sample Holdings GmbH")
        self.assertEqual(contributions[1]["name"].lower(), "sample film holding gmbh")

    def test_compute_share_percentages_prefers_plausible_document_percent(self):
        contributions = [
            {"name": "Alice Example", "amount": 21000.0, "ownership_percent": 60.0},
            {"name": "Bob Example", "amount": 14000.0, "ownership_percent": None},
        ]
        percentages = main.compute_share_percentages(35000.0, contributions)
        self.assertEqual(percentages["alice example"], 60.0)
        self.assertEqual(percentages["bob example"], 40.0)

    def test_share_capital_parser_uses_decimal_internally(self):
        parsed = share_capital_parser.parse_money_amount("GBP 35,000.00")
        self.assertIsInstance(parsed.amount, Decimal)
        self.assertEqual(parsed.amount, Decimal("35000.00"))
        decisions = share_capital_parser.compute_share_percentage_decisions(
            Decimal("35000.00"),
            [{"name": "Alice Example", "amount": Decimal("21000.00"), "ownership_percent": None}],
        )
        self.assertEqual(decisions["alice example"].percent, Decimal("60.0000"))

    def test_share_capital_parser_tracks_sum_line_fallback_provenance(self):
        segments = [main.DocumentSegment(source_file="fb.txt", page=1, text="Total: USD 35,000.00")]
        result = share_capital_parser.extract_share_capital_details(segments)
        self.assertEqual(result.amount, Decimal("35000.00"))
        self.assertEqual(result.source_kind, "fallback_sum_line")
        self.assertIn("total_line_fallback", result.decision_trace)

    def test_share_capital_parser_rejects_implausible_document_percent_and_computes(self):
        decisions = share_capital_parser.compute_share_percentage_decisions(
            Decimal("35000.00"),
            [
                {
                    "name": "Alice Example",
                    "amount": Decimal("21000.00"),
                    "ownership_percent": Decimal("90"),
                    "evidence_text": "Alice Example 90%",
                }
            ],
        )
        self.assertEqual(decisions["alice example"].percent, Decimal("60.0000"))
        self.assertEqual(decisions["alice example"].source_kind, "computed")

    def test_extract_share_capital_from_capital_stock_term(self):
        segments = [main.DocumentSegment(source_file="us.txt", page=1, text="Capital stock USD 35,000.00")]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 35000.0)
        self.assertIn("capital stock", evidence.lower())

    def test_post_process_keeps_percent_null_without_stammkapital_and_adds_note(self):
        segments = [
            main.DocumentSegment(
                source_file="fb.txt",
                page=1,
                text="GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\nAlice Holdings Ltd EUR 26.250,00",
            )
        ]
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="c1", name="Beta GmbH", canonical_name="beta gmbh"),
                sample_entity(entity_id="p1", entity_type="person", name="Alice Holdings Ltd", canonical_name="alice holdings ltd"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Alice Holdings Ltd",
                    to_entity_name="Beta GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                )
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )
        processed = main.post_process_final_output(final_output, segments, [])
        self.assertIsNone(processed.relationships[0].ownership_percent)
        self.assertTrue(any("Stammkapital" in note for note in processed.ubo_analysis.notes))

    def test_filter_irrelevant_relationships_removes_administrative_shareholder_noise(self):
        entities = [sample_entity(entity_id="c1", name="Sample Family Holding GmbH", canonical_name="sample family holding gmbh")]
        relationships = [
            sample_relationship(
                relationship_id="r-admin-1",
                from_entity_name="Se",
                to_entity_name="Sample Family Holding GmbH",
                relationship_type="shareholder_of",
                ownership_percent=0.0081,
                evidence_text="Seite 2 von 3",
            ),
            sample_relationship(
                relationship_id="r-admin-2",
                from_entity_name="Antrag auf Änderung eingelangt am",
                to_entity_name="Sample Family Holding GmbH",
                relationship_type="shareholder_of",
                ownership_percent=None,
                evidence_text="Antrag auf Änderung eingelangt am 30.10.2007",
            ),
            sample_relationship(
                relationship_id="r-valid",
                from_entity_name="Dana Example",
                to_entity_name="Sample Family Holding GmbH",
                relationship_type="shareholder_of",
                ownership_percent=94.0,
                evidence_text="GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET Dana Example EUR 34.626,23",
            ),
        ]
        filtered = main.filter_irrelevant_relationships(relationships, entities)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].from_entity_name, "Dana Example")

    def test_normalize_entity_cleans_person_name(self):
        entity = sample_entity(
            entity_id="p1",
            entity_type="person",
            name="Dr. Max Mustermann 01.01.1980",
            canonical_name="dr. max mustermann 01.01.1980",
        )
        normalized = main.normalize_entity(entity)
        self.assertEqual(normalized.name, "Max Mustermann")
        self.assertEqual(normalized.canonical_name, "max mustermann")
 
    def test_extract_registration_number_supports_target_jurisdictions(self):
        self.assertEqual(main.extract_registration_number("FN 154350 k"), "FN 154350 k")
        self.assertEqual(main.extract_registration_number("HRB 12345"), "HRB 12345")
        self.assertEqual(main.extract_registration_number("CHE-123.456.789"), "CHE-123.456.789")
        self.assertEqual(main.extract_registration_number("RCS B12345"), "RCS B12345")
        self.assertEqual(main.extract_registration_number("FL-0002.123.456-7"), "FL-0002.123.456-7")

    def test_detect_entity_jurisdiction_uses_registration_and_legal_form(self):
        austrian = sample_entity(entity_id="c1", name="Acme GmbH", canonical_name="acme gmbh", registration_number="FN 1", jurisdiction=None)
        swiss = sample_entity(entity_id="c2", name="Swiss AG", canonical_name="swiss ag", registration_number="CHE-123.456.789", jurisdiction=None)
        lux = sample_entity(entity_id="c3", name="Lux Hold S.à r.l.", canonical_name="lux hold sarl", registration_number=None, jurisdiction=None, evidence_text="Lux Hold S.à r.l.")
        self.assertEqual(main.detect_entity_jurisdiction(austrian), "Austria")
        self.assertEqual(main.detect_entity_jurisdiction(swiss), "Switzerland")
        self.assertEqual(main.detect_entity_jurisdiction(lux), "Luxembourg")

    def test_jurisdiction_config_exposes_target_country_profiles(self):
        self.assertTrue({"AT", "DE", "CH", "LU", "LI"}.issubset(JURISDICTIONS_CONFIG.keys()))

    def test_german_gmbh_and_co_kg_roles_and_ubo(self):
        entities = [
            sample_entity(entity_id="c1", name="Beispiel GmbH & Co KG", canonical_name="beispiel gmbh co kg", jurisdiction="Germany", registration_number="HRA 12345"),
            sample_entity(entity_id="c2", name="Verwaltungs GmbH", canonical_name="verwaltungs gmbh", jurisdiction="Germany", registration_number="HRB 54321"),
            sample_entity(entity_id="p1", entity_type="person", name="Anna Beispiel", canonical_name="anna beispiel"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Anna Beispiel",
                to_entity_name="Verwaltungs GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Verwaltungs GmbH",
                to_entity_name="Beispiel GmbH & Co KG",
                relationship_type="general_partner_of",
                ownership_percent=None,
                evidence_text="Verwaltungs GmbH ist Komplementärin",
            ),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, None, None, [])
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertEqual(analysis.control_ubos[0].person_name, "Anna Beispiel")

    def test_normalize_relationship_converts_partnership_evidence_to_role_edge(self):
        relationship = sample_relationship(
            relationship_id="r-partner",
            from_entity_name="Anna Beispiel",
            to_entity_name="Beispiel GmbH & Co KG",
            relationship_type="owns",
            ownership_percent=33.3333,
            evidence_text="Kommanditist Anna Beispiel, Haftsumme EUR 80",
        )
        normalized = main.normalize_relationship(relationship)
        self.assertEqual(normalized.relationship_type, "limited_partner_of")
        self.assertIsNone(normalized.ownership_percent)

    def test_post_process_partnership_register_extracts_roles_without_synthetic_ownership(self):
        segments = [
            main.DocumentSegment(
                source_file="kg.pdf",
                page=1,
                text=(
                    "FIRMA\n"
                    "1 Beispiel GmbH & Co KG\n"
                    "RECHTSFORM\n"
                    "1 Kommanditgesellschaft\n"
                    "UNBESCHRÄNKT HAFTENDE/R GESELLSCHAFTER/IN\n"
                    "A Verwaltungs GmbH\n"
                    "1 vertritt seit 11.12.2019 selbständig\n"
                    "KOMMANDITIST/IN HAFTSUMME\n"
                    "B Anna Beispiel, geb. 01.01.1990\n"
                    "1 ...................................................... EUR 80\n"
                ),
            )
        ]
        result = main.FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="c1",
                    name="Beispiel GmbH & Co KG",
                    canonical_name="beispiel gmbh co kg",
                    registration_number="FN 12345 i",
                    evidence_text="Beispiel GmbH & Co KG Kommanditgesellschaft",
                ),
                sample_entity(
                    entity_id="c2",
                    name="Verwaltungs GmbH",
                    canonical_name="verwaltungs gmbh",
                    registration_number="FN 54321 x",
                    evidence_text="Verwaltungs GmbH",
                ),
                sample_entity(
                    entity_id="p1",
                    entity_type="person",
                    name="Anna Beispiel, geb. 01.01.1990",
                    canonical_name="anna beispiel 1990 01 01",
                    evidence_text="Anna Beispiel, geb. 01.01.1990",
                ),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(),
        )

        processed = main.post_process_final_output(result, segments, [])
        rel_types = {(rel.from_entity_name, rel.relationship_type, rel.to_entity_name) for rel in processed.relationships}

        self.assertIn(("Verwaltungs GmbH", "general_partner_of", "Beispiel GmbH & Co KG"), rel_types)
        self.assertIn(("Anna Beispiel", "limited_partner_of", "Beispiel GmbH & Co KG"), rel_types)
        self.assertFalse(any(rel.relationship_type == "owns" for rel in processed.relationships))
        self.assertTrue(
            any("Liability amounts were not converted into ownership percentages" in note for note in processed.ubo_analysis.unresolved_ambiguities)
        )

    def test_post_process_materializes_entities_for_relationship_endpoints(self):
        segments = [
            main.DocumentSegment(
                source_file="kg.pdf",
                page=1,
                text=(
                    "FIRMA\n"
                    "1 MS SPIRIT HANDELS GmbH & Co KG\n"
                    "UNBESCHRÄNKT HAFTENDE/R GESELLSCHAFTER/IN\n"
                    "A Three Rocks GmbH\n"
                    "KOMMANDITIST/IN HAFTSUMME\n"
                    "B Benedikt-Alexander Kragora, geb. 24.05.1985\n"
                    "C Michael Hunoldt, geb. 27.05.1984\n"
                    "D Stefan Hunoldt, geb. 02.02.1982\n"
                ),
            )
        ]
        result = main.FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="c1",
                    name="MS SPIRIT HANDELS GmbH & Co KG",
                    canonical_name="ms spirit handels gmbh co kg",
                    registration_number="FN 12345 i",
                    address="Liechtensteinstraße 130/2, 1090 Wien",
                    evidence_text="MS SPIRIT HANDELS GmbH & Co KG",
                )
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Three Rocks GmbH",
                    to_entity_name="MS SPIRIT HANDELS GmbH & Co KG",
                    relationship_type="general_partner_of",
                    ownership_percent=None,
                    evidence_text="Unbeschränkt haftende/r Gesellschafter/in Three Rocks GmbH",
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Benedikt-Alexander Kragora, geb. 24.05.1985",
                    to_entity_name="MS SPIRIT HANDELS GmbH & Co KG",
                    relationship_type="limited_partner_of",
                    ownership_percent=None,
                    evidence_text="Kommanditist/in Benedikt-Alexander Kragora, geb. 24.05.1985",
                ),
            ],
            ubo_analysis=UBOAnalysis(target_entity="MS SPIRIT HANDELS GmbH & Co KG"),
        )

        processed = main.post_process_final_output(result, segments, [])
        entity_names = {entity.name for entity in processed.entities}

        self.assertIn("Three Rocks GmbH", entity_names)
        self.assertIn("Benedikt-Alexander Kragora", entity_names)

        payload = main.build_response_payload(processed)
        relationship_payloads = {
            (relationship["from"], relationship["type"], relationship["to"]): relationship
            for relationship in payload["relationships"]
        }
        gp_edge = relationship_payloads[("Three Rocks GmbH", "general_partner_of", "MS SPIRIT HANDELS GmbH & Co KG")]
        lp_edge = relationship_payloads[("Benedikt-Alexander Kragora", "limited_partner_of", "MS SPIRIT HANDELS GmbH & Co KG")]
        self.assertIsNotNone(gp_edge["from_entity_id"])
        self.assertIsNotNone(lp_edge["from_entity_id"])

    def test_build_deterministic_document_facts_skips_shareholder_edges_for_partnership_register(self):
        segments = [
            main.DocumentSegment(
                source_file="kg.pdf",
                page=1,
                text=(
                    "FIRMA\n"
                    "1 Beispiel GmbH & Co KG\n"
                    "RECHTSFORM\n"
                    "1 Kommanditgesellschaft\n"
                    "UNBESCHRÄNKT HAFTENDE/R GESELLSCHAFTER/IN\n"
                    "A Verwaltungs GmbH\n"
                    "1 vertritt seit 11.12.2019 selbständig\n"
                    "KOMMANDITIST/IN HAFTSUMME\n"
                    "B Anna Beispiel, geb. 01.01.1990\n"
                    "1 ...................................................... EUR 80\n"
                ),
            )
        ]
        plan = main.FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            strategy_hint=None,
            document_class="partnership_register",
            decision_trace=["partnership register markers detected"],
        )

        result, sufficient, _ = main.build_deterministic_document_facts(plan)
        relationship_pairs = {
            (relationship.from_entity_name, relationship.relationship_type, relationship.to_entity_name)
            for relationship in result.relationships
        }

        self.assertTrue(sufficient)
        self.assertIn(("Verwaltungs GmbH", "general_partner_of", "Beispiel GmbH & Co KG"), relationship_pairs)
        self.assertIn(("Anna Beispiel, geb. 01.01.1990", "limited_partner_of", "Beispiel GmbH & Co KG"), relationship_pairs)
        self.assertNotIn(("Anna Beispiel, geb. 01.01.1990", "shareholder_of", "Beispiel GmbH & Co KG"), relationship_pairs)

    def test_filter_irrelevant_relationships_drops_partnership_noise_for_non_partnership_target(self):
        entities = [
            sample_entity(
                entity_id="c1",
                name="Development Partner Co-Investment S.a r.l.",
                canonical_name="development partner co investment sarl",
                registration_number="RCS B249059",
                evidence_text="Development Partner Co-Investment S.a r.l.",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Projekt: Palais Parkring 6 (verkauft) Projekt: nicht zu verwenden 74,5% GF Nazli Farrokhnia",
                to_entity_name="Development Partner Co-Investment S.a r.l.",
                relationship_type="general_partner_of",
                evidence_text="Kommanditist Gesellschafter Projekt: Palais Parkring 6 (verkauft) 74,5% GF Nazli Farrokhnia",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Example Family Foundation",
                to_entity_name="Development Partner Co-Investment S.a r.l.",
                relationship_type="limited_partner_of",
                evidence_text="Kommanditist Example Family Foundation",
            ),
        ]
        filtered = main.filter_irrelevant_relationships(relationships, entities)
        self.assertEqual(filtered, [])

    def test_post_process_materializes_address_entities_for_registered_at_edges(self):
        segments = [
            main.DocumentSegment(
                source_file="test.pdf",
                page=1,
                text="FIRMA\n1 Beispiel GmbH\nGESCHÄFTSANSCHRIFT\n1 Hauptstraße 1, 1000 Example City",
            )
        ]
        result = main.FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="c1",
                    name="Beispiel GmbH",
                    canonical_name="beispiel gmbh",
                    registration_number="FN 12345 a",
                    address="Hauptstraße 1, 1000 Example City",
                    evidence_text="Beispiel GmbH Hauptstraße 1, 1000 Example City",
                )
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Beispiel GmbH",
                    to_entity_name="Beispiel GmbH",
                    relationship_type="registered_at",
                    ownership_percent=None,
                    evidence_text="Geschäftsanschrift Hauptstraße 1, 1000 Example City",
                )
            ],
            ubo_analysis=UBOAnalysis(target_entity="Beispiel GmbH"),
        )

        processed = main.post_process_final_output(result, segments, [])
        address_entities = [entity for entity in processed.entities if entity.entity_type == "address"]
        self.assertEqual(len(address_entities), 1)
        self.assertEqual(address_entities[0].name, "Hauptstraße 1, 1000 Example City")
        registered_edge = next(rel for rel in processed.relationships if rel.relationship_type == "registered_at")
        self.assertEqual(registered_edge.from_entity_name, "Beispiel GmbH")
        self.assertEqual(registered_edge.to_entity_name, "Hauptstraße 1, 1000 Example City")

    def test_resolve_target_entity_prefers_document_subject_over_shareholder(self):
        entities = [
            sample_entity(entity_id="c1", name="Sample Workshop GmbH", canonical_name="sample workshop gmbh", registration_number="FN 100001 a"),
            sample_entity(entity_id="c2", name="Northwind Sample Holdings GmbH", canonical_name="northwind sample holdings gmbh", registration_number="FN 100002 b"),
            sample_entity(entity_id="c3", name="Sample Film Holding GmbH", canonical_name="sample film holding gmbh", registration_number="FN 100003 c"),
            sample_entity(entity_id="p1", entity_type="person", name="Casey Example, geb. 30.06.1997", canonical_name="casey example geb 30 06 1997"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Northwind Sample Holdings GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=33.3333,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Sample Film Holding GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=33.3333,
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="Casey Example, geb. 30.06.1997",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=33.3333,
            ),
            sample_relationship(
                relationship_id="r4",
                from_entity_name="Casey Example, geb. 30.06.1997",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
            ),
        ]
        target = main.resolve_target_entity(entities, relationships)
        self.assertIsNotNone(target)
        self.assertEqual(target.name, "Sample Workshop GmbH")

    def test_resolve_target_entity_never_promotes_address(self):
        entities = [
            sample_entity(entity_id="c1", name="Sample Workshop GmbH", canonical_name="sample workshop gmbh", registration_number="FN 100001 a"),
            sample_entity(entity_id="c2", name="Northwind Sample Holdings GmbH", canonical_name="northwind sample holdings gmbh", registration_number="FN 100002 b"),
            sample_entity(entity_id="a1", entity_type="address", name="Sample Street 1, 1010 Example City", canonical_name="promenadegasse 53 1 1170 wien"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Northwind Sample Holdings GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Sample Workshop GmbH",
                to_entity_name="Sample Street 1, 1010 Example City",
                relationship_type="registered_at",
                ownership_percent=None,
            ),
        ]
        target = main.resolve_target_entity(entities, relationships)
        self.assertIsNotNone(target)
        self.assertEqual(target.entity_type, "company")
        self.assertEqual(target.name, "Sample Workshop GmbH")

    def test_resolve_target_entity_prefers_terminal_operating_company_over_upstream_foundation(self):
        entities = [
            sample_entity(entity_id="f1", entity_type="foundation", name="Example Family Foundation", canonical_name="acf privatstiftung", registration_number="FN 523424t"),
            sample_entity(entity_id="c1", name="Sample Group Holding GmbH", canonical_name="sample group holding gmbh", registration_number="FN 521915y"),
            sample_entity(entity_id="c2", name="Sample Group Operations GmbH", canonical_name="sample group operations gmbh", registration_number="FN 301503m"),
            sample_entity(entity_id="p1", entity_type="person", name="Dr. Robert Briem", canonical_name="robert briem"),
            sample_entity(entity_id="p2", entity_type="person", name="Mag. Nazli Farrokhnia", canonical_name="nazli farrokhnia"),
            sample_entity(entity_id="p3", entity_type="person", name="Nemat David Farrokhnia", canonical_name="nemat david farrokhnia"),
        ]
        relationships = [
            sample_relationship(relationship_id="r1", from_entity_name="Dr. Robert Briem", to_entity_name="Example Family Foundation", relationship_type="foundation_board_member_of"),
            sample_relationship(relationship_id="r2", from_entity_name="Mag. Nazli Farrokhnia", to_entity_name="Example Family Foundation", relationship_type="foundation_board_member_of"),
            sample_relationship(relationship_id="r3", from_entity_name="Nemat David Farrokhnia", to_entity_name="Example Family Foundation", relationship_type="founder_of_foundation"),
            sample_relationship(relationship_id="r4", from_entity_name="Example Family Foundation", to_entity_name="Sample Group Holding GmbH", relationship_type="owns", ownership_percent=100.0),
            sample_relationship(relationship_id="r5", from_entity_name="Sample Group Holding GmbH", to_entity_name="Sample Group Operations GmbH", relationship_type="owns", ownership_percent=93.93),
            sample_relationship(relationship_id="r6", from_entity_name="Sample Group Operations GmbH", to_entity_name="Example Square 20/1, 1000 Example City", relationship_type="registered_at"),
        ]
        target = main.resolve_target_entity(entities, relationships)
        self.assertIsNotNone(target)
        self.assertEqual(target.name, "Sample Group Operations GmbH")

    def test_resolve_target_entity_ignores_partnership_role_noise_for_non_partnership_company(self):
        entities = [
            sample_entity(entity_id="c1", name="Development Partner Co-Investment S.a r.l.", canonical_name="development partner co investment sarl", registration_number="RCS B249059"),
            sample_entity(entity_id="c2", name="Sample Group Operations GmbH", canonical_name="sample group operations gmbh", registration_number="FN 301503m"),
            sample_entity(entity_id="p1", entity_type="person", name="Christian Strauss", canonical_name="christian strauss"),
            sample_entity(entity_id="p2", entity_type="person", name="Ernst Gassner", canonical_name="ernst gassner"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Projekt: Parkring 6 verkauft",
                to_entity_name="Development Partner Co-Investment S.a r.l.",
                relationship_type="general_partner_of",
                evidence_text="Kommanditist Gesellschafter Projekt: Parkring 6 verkauft",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Christian Strauss",
                to_entity_name="Development Partner Co-Investment S.a r.l.",
                relationship_type="managing_director_of",
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="Ernst Gassner",
                to_entity_name="Sample Group Operations GmbH",
                relationship_type="managing_director_of",
            ),
            sample_relationship(
                relationship_id="r4",
                from_entity_name="Sample Group Operations GmbH",
                to_entity_name="Example Square 20/1, 1000 Example City",
                relationship_type="registered_at",
            ),
        ]
        target = main.resolve_target_entity(entities, relationships)
        self.assertIsNotNone(target)
        self.assertEqual(target.name, "Sample Group Operations GmbH")

    def test_swiss_ag_direct_ownership_ubo(self):
        entities = [
            sample_entity(entity_id="c1", name="Alpen AG", canonical_name="alpen ag", jurisdiction="Switzerland", registration_number="CHE-123.456.789"),
            sample_entity(entity_id="p1", entity_type="person", name="Luca Meier", canonical_name="luca meier"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Luca Meier",
                to_entity_name="Alpen AG",
                relationship_type="owns",
                ownership_percent=60.0,
            )
        ]
        analysis = main.build_ubo_analysis(entities, relationships, 100.0, "Aktienkapital CHF 100'000.00", [])
        self.assertEqual(analysis.ownership_ubos[0].person_name, "Luca Meier")
        self.assertEqual(analysis.ownership_ubos[0].control_basis, ["direct_ownership"])

    def test_luxembourg_holding_structure_indirect_ubo(self):
        entities = [
            sample_entity(entity_id="c1", name="Lux Target S.A.", canonical_name="lux target sa", jurisdiction="Luxembourg", registration_number="RCS B12345"),
            sample_entity(entity_id="c2", name="Lux Hold S.à r.l.", canonical_name="lux hold sarl", jurisdiction="Luxembourg", registration_number="RCS B54321"),
            sample_entity(entity_id="p1", entity_type="person", name="Claire Dupont", canonical_name="claire dupont"),
        ]
        relationships = [
            sample_relationship(relationship_id="r1", from_entity_name="Lux Hold S.à r.l.", to_entity_name="Lux Target S.A.", relationship_type="owns", ownership_percent=80.0),
            sample_relationship(relationship_id="r2", from_entity_name="Claire Dupont", to_entity_name="Lux Hold S.à r.l.", relationship_type="owns", ownership_percent=40.0),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, 100.0, "capital social EUR 1.000.000,00", [])
        self.assertAlmostEqual(analysis.ownership_ubos[0].total_effective_ownership_percent, 32.0, places=2)
        self.assertEqual(analysis.ownership_ubos[0].control_basis, ["indirect_ownership"])

    def test_liechtenstein_foundation_roles_are_ubos(self):
        entities = [
            sample_entity(entity_id="f1", entity_type="foundation", name="Beispiel Stiftung", canonical_name="beispiel stiftung", jurisdiction="Liechtenstein", registration_number="FL-0002.123.456-7"),
            sample_entity(entity_id="p1", entity_type="person", name="Hans Muster", canonical_name="hans muster"),
            sample_entity(entity_id="p2", entity_type="person", name="Eva Muster", canonical_name="eva muster"),
        ]
        relationships = [
            sample_relationship(relationship_id="r1", from_entity_name="Hans Muster", to_entity_name="Beispiel Stiftung", relationship_type="founder_of_foundation", ownership_percent=None, evidence_text="Hans Muster ist Stifter"),
            sample_relationship(relationship_id="r2", from_entity_name="Eva Muster", to_entity_name="Beispiel Stiftung", relationship_type="foundation_board_member_of", ownership_percent=None, evidence_text="Eva Muster ist Mitglied des Stiftungsrats"),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, None, None, [])
        self.assertEqual({item.person_name for item in analysis.foundation_ubos}, {"Hans Muster", "Eva Muster"})

    def test_filter_irrelevant_relationships_removes_mentioned_in_and_government_links(self):
        entities = [
            sample_entity(entity_id="c1", name="Beta GmbH", canonical_name="beta gmbh"),
            sample_entity(
                entity_id="g1",
                entity_type="government_body",
                name="Example Commercial Court",
                canonical_name="example commercial court",
            ),
        ]
        relationships = [
            sample_relationship(relationship_id="r1", relationship_type="mentioned_in"),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Beta GmbH",
                to_entity_name="Example Commercial Court",
                relationship_type="registered_at",
            ),
        ]
        filtered = main.filter_irrelevant_relationships(relationships, entities)
        self.assertEqual(filtered, [])

    def test_filter_irrelevant_relationships_maps_geschaeftsfuehrer_to_managing_director(self):
        entities = [
            sample_entity(entity_id="c1", name="Beta GmbH", canonical_name="beta gmbh"),
            sample_entity(entity_id="p1", entity_type="person", name="Max Mustermann", canonical_name="max mustermann"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Max Mustermann",
                to_entity_name="Beta GmbH",
                relationship_type="director_of",
                evidence_text="Geschaeftsfuehrer: Max Mustermann",
            )
        ]
        filtered = main.filter_irrelevant_relationships(relationships, entities)
        self.assertEqual(filtered[0].relationship_type, "managing_director_of")

    def test_add_fn_ambiguity_notes_for_similar_company_names(self):
        entities = [
            sample_entity(entity_id="c1", name="Acme GmbH", canonical_name="acme gmbh", registration_number="FN 1"),
            sample_entity(entity_id="c2", name="ACME GmbH", canonical_name="acme gmbh", registration_number="FN 2"),
        ]
        notes = main.add_fn_ambiguity_notes(entities, [])
        self.assertEqual(len(notes), 1)

    def test_post_process_keeps_management_fallback_as_candidate_without_ownership(self):
        segments = [main.DocumentSegment(source_file="fb.txt", page=1, text="Geschaeftsfuehrer Max Mustermann")]
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="c1", name="Beta GmbH", canonical_name="beta gmbh"),
                sample_entity(entity_id="p1", entity_type="person", name="Max Mustermann", canonical_name="max mustermann"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Max Mustermann",
                    to_entity_name="Beta GmbH",
                    relationship_type="director_of",
                    ownership_percent=None,
                    evidence_text="Geschaeftsfuehrer Max Mustermann",
                )
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )
        processed = main.post_process_final_output(final_output, segments, [])
        self.assertEqual(processed.ubo_analysis.fallback_ubos, [])
        self.assertEqual(processed.ubo_analysis.ubo_list, [])
        self.assertEqual(
            processed.ubo_analysis.fallback_candidates[0].control_basis,
            ["senior_managing_official"],
        )
        self.assertEqual(processed.ubo_analysis.ubo_resolution_status, "fallback_candidate")

    def test_build_ubo_analysis_marks_two_direct_owners_as_ubos(self):
        entities = [
            sample_entity(entity_id="c1", name="Beta GmbH", canonical_name="beta gmbh"),
            sample_entity(entity_id="p1", entity_type="person", name="Alice Example", canonical_name="alice example"),
            sample_entity(entity_id="p2", entity_type="person", name="Bob Example", canonical_name="bob example"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Alice Example",
                to_entity_name="Beta GmbH",
                relationship_type="owns",
                ownership_percent=50.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Bob Example",
                to_entity_name="Beta GmbH",
                relationship_type="owns",
                ownership_percent=50.0,
            ),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, 100.0, "Share capital EUR 100", [])
        self.assertEqual({item.person_name for item in analysis.ownership_ubos}, {"Alice Example", "Bob Example"})
        self.assertTrue(all(item.control_basis == ["direct_ownership"] for item in analysis.ownership_ubos))

    def test_build_ubo_analysis_computes_indirect_ownership(self):
        entities = [
            sample_entity(entity_id="c1", name="Target GmbH", canonical_name="target gmbh"),
            sample_entity(entity_id="c2", name="Holding GmbH", canonical_name="holding gmbh"),
            sample_entity(entity_id="p1", entity_type="person", name="Alice Example", canonical_name="alice example"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Holding GmbH",
                to_entity_name="Target GmbH",
                relationship_type="owns",
                ownership_percent=93.93,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Alice Example",
                to_entity_name="Holding GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
            ),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, 100.0, "Share capital EUR 100", [])
        self.assertEqual(analysis.ownership_ubos[0].person_name, "Alice Example")
        self.assertEqual(analysis.ownership_ubos[0].control_basis, ["indirect_ownership"])
        self.assertAlmostEqual(analysis.ownership_ubos[0].total_effective_ownership_percent, 93.93, places=2)

    def test_build_ubo_analysis_classifies_foundation_roles_under_wiereg(self):
        entities = [
            sample_entity(entity_id="c1", name="Target GmbH", canonical_name="target gmbh"),
            sample_entity(entity_id="f1", entity_type="foundation", name="Example Family Foundation", canonical_name="acf privatstiftung"),
            sample_entity(entity_id="p1", entity_type="person", name="Stifter A", canonical_name="stifter a"),
            sample_entity(entity_id="p2", entity_type="person", name="Vorstand B", canonical_name="vorstand b"),
            sample_entity(entity_id="p3", entity_type="person", name="Begünstigte C", canonical_name="begünstigte c"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Example Family Foundation",
                to_entity_name="Target GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Stifter A",
                to_entity_name="Example Family Foundation",
                relationship_type="founder_of_foundation",
                ownership_percent=None,
                evidence_text="Stifter A ist Stifter der Example Family Foundation",
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="Vorstand B",
                to_entity_name="Example Family Foundation",
                relationship_type="foundation_board_member_of",
                ownership_percent=None,
                evidence_text="Vorstand B ist Mitglied des Stiftungsvorstands",
            ),
            sample_relationship(
                relationship_id="r4",
                from_entity_name="Begünstigte C",
                to_entity_name="Example Family Foundation",
                relationship_type="beneficiary_of_foundation",
                ownership_percent=None,
                evidence_text="Begünstigte C ist Begünstigte der Privatstiftung",
            ),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, None, None, [])
        self.assertEqual({item.person_name for item in analysis.foundation_ubos}, {"Stifter A", "Vorstand B", "Begünstigte C"})
        self.assertTrue(all(item.control_basis == ["foundation_control"] for item in analysis.foundation_ubos))

    def test_build_ubo_analysis_resolves_titled_foundation_role_names_via_aliases(self):
        entities = [
            sample_entity(entity_id="f1", entity_type="foundation", name="Example Family Foundation", canonical_name="acf privatstiftung"),
            sample_entity(entity_id="p1", entity_type="person", name="Robert Briem", canonical_name="robert briem"),
            sample_entity(entity_id="p2", entity_type="person", name="Nazli Farrokhnia", canonical_name="nazli farrokhnia"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Dr. Robert Briem",
                to_entity_name="Example Family Foundation",
                relationship_type="foundation_board_member_of",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Mag. Nazli Farrokhnia",
                to_entity_name="Example Family Foundation",
                relationship_type="foundation_board_member_of",
            ),
        ]
        analysis = main.build_ubo_analysis(entities, relationships, None, None, [])
        self.assertEqual({item.person_name for item in analysis.foundation_ubos}, {"Robert Briem", "Nazli Farrokhnia"})

    def test_build_ubo_analysis_skips_capital_notes_for_identity_only_documents(self):
        entities = [
            sample_entity(entity_id="p1", entity_type="person", name="EMANUEL KAUSEL", canonical_name="emanuel kausel"),
            sample_entity(entity_id="d1", entity_type="document", name="Passport U6825315", canonical_name="passport u6825315"),
        ]
        analysis = main.build_ubo_analysis(entities, [], None, None, [])
        self.assertEqual(analysis.notes, [])
        self.assertEqual(analysis.ubo_list, [])
        self.assertIsNone(analysis.target_entity)

    def test_extract_endpoint_uses_python_ubo_engine_without_final_llm_call(self):
        response = self.upload(headers={"X-API-Key": "test-secret"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["ubo_analysis"]["methodology_version"], "python-ubo-engine-v2")

    def test_prefilter_keeps_relevant_segments_and_skips_noise(self):
        relevant = main.DocumentSegment(source_file="a.pdf", page=1, text="Alice owns 75% of Acme GmbH.")
        noise = main.DocumentSegment(source_file="a.pdf", page=2, text="This page contains decorative footer text only.")
        filtered = main.filter_relevant_segments([relevant, noise])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].page, 1)

    def test_choose_processing_strategy_prefers_single_call_for_small_clean_doc(self):
        segments = [
            main.DocumentSegment(
                source_file="doc.pdf",
                page=1,
                text="Alice Example owns 75% of Acme GmbH and is listed as shareholder.",
            )
        ]
        strategy, metrics = main.choose_processing_strategy(segments)
        self.assertEqual(strategy, "single_call")
        self.assertLess(metrics.relevant_char_count, main.SINGLE_CALL_MAX_RELEVANT_CHARS)

    def test_choose_processing_strategy_prefers_chunked_for_large_doc(self):
        segments = [
            main.DocumentSegment(
                source_file="doc.pdf",
                page=index + 1,
                text=("Alice Example owns 75% of Acme GmbH.\n" * 120),
            )
            for index in range(6)
        ]
        strategy, metrics = main.choose_processing_strategy(segments)
        self.assertEqual(strategy, "chunked")
        self.assertGreater(metrics.page_count, main.SINGLE_CALL_MAX_PAGES)

    def test_choose_processing_strategy_prefers_chunked_for_noisy_doc(self):
        noisy = main.DocumentSegment(
            source_file="scan.pdf",
            page=1,
            text="A1 !\nB2 ??\nC3 %%\nD4 //\nAlice owns 75% of Acme GmbH\n@@ ##\n" * 15,
        )
        strategy, metrics = main.choose_processing_strategy([noisy])
        self.assertEqual(strategy, "chunked")
        self.assertGreaterEqual(metrics.ocr_noise_score, main.OCR_NOISE_THRESHOLD)

    def test_detect_input_kind_routes_text_image_and_pdf(self):
        self.assertEqual(main.detect_input_kind("sample.txt", "text/plain"), "text")
        self.assertEqual(main.detect_input_kind("chart.png", "image/png"), "image")
        self.assertEqual(main.detect_input_kind("scan.pdf", "application/pdf"), "pdf")

    def test_build_openai_input_parts_supports_multimodal_payload(self):
        visual_pages = [sample_visual_page(page=2)]
        payload = main.build_openai_input_parts(text_input="hello world", visual_pages=visual_pages)
        self.assertIsInstance(payload, list)
        content = payload[0]["content"]
        self.assertEqual(content[0]["type"], "input_text")
        self.assertTrue(any(part["type"] == "input_image" for part in content))

    def test_build_openai_input_parts_truncates_to_max_visual_pages(self):
        visual_pages = [sample_visual_page(page=index + 1) for index in range(main.MAX_VISUAL_PAGES_PER_CALL + 3)]
        payload = main.build_openai_input_parts(text_input="hello world", visual_pages=visual_pages)
        content = payload[0]["content"]
        image_parts = [part for part in content if part["type"] == "input_image"]
        self.assertEqual(len(image_parts), main.MAX_VISUAL_PAGES_PER_CALL)

    def test_select_extraction_prompt_uses_modality_specific_variants(self):
        self.assertEqual(
            main.select_extraction_prompt(has_text=True, has_visual_pages=False),
            main.TEXT_EXTRACTION_PROMPT,
        )
        self.assertEqual(
            main.select_extraction_prompt(has_text=False, has_visual_pages=True),
            main.VISION_EXTRACTION_PROMPT,
        )
        self.assertEqual(
            main.select_extraction_prompt(has_text=True, has_visual_pages=True),
            main.HYBRID_EXTRACTION_PROMPT,
        )

    def test_route_uploaded_file_uses_text_pipeline_for_text_file(self):
        plan = main.route_uploaded_file(b"Alice owns 75% of Acme GmbH.", "test.txt", "text/plain")
        self.assertEqual(plan.pipeline, "text")
        self.assertTrue(plan.segments)
        self.assertEqual(plan.visual_pages, [])

    def test_route_uploaded_file_uses_vision_pipeline_for_image_file(self):
        plan = main.route_uploaded_file(make_png_bytes(), "chart.png", "image/png")
        self.assertEqual(plan.pipeline, "vision")
        self.assertFalse(plan.segments)
        self.assertEqual(len(plan.visual_pages), 1)
        self.assertTrue(plan.visual_pages[0].data_url.startswith("data:image/png;base64,"))

    def test_route_uploaded_file_adds_identity_ocr_segments_for_image_file(self):
        def fake_identity_ocr(_image, **kwargs):
            return "EMANUEL KAUSEL" if kwargs.get("config") else "P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<"

        with patch("services.ingestion_service.pytesseract.image_to_string", side_effect=fake_identity_ocr):
            plan = main.route_uploaded_file(make_png_bytes(), "Reisepass EK.png", "image/png")

        self.assertEqual(plan.pipeline, "vision")
        self.assertEqual(plan.document_class, "identity_document")
        self.assertTrue(plan.segments)
        self.assertIn("EMANUEL KAUSEL", plan.segments[0].text)

    def test_route_uploaded_file_adds_chart_ocr_segments_for_image_file(self):
        def fake_chart_ocr(_image, **kwargs):
            return "ACF Privatstiftung\nIMFARR Beteiligungs GmbH\n93,93%"

        with patch("services.ingestion_service.pytesseract.image_to_string", side_effect=fake_chart_ocr):
            plan = main.route_uploaded_file(make_png_bytes(), "organigramm imfarr group.png", "image/png")

        self.assertEqual(plan.pipeline, "vision")
        self.assertEqual(plan.document_class, "organigram_or_structure_chart")
        self.assertTrue(plan.segments)
        self.assertTrue(any("IMFARR Beteiligungs GmbH" in segment.text for segment in plan.segments))

    def test_route_uploaded_file_uses_text_pipeline_for_text_pdf(self):
        inspection = main.PdfInspectionResult(
            text_segments=[main.DocumentSegment(source_file="doc.pdf", page=1, text="Acme GmbH shareholder register")],
            total_text_chars=1200,
            page_count=2,
            low_text_pages=[],
            substantial_text_pages=[1, 2],
            pipeline="text",
        )
        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(main, "render_pdf_pages_to_images") as render_mock:
                plan = main.route_uploaded_file(b"%PDF", "doc.pdf", "application/pdf")
        self.assertEqual(plan.pipeline, "text")
        self.assertEqual(plan.visual_pages, [])
        render_mock.assert_not_called()

    def test_route_uploaded_file_uses_vision_pipeline_for_scanned_pdf(self):
        inspection = main.PdfInspectionResult(
            text_segments=[],
            total_text_chars=20,
            page_count=3,
            low_text_pages=[1, 2, 3],
            substantial_text_pages=[],
            pipeline="vision",
        )
        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(main, "render_pdf_pages_to_images", return_value=[sample_visual_page(source_file="doc.pdf", page=1)]) as render_mock:
                plan = main.route_uploaded_file(b"%PDF", "doc.pdf", "application/pdf")
        self.assertEqual(plan.pipeline, "vision")
        self.assertEqual(len(plan.visual_pages), 1)
        render_mock.assert_called_once()

    def test_route_uploaded_file_augments_identity_pdf_ocr_with_visible_name_anchor(self):
        inspection = main.PdfInspectionResult(
            text_segments=[],
            total_text_chars=20,
            page_count=1,
            low_text_pages=[1],
            substantial_text_pages=[],
            pipeline="vision",
        )

        def fake_identity_ocr(_image, **kwargs):
            return "EMANUEL KAUSEL" if kwargs.get("config") else "P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<"

        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(main, "render_pdf_pages_to_images", return_value=[sample_visual_page(source_file="Reisepass EK.pdf", page=1)]):
                with patch("services.ingestion_service.convert_from_bytes", return_value=[Image.new("RGB", (1200, 800), color="white")]):
                    with patch("services.ingestion_service.pytesseract.image_to_string", side_effect=fake_identity_ocr):
                        plan = main.route_uploaded_file(b"%PDF", "Reisepass EK.pdf", "application/pdf")

        self.assertEqual(plan.document_class, "identity_document")
        self.assertTrue(plan.segments)
        self.assertIn("EMANUEL KAUSEL", plan.segments[0].text)

    def test_route_uploaded_file_augments_chart_pdf_with_chart_ocr_segments(self):
        inspection = main.PdfInspectionResult(
            text_segments=[],
            total_text_chars=20,
            page_count=1,
            low_text_pages=[1],
            substantial_text_pages=[],
            pipeline="vision",
        )

        def fake_chart_ocr(_image, **kwargs):
            return "ACF Privatstiftung\nIMFARR Beteiligungs GmbH\n4Pro Projektmanagement"

        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(main, "render_pdf_pages_to_images", return_value=[sample_visual_page(source_file="organigramm imfarr group.pdf", page=1)]):
                with patch("services.ingestion_service.convert_from_bytes", return_value=[Image.new("RGB", (1200, 800), color="white")]):
                    with patch("services.ingestion_service.pytesseract.image_to_string", side_effect=fake_chart_ocr):
                        plan = main.route_uploaded_file(b"%PDF", "organigramm imfarr group.pdf", "application/pdf")

        self.assertEqual(plan.document_class, "organigram_or_structure_chart")
        self.assertTrue(plan.segments)
        self.assertTrue(any("IMFARR Beteiligungs GmbH" in segment.text for segment in plan.segments))

    def test_route_uploaded_file_keeps_chart_pdf_visual_page_budget_broad_in_hybrid_mode(self):
        inspection = main.PdfInspectionResult(
            text_segments=[main.DocumentSegment(source_file="organigramm.pdf", page=1, text="Organigramm IMFARR Group")],
            total_text_chars=400,
            page_count=6,
            low_text_pages=[1, 2, 3, 4, 5, 6],
            substantial_text_pages=[1],
            pipeline="hybrid",
        )
        rendered = [sample_visual_page(source_file="organigramm.pdf", page=index + 1) for index in range(6)]

        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(main, "render_pdf_pages_to_images", return_value=rendered) as render_mock:
                plan = main.route_uploaded_file(b"%PDF", "Struktur IMFARR Group.pdf", "application/pdf")

        self.assertEqual(plan.document_class, "organigram_or_structure_chart")
        rendered_pages = render_mock.call_args.args[2]
        self.assertEqual(len(rendered_pages), min(inspection.page_count, main.MAX_VISUAL_PAGES_VISION))

    def test_extract_text_from_chart_visual_pages_uses_all_rendered_pages(self):
        visual_pages = [sample_visual_page(source_file="organigramm.pdf", page=index + 1) for index in range(3)]

        with patch("services.ingestion_service._decode_visual_page_image", return_value=Image.new("RGB", (1200, 800), color="white")):
            with patch(
                "services.ingestion_service._extract_chart_ocr_text_from_image",
                side_effect=["Alpha GmbH", "Beta GmbH", "Gamma GmbH"],
            ):
                segments = extract_text_from_chart_visual_pages(visual_pages, "organigramm.pdf")

        self.assertEqual([segment.page for segment in segments], [1, 2, 3])
        self.assertEqual([segment.text for segment in segments], ["Alpha GmbH", "Beta GmbH", "Gamma GmbH"])

    def test_route_uploaded_file_uses_hybrid_pipeline_for_mixed_pdf(self):
        inspection = main.PdfInspectionResult(
            text_segments=[main.DocumentSegment(source_file="doc.pdf", page=1, text="Acme GmbH shareholder register")],
            total_text_chars=500,
            page_count=3,
            low_text_pages=[2, 3],
            substantial_text_pages=[1],
            pipeline="hybrid",
        )
        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(main, "render_pdf_pages_to_images", return_value=[sample_visual_page(source_file="doc.pdf", page=2)]) as render_mock:
                plan = main.route_uploaded_file(b"%PDF", "doc.pdf", "application/pdf")
        self.assertEqual(plan.pipeline, "hybrid")
        self.assertTrue(plan.relevant_segments)
        self.assertEqual(len(plan.visual_pages), 1)
        render_mock.assert_called_once()

    def test_classify_document_structure_identifies_corporate_register_excerpt(self):
        segments = [
            main.DocumentSegment(
                source_file="register.pdf",
                page=1,
                text=(
                    "FIRMA\nSample Workshop GmbH\nRECHTSFORM\nGesellschaft mit beschraenkter Haftung\n"
                    "GESCHAEFTSANSCHRIFT\nSample Street 1, 1010 Example City"
                ),
            )
        ]
        document_class, reasons = main.classify_document_structure(
            filename="register.pdf",
            pipeline="text",
            segments=segments,
            visual_pages=[],
        )
        self.assertEqual(document_class, "corporate_register_excerpt")
        self.assertTrue(reasons)

    def test_classify_document_structure_identifies_partnership_register(self):
        segments = [
            main.DocumentSegment(
                source_file="kg.pdf",
                page=1,
                text=(
                    "Sample Trade GmbH & Co KG\nRECHTSFORM\nKommanditgesellschaft\n"
                    "UNBESCHRAENKT HAFTENDE/R GESELLSCHAFTER/IN\nCompass Verwaltungs GmbH"
                ),
            )
        ]
        document_class, reasons = main.classify_document_structure(
            filename="kg.pdf",
            pipeline="text",
            segments=segments,
            visual_pages=[],
        )
        self.assertEqual(document_class, "partnership_register")
        self.assertTrue(reasons)

    def test_classify_document_structure_does_not_treat_floor_og_as_partnership_marker(self):
        segments = [
            main.DocumentSegment(
                source_file="deed.pdf",
                page=1,
                text=(
                    "NOTARIATSAKT\n"
                    "Example Tower 6, 1000 Example City\n"
                    "Erklärung über die Errichtung einer Gesellschaft mit beschränkter Haftung\n"
                    "Die Firma der Gesellschaft lautet: Example Advisory GmbH"
                ),
            )
        ]
        document_class, _ = main.classify_document_structure(
            filename="Errichtungserklaerung.pdf",
            pipeline="vision",
            segments=segments,
            visual_pages=[],
        )
        self.assertNotEqual(document_class, "partnership_register")

    def test_parse_register_subject_entity_prefers_company_clause_over_notarial_intro(self):
        segments = [
            main.DocumentSegment(
                source_file="deed.pdf",
                page=1,
                text=(
                    "NOTARIATSAKT\n"
                    "in den Räumlichkeiten der Sample Group Operations GmbH, 1000 Example City, Example Square 20/1\n"
                    "Anwesend ist Herr Magister (Fachhochschule) Jordan Example\n"
                ),
            ),
            main.DocumentSegment(
                source_file="deed.pdf",
                page=3,
                text=(
                    "ERKLÄRUNG ÜBER DIE ERRICHTUNG EINER GESELLSCHAFT MIT BESCHRÄNKTER HAFTUNG\n"
                    "Die Firma der Gesellschaft lautet: Example Advisory GmbH\n"
                    "Der Sitz der Gesellschaft ist Mödling."
                ),
            ),
        ]
        entity = main.parse_register_subject_entity(segments)
        self.assertIsNotNone(entity)
        self.assertEqual(entity.name, "Example Advisory GmbH")

    def test_parse_register_subject_entity_supports_single_line_register_ocr(self):
        segments = [
            main.DocumentSegment(
                source_file="register.pdf",
                page=1,
                text=(
                    "Handelsregister-Auszug Registernummer FL-0002.744.826-7 [Firma _ [Ref] Sitz 1] _|TB Energie Beteiligungs GmbH 1| Vaduz | "
                    "Ref [Stammkapital]"
                ),
            )
        ]
        entity = main.parse_register_subject_entity(segments)
        self.assertIsNotNone(entity)
        self.assertEqual(entity.name, "TB Energie Beteiligungs GmbH")
        self.assertEqual(entity.registration_number, "FL-0002.744.826-7")
        self.assertEqual(entity.jurisdiction, "Liechtenstein")

    def test_parse_register_subject_entity_supports_single_line_ocr_firma_capital_layout(self):
        segments = [
            main.DocumentSegment(
                source_file="synthetic_register_extract.pdf",
                page=1,
                text=(
                    "JUSTIZ FIRMENBUCH FIRMA Sample Workshop GmbH KAPITAL 1 EUR 36.000 "
                    "STICHTAG für JAHRESABSCHLUSS 31. Dezember"
                ),
            )
        ]
        entity = main.parse_register_subject_entity(segments)
        self.assertIsNotNone(entity)
        self.assertEqual(entity.name, "Sample Workshop GmbH")

    def test_extract_share_capital_prefers_first_amount_after_capital_label_in_single_line_register(self):
        segments = [
            main.DocumentSegment(
                source_file="register.pdf",
                page=1,
                text=(
                    "Handelsregister-Auszug TB Energie Beteiligungs GmbH Vaduz Stammkapital CHF 10000.00 | 1 CHF 1000.00 | "
                    "TB FüLis Management GmbH 1 | TR-Nr 10633 18.08.2025"
                ),
            )
        ]
        amount, evidence = main.extract_share_capital(segments)
        self.assertEqual(amount, 10000.0)
        self.assertIn("Stammkapital", evidence or "")

    def test_extract_shareholder_contributions_supports_single_line_register_grid(self):
        segments = [
            main.DocumentSegment(
                source_file="register.pdf",
                page=1,
                text=(
                    "Handelsregister-Auszug Stammkapital Stammeinlage Gesellschafter | CHF 10000.00 | 1 CHF 1000.00 | "
                    "TB FüLis Management GmbH | clo RATUS Aktiengesellschaft"
                ),
            )
        ]
        contributions = main.extract_shareholder_contributions(segments)
        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0]["name"], "TB FüLis Management GmbH")
        self.assertEqual(contributions[0]["amount"], 1000.0)

    def test_classify_document_structure_prefers_corporate_register_over_trust_name_fragment(self):
        segments = [
            main.DocumentSegment(
                source_file="register.pdf",
                page=1,
                text=(
                    "Handelsregister-Auszug\n"
                    "TB Energie Beteiligungs GmbH\n"
                    "Rechtsnatur Gesellschaft mit beschränkter Haftung\n"
                    "Stammkapital CHF 10000.00\n"
                    "Gesellschafter Triple-In Tax and Trust Solutions Establishment\n"
                    "Sitz Vaduz"
                ),
            )
        ]
        document_class, reasons = main.classify_document_structure(
            filename="Handelsregisterauszug.pdf",
            pipeline="vision",
            segments=segments,
            visual_pages=[],
        )
        self.assertEqual(document_class, "corporate_register_excerpt")
        self.assertIn("commercial register headings detected", reasons)

    def test_classify_document_structure_identifies_identity_document_from_passport_markers(self):
        segments = [
            main.DocumentSegment(
                source_file="synthetic_passport.pdf",
                page=1,
                text=(
                    "Pass-Nr/Passport No. U 6825315\n"
                    "EMANUEL KAUSEL\n"
                    "P<AUTKAUSEL<<EMANUEL<<<<<<<<<<<<<<<<\n"
                    "V6825315<0AUT9703234M3206308<<<<<<<<<<<<"
                ),
            )
        ]
        document_class, reasons = main.classify_document_structure(
            filename="synthetic_passport.pdf",
            pipeline="vision",
            segments=segments,
            visual_pages=[],
        )
        self.assertEqual(document_class, "identity_document")
        self.assertTrue(reasons)

    def test_classify_document_structure_identifies_organigram_from_filename_without_text(self):
        document_class, reasons = main.classify_document_structure(
            filename="organigramm (2).pdf",
            pipeline="vision",
            segments=[],
            visual_pages=[sample_visual_page(source_file="organigramm (2).pdf", page=1)],
        )
        self.assertEqual(document_class, "organigram_or_structure_chart")
        self.assertTrue(reasons)

    def test_classify_document_structure_identifies_identity_document_from_filename_without_text(self):
        document_class, reasons = main.classify_document_structure(
            filename="Reisepass EK.pdf",
            pipeline="vision",
            segments=[],
            visual_pages=[sample_visual_page(source_file="Reisepass EK.pdf", page=1)],
        )
        self.assertEqual(document_class, "identity_document")
        self.assertIn("identity document terminology detected in filename", reasons)

    def test_is_organigram_like_document_uses_relationship_shape_without_chart_text(self):
        relationships = [
            sample_relationship(
                relationship_id="rel-1",
                from_entity_name="Example Family Foundation",
                to_entity_name="Sample Group Holding GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-2",
                from_entity_name="Sample Group Holding GmbH",
                to_entity_name="Sample Group Operations GmbH",
                relationship_type="owns",
                ownership_percent=93.93,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-3",
                from_entity_name="Example Projects GmbH",
                to_entity_name="Sample Group Operations GmbH",
                relationship_type="owns",
                ownership_percent=6.07,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-4",
                from_entity_name="Nemat David Farrokhnia",
                to_entity_name="Example Family Foundation",
                relationship_type="foundation_board_member_of",
                ownership_percent=None,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-5",
                from_entity_name="Werner Faymann",
                to_entity_name="Example Projects GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-6",
                from_entity_name="Jamie Example",
                to_entity_name="Example Projects GmbH",
                relationship_type="director_of",
                ownership_percent=None,
                evidence_text="",
            ),
        ]

        self.assertTrue(_is_organigram_like_document([], relationships))

    def test_condense_organigram_graph_keeps_primary_ownership_component(self):
        entities = [
            sample_entity(entity_id="foundation-1", entity_type="foundation", name="Example Family Foundation", canonical_name="acf privatstiftung"),
            sample_entity(entity_id="company-1", name="Sample Group Holding GmbH", canonical_name="sample group holding gmbh", registration_number="FN 521915y"),
            sample_entity(entity_id="company-2", name="Sample Group Operations GmbH", canonical_name="sample group operations gmbh", registration_number="FN 301503m"),
            sample_entity(entity_id="company-3", name="Example Projects GmbH", canonical_name="4pro projektmanagement und kommunikationsgmbh", registration_number="FN 457156p"),
            sample_entity(entity_id="company-4", name="Development Partner Co-Investment S.a r.l.", canonical_name="development partner co investment s a r l"),
            sample_entity(entity_id="company-5", name="Virtus Beteiligungs GmbH", canonical_name="virtus beteiligungs gmbh"),
            sample_entity(entity_id="person-1", entity_type="person", name="Nemat David Farrokhnia", canonical_name="nemat david farrokhnia", jurisdiction=None),
            sample_entity(entity_id="person-2", entity_type="person", name="Werner Faymann", canonical_name="werner faymann", jurisdiction=None),
        ]
        relationships = [
            sample_relationship(
                relationship_id="rel-1",
                from_entity_name="Example Family Foundation",
                to_entity_name="Sample Group Holding GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-2",
                from_entity_name="Sample Group Holding GmbH",
                to_entity_name="Sample Group Operations GmbH",
                relationship_type="owns",
                ownership_percent=93.93,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-3",
                from_entity_name="Example Projects GmbH",
                to_entity_name="Sample Group Operations GmbH",
                relationship_type="owns",
                ownership_percent=6.07,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-4",
                from_entity_name="Virtus Beteiligungs GmbH",
                to_entity_name="Development Partner Co-Investment S.a r.l.",
                relationship_type="owns",
                ownership_percent=100.0,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-5",
                from_entity_name="Nemat David Farrokhnia",
                to_entity_name="Example Family Foundation",
                relationship_type="foundation_board_member_of",
                ownership_percent=None,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-6",
                from_entity_name="Werner Faymann",
                to_entity_name="Example Projects GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
                evidence_text="",
            ),
        ]

        condensed_entities, condensed_relationships, target_name = _condense_organigram_graph(entities, relationships, [])

        self.assertEqual(target_name, "Sample Group Operations GmbH")
        self.assertIn(
            ("Example Family Foundation", "Sample Group Holding GmbH", "owns"),
            {(rel.from_entity_name, rel.to_entity_name, rel.relationship_type) for rel in condensed_relationships},
        )
        self.assertIn(
            "Development Partner Co-Investment S.a r.l.",
            {entity.name for entity in condensed_entities},
        )
        self.assertNotIn(
            ("Virtus Beteiligungs GmbH", "Development Partner Co-Investment S.a r.l.", "owns"),
            {(rel.from_entity_name, rel.to_entity_name, rel.relationship_type) for rel in condensed_relationships},
        )

    def test_condense_organigram_graph_preserves_additional_company_entities_without_weak_edges(self):
        entities = [
            sample_entity(entity_id="company-1", name="Target GmbH", canonical_name="target gmbh", registration_number="FN 100000a"),
            sample_entity(entity_id="company-2", name="Holding GmbH", canonical_name="holding gmbh", registration_number="FN 100000b"),
            sample_entity(entity_id="company-3", name="Minority GmbH", canonical_name="minority gmbh", registration_number="FN 100000c"),
            sample_entity(entity_id="company-4", name="Detached Project GmbH", canonical_name="detached project gmbh", registration_number="FN 100000d"),
            sample_entity(entity_id="person-1", entity_type="person", name="Alice Example", canonical_name="alice example", jurisdiction=None),
        ]
        relationships = [
            sample_relationship(
                relationship_id="rel-1",
                from_entity_name="Holding GmbH",
                to_entity_name="Target GmbH",
                relationship_type="owns",
                ownership_percent=90.0,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-2",
                from_entity_name="Minority GmbH",
                to_entity_name="Target GmbH",
                relationship_type="owns",
                ownership_percent=10.0,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-3",
                from_entity_name="Alice Example",
                to_entity_name="Target GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
                evidence_text="",
            ),
        ]

        condensed_entities, condensed_relationships, _target_name = _condense_organigram_graph(
            entities,
            relationships,
            [main.DocumentSegment(source_file="synthetic_structure_chart.pdf", page=1, text="")],
        )

        self.assertIn("Detached Project GmbH", {entity.name for entity in condensed_entities})
        self.assertEqual(
            {
                ("Holding GmbH", "Target GmbH", "owns"),
                ("Minority GmbH", "Target GmbH", "owns"),
                ("Alice Example", "Target GmbH", "managing_director_of"),
            },
            {(rel.from_entity_name, rel.to_entity_name, rel.relationship_type) for rel in condensed_relationships},
        )

    def test_condense_organigram_graph_uses_filename_hint_for_group_target(self):
        entities = [
            sample_entity(entity_id="company-1", name="Sample Group Operations GmbH", canonical_name="sample group operations gmbh", registration_number="FN 301503m"),
            sample_entity(entity_id="company-2", name="Development Partner Co-Investment S.a r.l.", canonical_name="development partner co investment s a r l"),
            sample_entity(entity_id="person-1", entity_type="person", name="Nemat David Farrokhnia", canonical_name="nemat david farrokhnia", jurisdiction=None),
            sample_entity(entity_id="person-2", entity_type="person", name="Markus Example", canonical_name="markus example", jurisdiction=None),
        ]
        relationships = [
            sample_relationship(
                relationship_id="rel-1",
                from_entity_name="Nemat David Farrokhnia",
                to_entity_name="Sample Group Operations GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
                evidence_text="",
            ),
            sample_relationship(
                relationship_id="rel-2",
                from_entity_name="Markus Example",
                to_entity_name="Development Partner Co-Investment S.a r.l.",
                relationship_type="managing_director_of",
                ownership_percent=None,
                evidence_text="",
            ),
        ]
        segments = [main.DocumentSegment(source_file="synthetic_group_structure.pdf", page=1, text="")]

        condensed_entities, _condensed_relationships, target_name = _condense_organigram_graph(entities, relationships, segments)

        self.assertEqual(target_name, "Sample Group Operations GmbH")
        self.assertIn("Sample Group Operations GmbH", {entity.name for entity in condensed_entities})

    def test_build_deterministic_document_facts_extracts_passport_holder_and_document(self):
        segments = [
            main.DocumentSegment(
                source_file="synthetic_passport.pdf",
                page=1,
                text=(
                    "Pass-Nr/Passport No. U 6825315 EMANUEL KAUSEL OSTERREICH "
                    "P<AUTKAUSEL<<EMANUEL<<<<<<<<<<<<<<<< "
                    "V6825315<0AUT9703234M3206308<<<<<<<<<<<< "
                    "MAGISTRAT MBA 18/19 WIEN"
                ),
            )
        ]
        plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="identity_document",
            decision_trace=["identity document markers or MRZ detected"],
        )
        result, sufficient, notes = main.build_deterministic_document_facts(plan)
        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        entity_names = {entity.name for entity in result.entities}
        self.assertIn("EMANUEL KAUSEL", entity_names)
        self.assertTrue(any("Passport U6825315" in name for name in entity_names))
        self.assertEqual(result.relationships, [])

    def test_build_deterministic_document_facts_prefers_clean_visible_passport_name_over_noisy_mrz(self):
        segments = [
            main.DocumentSegment(
                source_file="reisepass_ek.pdf",
                page=1,
                text=(
                    "Pass-Nr/Passport No. U 6825315 EMANUEL KAUSEL OSTERREICH\n"
                    "P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<\n"
                    "U6825315<0AUT9703234M3206308<<<<<<<<<<<<<<08\n"
                    "MAGISTRAT MBA 18/19 WIEN"
                ),
            )
        ]
        plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="identity_document",
            decision_trace=["identity document markers or MRZ detected"],
        )

        result, sufficient, _notes = main.build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        person_entities = [entity for entity in result.entities if entity.entity_type == "person"]
        self.assertEqual(len(person_entities), 1)
        self.assertEqual(person_entities[0].name, "EMANUEL KAUSEL")
        self.assertNotIn("ESSLEEIESESSELSEE", person_entities[0].name)

    def test_build_deterministic_document_facts_filters_suspicious_mrz_middle_token_without_visible_name(self):
        segments = [
            main.DocumentSegment(
                source_file="reisepass_mrz_only.pdf",
                page=1,
                text=(
                    "P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<\n"
                    "U6825315<0AUT9703234M3206308<<<<<<<<<<<<<<08"
                ),
            )
        ]
        plan = main.FileIngestionPlan(
            pipeline="vision",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="identity_document",
            decision_trace=["identity document markers or MRZ detected"],
        )

        result, sufficient, _notes = main.build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        person_entities = [entity for entity in result.entities if entity.entity_type == "person"]
        self.assertEqual(len(person_entities), 1)
        self.assertEqual(person_entities[0].name, "EMANUEL KAUSEL")
        self.assertNotIn("ESSLEEIESESSELSEE", person_entities[0].name)

    def test_build_identity_response_payload_prefers_clean_visible_name_over_noisy_identity_entity(self):
        entities = [
            sample_entity(
                entity_id="person-1",
                entity_type="person",
                name="EMANUEL ESSLEEIESESSELSEE KAUSEL",
                canonical_name="emanuel essleeiesesselsee kausel",
                jurisdiction="AUT",
                page=1,
                evidence_text=(
                    "Pass-Nr/Passport No. U 6825315 EMANUEL KAUSEL OSTERREICH\n"
                    "P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<\n"
                    "U6825315<0AUT9703234M3206308<<<<<<<<<<<<<<08"
                ),
            ),
            sample_entity(
                entity_id="document-1",
                entity_type="document",
                name="Austrian Passport U6825315, exp. 30.06.2032",
                canonical_name="austrian passport u6825315 exp 30 06 2032",
                jurisdiction="AUT",
                page=1,
                registration_number="U6825315",
                evidence_text="Pass-Nr/Passport No. U 6825315",
            ),
        ]

        payload = build_identity_response_payload(entities, [])

        self.assertEqual(payload["holders"][0]["name"], "EMANUEL KAUSEL")
        self.assertEqual(payload["holders"][0]["canonical_name"], "emanuel kausel")

    def test_build_identity_response_payload_uses_supporting_segment_text_for_clean_holder_name(self):
        entities = [
            sample_entity(
                entity_id="person-1",
                entity_type="person",
                name="EMANUEL ESSLEEIESESSELSEE KAUSEL",
                canonical_name="emanuel essleeiesesselsee kausel",
                jurisdiction="AUT",
                page=1,
                evidence_text="P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<",
            ),
            sample_entity(
                entity_id="document-1",
                entity_type="document",
                name="Austrian Passport U6825315, exp. 30.06.2032",
                canonical_name="austrian passport u6825315 exp 30 06 2032",
                jurisdiction="AUT",
                page=1,
                registration_number="U6825315",
                evidence_text="Pass-Nr/Passport No. U 6825315",
            ),
        ]

        payload = build_identity_response_payload(
            entities,
            [],
            supporting_texts=[
                "Pass-Nr/Passport No. U 6825315 EMANUEL KAUSEL OSTERREICH",
                "MAGISTRAT MBA 18/19 WIEN",
            ],
        )

        self.assertEqual(payload["holders"][0]["name"], "EMANUEL KAUSEL")
        self.assertEqual(payload["holders"][0]["canonical_name"], "emanuel kausel")

    def test_build_identity_response_payload_downgrades_quality_for_suspected_ocr_name_noise(self):
        entities = [
            sample_entity(
                entity_id="person-1",
                entity_type="person",
                name="EMANUEL ESSLEEIESESSELSEE KAUSEL",
                canonical_name="emanuel essleeiesesselsee kausel",
                jurisdiction="AUT",
                page=1,
                evidence_text="P<AUTKAUSEL<<EMANUEL<ESSLEEIESESSELSEE<<<<<<<<<<<<",
            ),
            sample_entity(
                entity_id="document-1",
                entity_type="document",
                name="Austrian Passport U6825315, exp. 30.06.2032",
                canonical_name="austrian passport u6825315 exp 30 06 2032",
                jurisdiction="AUT",
                page=1,
                registration_number="U6825315",
                evidence_text="Pass-Nr/Passport No. U 6825315",
            ),
        ]

        payload = build_identity_response_payload(entities, [])

        self.assertEqual(payload["confidence"], "low")
        self.assertEqual(payload["evidence_strength"], "weak")
        self.assertEqual(payload["evidence_coverage"], "partial")
        self.assertIn("identity_holder_name:ocr_suspected", payload["ambiguity_flags"])

    def test_prepare_segments_for_llm_minimizes_structured_document_under_privacy_mode(self):
        original_value = main.PRIVACY_STRICT_MINIMIZATION
        main.PRIVACY_STRICT_MINIMIZATION = True
        try:
            segments = [
                main.DocumentSegment(source_file="register.pdf", page=1, text="FIRMA\nTarget GmbH\nRECHTSFORM\nGesellschaft mit beschraenkter Haftung"),
                main.DocumentSegment(source_file="register.pdf", page=2, text="GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\nAlice Example EUR 12.000"),
                main.DocumentSegment(source_file="register.pdf", page=3, text="Meldebestaetigung\nWohnadresse Musterstrasse 1"),
            ]
            minimized = main.prepare_segments_for_llm(segments, document_class="share_capital_table")
        finally:
            main.PRIVACY_STRICT_MINIMIZATION = original_value

        self.assertLessEqual(len(minimized), len(segments))
        self.assertTrue(any("GESELLSCHAFTER" in segment.text for segment in minimized))

    def test_prepare_segments_for_llm_excludes_identity_and_residency_content_for_ownership_task(self):
        original_value = main.PRIVACY_STRICT_MINIMIZATION
        main.PRIVACY_STRICT_MINIMIZATION = True
        try:
            segments = [
                main.DocumentSegment(source_file="mixed.pdf", page=1, text="FIRMA\nTarget GmbH\nGESCHAEFTSANSCHRIFT\nExample Street 2"),
                main.DocumentSegment(source_file="mixed.pdf", page=2, text="GESELLSCHAFTER/IN STAMMEINLAGE\nAlex Example EUR 12.000"),
                main.DocumentSegment(
                    source_file="mixed.pdf",
                    page=3,
                    text="Pass-Nr/Passport No. X1234567\nJORDAN EXAMPLE\nP<AUTEXAMPLE<<JORDAN<<<<",
                ),
                main.DocumentSegment(
                    source_file="mixed.pdf",
                    page=4,
                    text="Meldebestaetigung\nWohnadresse Example Lane 8\nResidence registration",
                ),
            ]
            minimized = main.prepare_segments_for_llm(segments, document_class="share_capital_table")
        finally:
            main.PRIVACY_STRICT_MINIMIZATION = original_value

        minimized_text = "\n".join(segment.text for segment in minimized)
        pages = {segment.page for segment in minimized}
        self.assertIn("GESELLSCHAFTER", minimized_text)
        self.assertIn("FIRMA", minimized_text)
        self.assertNotIn("Passport No", minimized_text)
        self.assertNotIn("Meldebestaetigung", minimized_text)
        self.assertEqual(pages, {1, 2})

    def test_prepare_visual_pages_for_llm_excludes_identity_page_for_ownership_task(self):
        original_value = main.PRIVACY_STRICT_MINIMIZATION
        main.PRIVACY_STRICT_MINIMIZATION = True
        try:
            segments = [
                main.DocumentSegment(source_file="mixed.pdf", page=1, text="FIRMA\nTarget GmbH"),
                main.DocumentSegment(source_file="mixed.pdf", page=2, text="GESELLSCHAFTER/IN STAMMEINLAGE\nAlex Example EUR 12.000"),
                main.DocumentSegment(source_file="mixed.pdf", page=3, text="Passport No. X1234567\nJORDAN EXAMPLE"),
            ]
            minimized_segments = main.prepare_segments_for_llm(segments, document_class="share_capital_table")
            visual_pages = [
                sample_visual_page(source_file="mixed.pdf", page=1),
                sample_visual_page(source_file="mixed.pdf", page=2),
                sample_visual_page(source_file="mixed.pdf", page=3),
            ]
            selected = main.prepare_visual_pages_for_llm(
                visual_pages=visual_pages,
                segments=segments,
                llm_segments=minimized_segments,
                document_class="share_capital_table",
            )
        finally:
            main.PRIVACY_STRICT_MINIMIZATION = original_value

        self.assertEqual([page.page for page in selected], [1, 2])

    def test_prepare_visual_pages_for_llm_tiles_organigram_pages(self):
        original_value = main.PRIVACY_STRICT_MINIMIZATION
        main.PRIVACY_STRICT_MINIMIZATION = True
        try:
            raw = make_noisy_png_bytes(width=900, height=900)
            tiled_source = main.build_visual_page_from_image(raw, "organigramm.png")
            selected = main.prepare_visual_pages_for_llm(
                visual_pages=[tiled_source],
                segments=[],
                llm_segments=[],
                document_class="organigram_or_structure_chart",
            )
        finally:
            main.PRIVACY_STRICT_MINIMIZATION = original_value

        self.assertGreaterEqual(len(selected), 6)
        self.assertTrue(all(page.page == 1 for page in selected))
        self.assertTrue(all(page.data_url.startswith("data:image/") for page in selected))

    def test_prepare_visual_pages_for_llm_limits_multi_page_organigram_to_best_source_page(self):
        original_value = main.PRIVACY_STRICT_MINIMIZATION
        main.PRIVACY_STRICT_MINIMIZATION = True
        try:
            segments = [
                main.DocumentSegment(source_file="chart.pdf", page=1, text="Overview"),
                main.DocumentSegment(source_file="chart.pdf", page=2, text="IMFARR 75% NFL Capital Partners S.à r.l.\nSN 25%"),
                main.DocumentSegment(source_file="chart.pdf", page=3, text="Legend"),
            ]
            visual_pages = [
                sample_visual_page(source_file="chart.pdf", page=1),
                sample_visual_page(source_file="chart.pdf", page=2),
                sample_visual_page(source_file="chart.pdf", page=3),
            ]
            selected = main.prepare_visual_pages_for_llm(
                visual_pages=visual_pages,
                segments=segments,
                llm_segments=segments,
                document_class="organigram_or_structure_chart",
            )
        finally:
            main.PRIVACY_STRICT_MINIMIZATION = original_value

        self.assertGreaterEqual(len(selected), 1)
        self.assertLessEqual(len(selected), 6)
        self.assertTrue(all(page.page == 2 for page in selected))

    def test_build_upstream_task_profile_uses_chart_specific_timeout_profile(self):
        profile = extraction_service_module._build_upstream_task_profile(
            pipeline="vision",
            strategy="single_call",
            has_visual_pages=True,
            document_class="organigram_or_structure_chart",
        )

        self.assertEqual(profile["timeout_profile"], "multimodal_chart_async")
        self.assertEqual(profile["execution_mode"], "sequential_chart_tiles")
        self.assertGreaterEqual(profile["timeout_seconds"], 140)

    def test_build_single_call_input_never_forwards_source_filename(self):
        original_value = main.OPENAI_INCLUDE_SOURCE_METADATA
        main.OPENAI_INCLUDE_SOURCE_METADATA = True
        try:
            payload = main.build_single_call_input(
                [main.DocumentSegment(source_file="secret-register.pdf", page=2, text="GESELLSCHAFTER\nAlex Example EUR 12.000")],
                document_class="share_capital_table",
            )
        finally:
            main.OPENAI_INCLUDE_SOURCE_METADATA = original_value

        self.assertNotIn("secret-register.pdf", payload)
        self.assertIn("document_class: share_capital_table", payload)
        self.assertIn("Relevant content only", payload)

    def test_build_openai_input_parts_never_forwards_source_filename(self):
        original_value = main.OPENAI_INCLUDE_SOURCE_METADATA
        main.OPENAI_INCLUDE_SOURCE_METADATA = True
        try:
            payload = main.build_openai_input_parts(
                text_input="hello world",
                visual_pages=[sample_visual_page(source_file="secret-passport.pdf", page=2)],
            )
        finally:
            main.OPENAI_INCLUDE_SOURCE_METADATA = original_value

        text_parts = [part["text"] for part in payload[0]["content"] if part["type"] == "input_text"]
        joined = "\n".join(text_parts)
        self.assertNotIn("secret-passport.pdf", joined)
        self.assertIn("page: 2", joined)

    def test_extract_payload_from_uploads_parser_sufficient_skips_single_call_payload_building(self):
        fixture_path = Path(__file__).resolve().parent / "fixtures" / "synthetic_inputs" / "capital_company_register.txt"
        file_payload = main.UploadedFilePayload(
            filename=fixture_path.name,
            content_type="text/plain",
            raw=fixture_path.read_bytes(),
        )
        self.default_patches[0].stop()
        try:
            with patch.object(main, "build_single_call_input", side_effect=AssertionError("LLM payload should not be built")):
                payload = asyncio.run(main.extract_payload_from_uploads([file_payload]))
        finally:
            self.default_patches[0].start()

        self.assertEqual(payload["ubo_analysis"]["target_entity"], "Sample Holdings GmbH")

    def test_build_deterministic_document_facts_extracts_register_subject_and_shareholders(self):
        segments = [
            main.DocumentSegment(
                source_file="register.pdf",
                page=1,
                text=(
                    "FIRMA\nSample Workshop GmbH\nRECHTSFORM\nGesellschaft mit beschraenkter Haftung\n"
                    "GESCHAEFTSANSCHRIFT\nSample Street 1, 1010 Example City\nGESCHAEFTSFUEHRER/IN\n"
                    "Casey Example, geb. 30.06.1997"
                ),
            ),
            main.DocumentSegment(
                source_file="register.pdf",
                page=2,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Northwind Sample Holdings GmbH EUR 12.000\n"
                    "B Sample Film Holding GmbH EUR 12.000\n"
                    "C Casey Example, geb. 30.06.1997 EUR 12.000\n"
                    "KAPITAL EUR 36.000"
                ),
            ),
        ]
        plan = main.FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="share_capital_table",
            decision_trace=["shareholder contribution markers detected"],
        )
        result, sufficient, notes = main.build_deterministic_document_facts(plan)
        self.assertTrue(sufficient)
        self.assertIsNotNone(result)
        entity_names = {entity.name for entity in result.entities}
        relationship_types = {(rel.from_entity_name, rel.to_entity_name, rel.relationship_type) for rel in result.relationships}
        self.assertIn("Sample Workshop GmbH", entity_names)
        self.assertIn("Sample Street 1, 1010 Example City", entity_names)
        self.assertIn(("Casey Example", "Sample Workshop GmbH", "managing_director_of"), relationship_types)
        self.assertTrue(any("geb. 30.06.1997" in relationship.evidence_text for relationship in result.relationships))
        self.assertIn(("Northwind Sample Holdings GmbH", "Sample Workshop GmbH", "owns"), relationship_types)
        self.assertEqual(notes, [])

    def test_build_deterministic_document_facts_extracts_partnership_roles(self):
        segments = [
            main.DocumentSegment(
                source_file="kg.pdf",
                page=1,
                text=(
                    "Sample Trade GmbH & Co KG\nRECHTSFORM\nKommanditgesellschaft\n"
                    "UNBESCHRAENKT HAFTENDE/R GESELLSCHAFTER/IN\nCompass Verwaltungs GmbH\n"
                    "KOMMANDITIST/IN HAFTSUMME\nA Taylor Example EUR 80\n"
                    "B Jordan Sample EUR 80"
                ),
            )
        ]
        plan = main.FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="partnership_register",
            decision_trace=["partnership register markers detected"],
        )
        result, sufficient, _notes = main.build_deterministic_document_facts(plan)
        self.assertTrue(sufficient)
        self.assertIsNotNone(result)
        relationship_types = {(rel.from_entity_name, rel.relationship_type) for rel in result.relationships}
        self.assertIn(("Compass Verwaltungs GmbH", "general_partner_of"), relationship_types)
        self.assertIn(("Taylor Example", "limited_partner_of"), relationship_types)

    def test_build_deterministic_document_facts_ignores_register_admin_lines_in_partnership_excerpt(self):
        segments = [
            main.DocumentSegment(
                source_file="kg.pdf",
                page=1,
                text=(
                    "FIRMA\n"
                    "2 Sample Trade GmbH & Co KG\n"
                    "GESCHÄFTSANSCHRIFT\n"
                    "1 Example Quay 130/2\n"
                    "1000 Example City\n"
                    "GESCHÄFTSZWEIG\n"
                    "1 Handelsgewerbe\n"
                    "UNBESCHRÄNKT HAFTENDE/R GESELLSCHAFTER/IN\n"
                    "A Compass Verwaltungs GmbH\n"
                    "1 vertritt seit 11.12.2019 selbständig\n"
                    "KOMMANDITIST/IN HAFTSUMME\n"
                    "B Taylor Example, geb. 24.05.1985\n"
                    "1 ...................................................... EUR 80\n"
                    "C Jordan Sample, geb. 27.05.1984\n"
                    "1 ...................................................... EUR 80\n"
                    "D Avery Sample, geb. 02.02.1982\n"
                    "1 ...................................................... EUR 80\n"
                ),
            )
        ]
        plan = main.FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="partnership_register",
            decision_trace=["partnership register markers detected"],
        )

        result, sufficient, notes = main.build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertIsNotNone(result)
        entity_names = {entity.name for entity in result.entities}
        relationship_sources = {rel.from_entity_name for rel in result.relationships}
        relationship_pairs = {(rel.from_entity_name, rel.relationship_type) for rel in result.relationships}

        self.assertIn("Sample Trade GmbH & Co KG", entity_names)
        self.assertIn("Example Quay 130/2, 1000 Example City", entity_names)
        self.assertNotIn("2 Sample Trade GmbH & Co KG", entity_names)
        self.assertNotIn("1 Example Quay 130/2, 1000 Example City, GESCHÄFTSZWEIG", entity_names)
        self.assertNotIn("1 vertritt seit 11.12.2019 selbständig", relationship_sources)
        self.assertNotIn("1 ......................................................", relationship_sources)
        self.assertIn(("Compass Verwaltungs GmbH", "general_partner_of"), relationship_pairs)
        self.assertIn(("Taylor Example, geb. 24.05.1985", "limited_partner_of"), relationship_pairs)
        self.assertTrue(notes)

    def test_route_uploaded_file_limits_visual_pdf_pages_to_max(self):
        inspection = main.PdfInspectionResult(
            text_segments=[],
            total_text_chars=10,
            page_count=25,
            low_text_pages=list(range(1, 26)),
            substantial_text_pages=[],
            pipeline="vision",
        )
        with patch.object(main, "inspect_pdf_character", return_value=inspection):
            with patch.object(
                main,
                "render_pdf_pages_to_images",
                return_value=[sample_visual_page(source_file="doc.pdf", page=1)],
            ) as render_mock:
                plan = main.route_uploaded_file(b"%PDF", "doc.pdf", "application/pdf")
        self.assertEqual(plan.pipeline, "vision")
        render_mock.assert_called_once()
        rendered_pages = render_mock.call_args.args[2]
        self.assertEqual(len(rendered_pages), main.MAX_VISUAL_PAGES_VISION)

    def test_process_single_document_call_batches_visual_pages_for_hybrid_input(self):
        captured_calls = []

        async def fake_retry_openai_call(**kwargs):
            captured_calls.append(kwargs)
            return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

        self.default_patches[1].stop()
        try:
            with patch.object(main, "retry_openai_call", fake_retry_openai_call):
                main.asyncio.run(
                    main.process_single_document_call(
                        [main.DocumentSegment(source_file="doc.pdf", page=1, text="Ownership summary")],
                        [sample_visual_page(page=index + 1) for index in range(main.MAX_VISUAL_PAGES_PER_CALL + 2)],
                    )
                )
        finally:
            self.default_patches[1].start()

        self.assertEqual(len(captured_calls), 2)
        first_payload = captured_calls[0]["input_payload"][0]["content"]
        second_payload = captured_calls[1]["input_payload"][0]["content"]
        self.assertEqual(len([part for part in first_payload if part["type"] == "input_image"]), main.MAX_VISUAL_PAGES_PER_CALL)
        self.assertEqual(len([part for part in second_payload if part["type"] == "input_image"]), 2)

    def test_process_single_document_call_uses_vision_prompt_for_visual_only_input(self):
        captured = {}

        async def fake_retry_openai_call(**kwargs):
            captured.update(kwargs)
            return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

        self.default_patches[1].stop()
        try:
            with patch.object(main, "retry_openai_call", fake_retry_openai_call):
                result = main.asyncio.run(main.process_single_document_call([], [sample_visual_page(page=1)]))
        finally:
            self.default_patches[1].start()

        self.assertEqual(result.entities, [])
        self.assertEqual(captured["instructions"], main.VISION_EXTRACTION_PROMPT)
        self.assertIsInstance(captured["input_payload"], list)

    def test_process_single_document_call_batches_vision_pages_one_by_one_by_default(self):
        captured_calls = []

        async def fake_retry_openai_call(**kwargs):
            captured_calls.append(kwargs)
            return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

        self.default_patches[1].stop()
        try:
            with patch.object(main, "retry_openai_call", fake_retry_openai_call):
                main.asyncio.run(
                    main.process_single_document_call(
                        [],
                        [sample_visual_page(page=1), sample_visual_page(page=2)],
                    )
                )
        finally:
            self.default_patches[1].start()

        self.assertEqual(len(captured_calls), 2)
        for call in captured_calls:
            image_parts = [part for part in call["input_payload"][0]["content"] if part["type"] == "input_image"]
            self.assertEqual(len(image_parts), 1)

    def test_adaptive_chunking_uses_small_overlap_and_preserves_provenance(self):
        segments = [
            main.DocumentSegment(source_file="doc.pdf", page=1, text="Alice owns 75% of Acme GmbH.\n" * 30),
            main.DocumentSegment(source_file="doc.pdf", page=2, text="Bob controls Acme Holding GmbH.\n" * 30),
        ]
        chunks = main.adaptive_chunk_segments(segments, target_chars=3000, max_chars=4500, overlap_chars=150)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertLessEqual(max(len(chunk.text) for chunk in chunks), 4500)
        self.assertTrue(all(chunk.source_file == "doc.pdf" for chunk in chunks))
        self.assertTrue(all(chunk.page in {1, 2} for chunk in chunks))

    def test_duplicate_chunk_suppression(self):
        chunks = [
            main.DocumentChunk(source_file="doc.pdf", page=1, text="Alice owns 75% of Acme GmbH."),
            main.DocumentChunk(source_file="doc.pdf", page=1, text=" Alice   owns 75% of Acme GmbH. "),
        ]
        deduped = main.dedupe_chunks(chunks)
        self.assertEqual(len(deduped), 1)

    def test_openai_schema_marks_nullable_fields_as_required(self):
        schema = main.build_json_schema(ChunkExtractionResult, "chunk_extraction_result")["schema"]
        entity_schema = schema["$defs"]["Entity"]
        self.assertIn("jurisdiction", entity_schema["required"])
        self.assertIn("registration_number", entity_schema["required"])
        self.assertNotIn("default", entity_schema["properties"]["jurisdiction"])

    def test_response_payload_uses_frontend_contract_only(self):
        payload = main.build_response_payload(
            FinalUBOResult.model_validate(awaitable_final_payload()),
            public_id_key=b"synthetic-frontend-contract-key",
        )
        entity_ids = {entity["name"]: entity["id"] for entity in payload["entities"]}
        self.assertRegex(entity_ids["Acme GmbH"], r"^entity_company_[0-9a-f]{24}$")
        self.assertRegex(entity_ids["Alice Example"], r"^entity_person_[0-9a-f]{24}$")
        self.assertEqual(payload["entities"][0]["type"], "company")
        self.assertEqual(payload["entities"][0]["display_name"], "Acme GmbH")
        self.assertNotIn("entity_id", payload["entities"][0])
        self.assertNotIn("entity_type", payload["entities"][0])
        self.assertTrue(payload["relationships"][0]["id"].startswith("relationship_owns_"))
        self.assertEqual(payload["relationships"][0]["from"], "Alice Example")
        self.assertEqual(payload["relationships"][0]["to"], "Acme GmbH")
        self.assertEqual(payload["relationships"][0]["from_entity_id"], entity_ids["Alice Example"])
        self.assertEqual(payload["relationships"][0]["to_entity_id"], entity_ids["Acme GmbH"])
        self.assertEqual(payload["relationships"][0]["type"], "owns")
        self.assertTrue(payload["relationships"][0]["is_structural"])
        self.assertEqual(payload["relationships"][0]["resolution_status"], "resolved")
        self.assertEqual(payload["relationships"][0]["resolution_confidence"], "high")
        self.assertNotIn("relationship_id", payload["relationships"][0])
        self.assertNotIn("from_entity_name", payload["relationships"][0])
        self.assertNotIn("to_entity_name", payload["relationships"][0])
        self.assertNotIn("relationship_type", payload["relationships"][0])
        self.assertEqual(payload["graph"]["target_entity_id"], entity_ids["Acme GmbH"])
        self.assertEqual(payload["graph"]["target_resolution_status"], "resolved")
        self.assertEqual(payload["graph"]["graph_type"], "ownership")
        self.assertEqual(payload["graph"]["entity_resolution_confidence"], "high")
        self.assertEqual(payload["graph"]["relationship_resolution_confidence"], "high")

    def test_response_payload_includes_consistent_opaque_ubo_entity_ids(self):
        result = FinalUBOResult.model_validate(
            {
                "entities": [
                    sample_entity(entity_id="company-1", name="Acme GmbH").model_dump(mode="json"),
                    sample_entity(entity_id="person-1", entity_type="person", name="Alice Example").model_dump(mode="json"),
                ],
                "relationships": [
                    sample_relationship(
                        relationship_id="rel-1",
                        from_entity_name="Alice Example",
                        to_entity_name="Acme GmbH",
                        relationship_type="owns",
                        ownership_percent=100.0,
                    ).model_dump(mode="json")
                ],
                "ubo_analysis": {
                    "target_entity": "Acme GmbH",
                    "ubo_list": [
                        {
                            "person_name": "Alice Example",
                            "canonical_name": "alice example",
                            "total_effective_ownership_percent": 100.0,
                            "control_basis": ["direct_ownership"],
                            "chains": ["Alice Example -> Acme GmbH"],
                            "is_fallback_ubo": False,
                            "confidence": "high",
                        }
                    ],
                    "ownership_ubos": [],
                    "foundation_ubos": [],
                    "control_ubos": [],
                    "fallback_ubos": [],
                    "chains": [],
                    "notes": [],
                    "unresolved_ambiguities": [],
                },
            }
        )

        payload = main.build_response_payload(
            result,
            public_id_key=b"synthetic-ubo-contract-key",
        )
        person_id = next(
            entity["id"]
            for entity in payload["entities"]
            if entity["name"] == "Alice Example"
        )
        self.assertEqual(payload["ubo_analysis"]["ubo_list"][0]["ubo_entity_id"], person_id)

    def test_response_payload_marks_non_structural_relationships_explicitly(self):
        result = FinalUBOResult.model_validate(
            {
                "entities": [
                    sample_entity(entity_id="company-1", name="Acme GmbH").model_dump(mode="json"),
                    sample_entity(
                        entity_id="address-1",
                        entity_type="address",
                        name="Example Street 1",
                        canonical_name="example street 1",
                        evidence_text="Example Street 1",
                    ).model_dump(mode="json"),
                ],
                "relationships": [
                    sample_relationship(
                        relationship_id="rel-1",
                        from_entity_name="Acme GmbH",
                        to_entity_name="Example Street 1",
                        relationship_type="registered_at",
                        ownership_percent=None,
                    ).model_dump(mode="json")
                ],
                "ubo_analysis": {"target_entity": "Acme GmbH"},
            }
        )

        payload = main.build_response_payload(result)
        self.assertFalse(payload["relationships"][0]["is_structural"])

    def test_response_payload_marks_ambiguous_target_explicitly(self):
        result = FinalUBOResult.model_validate(
            {
                "entities": [
                    sample_entity(entity_id="company-1", name="Acme GmbH", registration_number="FN 1").model_dump(mode="json"),
                    sample_entity(entity_id="company-2", name="Beta GmbH", registration_number="FN 2").model_dump(mode="json"),
                ],
                "relationships": [],
                "ubo_analysis": {"target_entity": None},
            }
        )

        payload = main.build_response_payload(result)
        self.assertIsNone(payload["graph"]["target_entity_id"])
        self.assertEqual(payload["graph"]["target_resolution_status"], "ambiguous")

    def test_response_payload_can_hide_privacy_sensitive_fields(self):
        with patch.object(main, "RESPONSE_INCLUDE_EVIDENCE_TEXT", False), patch.object(main, "RESPONSE_INCLUDE_LEGACY_IDS", False), patch.object(main, "RESPONSE_INCLUDE_SOURCE_FILE", False):
            payload = main.build_response_payload(FinalUBOResult.model_validate(awaitable_final_payload()))
        self.assertEqual(
            payload["entities"][0]["evidence_text"],
            "[evidence withheld by response policy]",
        )
        self.assertIsNone(payload["entities"][0]["legacy_id"])
        self.assertEqual(
            payload["entities"][0]["source_file"],
            "[source file withheld by response policy]",
        )
        self.assertEqual(
            payload["relationships"][0]["evidence_text"],
            "[evidence withheld by response policy]",
        )
        self.assertIsNone(payload["relationships"][0]["legacy_id"])
        self.assertEqual(
            payload["relationships"][0]["source_file"],
            "[source file withheld by response policy]",
        )
        self.assertNotIn("Alice Example owns", json.dumps(payload))
        self.assertNotIn("test.txt", json.dumps(payload))

    def test_minimize_payload_for_retention_strips_sensitive_fields_by_default(self):
        payload = main.build_response_payload(FinalUBOResult.model_validate(awaitable_final_payload()))
        minimized = main.minimize_payload_for_retention(payload)
        self.assertEqual(
            minimized["entities"][0]["evidence_text"],
            "[evidence withheld by retention policy]",
        )
        self.assertEqual(
            minimized["entities"][0]["source_file"],
            "[source file withheld by retention policy]",
        )
        self.assertIsNone(minimized["entities"][0]["legacy_id"])
        self.assertEqual(
            minimized["relationships"][0]["evidence_text"],
            "[evidence withheld by retention policy]",
        )
        self.assertEqual(
            minimized["relationships"][0]["source_file"],
            "[source file withheld by retention policy]",
        )
        self.assertIsNone(minimized["relationships"][0]["legacy_id"])

    def test_minimize_payload_for_retention_keeps_identity_quality_fields(self):
        payload = {
            "document_result_type": "identity",
            "identity_result": {
                "holders": [
                    {
                        "id": "person_1",
                        "name": "EMANUEL ESSLEEIESESSELSEE KAUSEL",
                        "canonical_name": "emanuel essleeiesesselsee kausel",
                        "jurisdiction": "AUT",
                        "page": 1,
                    }
                ],
                "documents": [
                    {
                        "id": "document_1",
                        "name": "Austrian Passport U6825315, exp. 30.06.2032",
                        "jurisdiction": "AUT",
                        "page": 1,
                    }
                ],
                "notes": [],
                "quality": {
                    "confidence": "low",
                    "degraded_mode": False,
                    "degraded_reasons": [],
                    "evidence_strength": "weak",
                    "evidence_coverage": "partial",
                    "ambiguity_flags": ["identity_holder_name:ocr_suspected"],
                },
                "confidence": "low",
                "degraded_mode": False,
                "evidence_strength": "weak",
                "evidence_coverage": "partial",
                "ambiguity_flags": ["identity_holder_name:ocr_suspected"],
            },
            "quality": {
                "confidence": "low",
                "degraded_mode": False,
                "degraded_reasons": [],
                "evidence_strength": "weak",
                "evidence_coverage": "partial",
                "ambiguity_flags": ["identity_holder_name:ocr_suspected"],
            },
            "confidence": "low",
            "degraded_mode": False,
            "evidence_strength": "weak",
            "evidence_coverage": "partial",
            "ambiguity_flags": ["identity_holder_name:ocr_suspected"],
        }

        minimized = main.minimize_payload_for_retention(payload)

        self.assertEqual(minimized["identity_result"]["quality"]["confidence"], "low")
        self.assertEqual(minimized["identity_result"]["evidence_strength"], "weak")
        self.assertEqual(minimized["identity_result"]["evidence_coverage"], "partial")
        self.assertIn("identity_holder_name:ocr_suspected", minimized["identity_result"]["ambiguity_flags"])

    def test_response_payload_produces_unique_stable_entity_ids(self):
        result = FinalUBOResult.model_validate(
            {
                "entities": [
                    sample_entity(
                        entity_id="e1",
                        name="Example GmbH",
                        canonical_name="example gmbh",
                        registration_number="FN 1",
                    ).model_dump(mode="json"),
                    sample_entity(
                        entity_id="e2",
                        name="Example GmbH",
                        canonical_name="example gmbh",
                        registration_number="FN 2",
                    ).model_dump(mode="json"),
                ],
                "relationships": [],
                "ubo_analysis": {"target_entity": None},
            }
        )
        payload = main.build_response_payload(result)
        ids = [entity["id"] for entity in payload["entities"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_response_payload_does_not_overwrite_distinct_entities_with_same_legacy_id(self):
        result = FinalUBOResult.model_validate(
            {
                "entities": [
                    sample_entity(
                        entity_id="ent_2",
                        name="Sample Workshop GmbH",
                        canonical_name="sample workshop gmbh",
                        registration_number="FN 100001 a",
                        address="Sample Street 1, 1010 Example City",
                    ).model_dump(mode="json"),
                    sample_entity(
                        entity_id="ent_2",
                        name="Sample Film Holding Variant GmbH",
                        canonical_name="sample film holding variant gmbh",
                        registration_number="FN 100003 c",
                        address="Example Park 91/2/C, 1000 Example City",
                    ).model_dump(mode="json"),
                    sample_entity(
                        entity_id="ent_5",
                        name="Northwind Sample Holdings GmbH",
                        canonical_name="northwind sample holdings gmbh",
                        registration_number="FN 100002 b",
                    ).model_dump(mode="json"),
                ],
                "relationships": [
                    sample_relationship(
                        relationship_id="r1",
                        from_entity_name="Northwind Sample Holdings GmbH",
                        to_entity_name="Sample Workshop GmbH",
                        relationship_type="owns",
                        ownership_percent=33.3333,
                    ).model_dump(mode="json"),
                    sample_relationship(
                        relationship_id="r2",
                        from_entity_name="Sample Film Holding GmbH",
                        to_entity_name="Sample Workshop GmbH",
                        relationship_type="owns",
                        ownership_percent=33.3333,
                    ).model_dump(mode="json"),
                ],
                "ubo_analysis": {"target_entity": "Sample Workshop GmbH"},
            }
        )

        payload = main.build_response_payload(result)
        entity_ids_by_name = {entity["name"]: entity["id"] for entity in payload["entities"]}

        self.assertEqual(payload["graph"]["target_entity_id"], entity_ids_by_name["Sample Workshop GmbH"])
        self.assertNotEqual(entity_ids_by_name["Sample Workshop GmbH"], entity_ids_by_name["Sample Film Holding Variant GmbH"])

        owns_targets = {rel["from"]: rel["to_entity_id"] for rel in payload["relationships"] if rel["type"] == "owns"}
        self.assertEqual(owns_targets["Northwind Sample Holdings GmbH"], entity_ids_by_name["Sample Workshop GmbH"])
        resolved_variant = next(rel for rel in payload["relationships"] if rel["legacy_id"] == "r2")
        self.assertEqual(resolved_variant["from"], "Sample Film Holding Variant GmbH")
        self.assertEqual(resolved_variant["from_entity_id"], entity_ids_by_name["Sample Film Holding Variant GmbH"])
        self.assertEqual(resolved_variant["to_entity_id"], entity_ids_by_name["Sample Workshop GmbH"])
        self.assertEqual(resolved_variant["resolution_status"], "resolved")

    def test_response_payload_never_resolves_ownership_target_to_address(self):
        result = FinalUBOResult.model_validate(
            {
                "entities": [
                    sample_entity(
                        entity_id="company-target",
                        name="Sample Workshop GmbH",
                        canonical_name="sample workshop gmbh",
                        registration_number="FN 100001 a",
                        address="Sample Street 1, 1010 Example City",
                    ).model_dump(mode="json"),
                    sample_entity(
                        entity_id="company-owner",
                        name="Northwind Sample Holdings GmbH",
                        canonical_name="northwind sample holdings gmbh",
                        registration_number="FN 100002 b",
                    ).model_dump(mode="json"),
                    sample_entity(
                        entity_id="address-1",
                        entity_type="address",
                        name="Sample Street 1, 1010 Example City",
                        canonical_name="promenadegasse 53 1 1170 wien austria",
                        jurisdiction=None,
                        source_file="test.txt",
                        evidence_text="Sample Street 1, 1010 Example City",
                    ).model_dump(mode="json"),
                ],
                "relationships": [
                    sample_relationship(
                        relationship_id="r1",
                        from_entity_name="Northwind Sample Holdings GmbH",
                        to_entity_name="Sample Workshop GmbH",
                        relationship_type="owns",
                        ownership_percent=100.0,
                    ).model_dump(mode="json"),
                    sample_relationship(
                        relationship_id="r2",
                        from_entity_name="Sample Workshop GmbH",
                        to_entity_name="Sample Street 1, 1010 Example City",
                        relationship_type="registered_at",
                        ownership_percent=None,
                    ).model_dump(mode="json"),
                ],
                "ubo_analysis": {"target_entity": "Sample Workshop GmbH"},
            }
        )
        payload = main.build_response_payload(result)
        owns_edge = next(rel for rel in payload["relationships"] if rel["type"] == "owns")
        registered_edge = next(rel for rel in payload["relationships"] if rel["type"] == "registered_at")
        self.assertTrue(owns_edge["to_entity_id"].startswith("entity_company_"))
        self.assertTrue(registered_edge["to_entity_id"].startswith("entity_address_"))
        self.assertEqual(payload["graph"]["target_entity_id"], owns_edge["to_entity_id"])

    def test_repair_relationship_targets_moves_ownership_edge_off_address(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
                address="Sample Street 1, 1010 Example City",
            ),
            sample_entity(
                entity_id="company-owner",
                name="Northwind Sample Holdings GmbH",
                canonical_name="northwind sample holdings gmbh",
                registration_number="FN 100002 b",
            ),
            sample_entity(
                entity_id="address-target",
                entity_type="address",
                name="Sample Street 1, 1010 Example City",
                canonical_name="promenadegasse 53 1 1170 wien austria",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Sample Street 1, 1010 Example City",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Northwind Sample Holdings GmbH",
                to_entity_name="Sample Street 1, 1010 Example City",
                relationship_type="owns",
                ownership_percent=33.3333,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Sample Workshop GmbH",
                to_entity_name="Sample Street 1, 1010 Example City",
                relationship_type="registered_at",
                ownership_percent=None,
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="Casey Example, geb. 30.06.1997",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
            ),
        ]

        repaired, repaired_keys = main.repair_relationship_targets(
            entities,
            relationships,
            share_capital=36000.0,
            contributions=[{"name": "Northwind Sample Holdings GmbH", "amount": 12000.0}],
        )

        owns_edge = next(rel for rel in repaired if rel.relationship_type == "owns")
        registered_edge = next(rel for rel in repaired if rel.relationship_type == "registered_at")
        self.assertEqual(owns_edge.to_entity_name, "Sample Workshop GmbH")
        self.assertEqual(registered_edge.to_entity_name, "Sample Street 1, 1010 Example City")
        self.assertIn(owns_edge.relationship_id, repaired_keys)

    def test_repair_relationship_targets_resolves_chart_style_company_short_forms(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="NFL Capital Partners S.à r.l.",
                canonical_name="nfl capital partners s a r l",
                registration_number="B216.672",
            ),
            sample_entity(
                entity_id="company-owner-a",
                name="IMFARR Beteiligungs GmbH",
                canonical_name="imfarr beteiligungs gmbh",
                registration_number="FN 301503m",
            ),
            sample_entity(
                entity_id="company-owner-b",
                name="SN Beteiligungen Holding AG",
                canonical_name="sn beteiligungen holding ag",
                registration_number="FN 999999x",
                confidence="medium",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="IMFARR",
                to_entity_name="NFL Capital Partners S.à r.l.",
                relationship_type="owns",
                ownership_percent=75.0,
                evidence_text="IMFARR 75% NFL Capital Partners S.à r.l.",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="SN",
                to_entity_name="NFL Capital Partners S.à r.l.",
                relationship_type="owns",
                ownership_percent=25.0,
                evidence_text="SN 25% NFL Capital Partners S.à r.l.",
            ),
        ]

        repaired, _repaired_keys = main.repair_relationship_targets(
            entities,
            relationships,
            share_capital=None,
            contributions=[],
        )

        ownership_pairs = {
            (rel.from_entity_name, rel.to_entity_name, rel.ownership_percent)
            for rel in repaired
            if rel.relationship_type == "owns"
        }
        self.assertIn(("IMFARR Beteiligungs GmbH", "NFL Capital Partners S.à r.l.", 75.0), ownership_pairs)
        self.assertIn(("SN Beteiligungen Holding AG", "NFL Capital Partners S.à r.l.", 25.0), ownership_pairs)

    def test_deduplicate_entities_merges_company_abbreviation_and_number_variants(self):
        entities = [
            sample_entity(
                entity_id="company-a",
                name="SN Bet. Holding AG",
                canonical_name="sn bet holding ag",
            ),
            sample_entity(
                entity_id="company-b",
                name="SN Beteiligungen Holding AG",
                canonical_name="sn beteiligungen holding ag",
                registration_number="FN 100001x",
            ),
            sample_entity(
                entity_id="company-c",
                name="Virtus 27 Bet. GmbH",
                canonical_name="virtus 27 bet gmbh",
            ),
            sample_entity(
                entity_id="company-d",
                name="Virtus Siebenundzwanzig Beteiligungs GmbH",
                canonical_name="virtus siebenundzwanzig beteiligungs gmbh",
                registration_number="FN 100002x",
            ),
        ]

        deduped = main.deduplicate_entities(entities)
        names = {entity.name for entity in deduped}

        self.assertIn("SN Beteiligungen Holding AG", names)
        self.assertIn("Virtus Siebenundzwanzig Beteiligungs GmbH", names)
        self.assertEqual(len(deduped), 2)

    def test_build_ownership_consistency_notes_flags_implausible_total(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
            ),
            sample_entity(
                entity_id="company-owner-a",
                name="A GmbH",
                canonical_name="a gmbh",
                registration_number="FN 1",
            ),
            sample_entity(
                entity_id="company-owner-b",
                name="B GmbH",
                canonical_name="b gmbh",
                registration_number="FN 2",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="A GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=60.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="B GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=60.0,
            ),
        ]
        notes = main.build_ownership_consistency_notes(
            entities,
            relationships,
            share_capital=100.0,
            contributions=[{"name": "A GmbH", "amount": 60.0}, {"name": "B GmbH", "amount": 60.0}],
        )
        self.assertTrue(any("exceed 100%" in note for note in notes))

    def test_resolve_shareholder_target_entity_prefers_document_subject_over_wrong_shareholder_target(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
                address="Sample Street 1, 1010 Example City",
            ),
            sample_entity(
                entity_id="company-shareholder",
                name="Northwind Sample Holdings GmbH",
                canonical_name="northwind sample holdings gmbh",
                registration_number="FN 100002 b",
            ),
            sample_entity(
                entity_id="person-1",
                entity_type="person",
                name="Casey Example, geb. 30.06.1997",
                canonical_name="casey example",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Casey Example, geb. 30.06.1997",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Casey Example, geb. 30.06.1997",
                to_entity_name="Northwind Sample Holdings GmbH",
                relationship_type="shareholder_of",
                ownership_percent=None,
                evidence_text="GESELLSCHAFTER/IN C Casey Example",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Casey Example, geb. 30.06.1997",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="managing_director_of",
                ownership_percent=None,
                evidence_text="Geschäftsführer Casey Example",
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="Sample Workshop GmbH",
                to_entity_name="Sample Street 1, 1010 Example City",
                relationship_type="registered_at",
                ownership_percent=None,
                evidence_text="Sitz Sample Street 1, 1010 Example City",
            ),
        ]

        resolved = main.resolve_shareholder_target_entity(entities, relationships)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, "Sample Workshop GmbH")

    def test_normalize_ownership_graph_prefers_explicit_percent_and_dedupes_pair(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
            ),
            sample_entity(
                entity_id="company-owner",
                name="Northwind Sample Holdings GmbH",
                canonical_name="northwind sample holdings gmbh",
                registration_number="FN 100002 b",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Northwind Sample Holdings GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=33.3333,
                evidence_text="Gesellschafter: Northwind Sample Holdings GmbH mit 33,3333 %",
                confidence="medium",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Northwind Sample Holdings GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=33.0,
                evidence_text="Stammeinlage EUR 12.000",
                confidence="high",
            ),
        ]

        normalized, notes = main.normalize_ownership_graph(
            entities,
            relationships,
            share_capital=36000.0,
            contributions=[{"name": "Northwind Sample Holdings GmbH", "amount": 12000.0}],
        )

        owns_edges = [rel for rel in normalized if rel.relationship_type == "owns"]
        self.assertEqual(len(owns_edges), 1)
        self.assertAlmostEqual(owns_edges[0].ownership_percent, 33.3333)
        self.assertEqual(owns_edges[0].confidence, "high")
        self.assertEqual(notes, [])

    def test_normalize_ownership_graph_filters_invalid_address_and_self_loops(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
            ),
            sample_entity(
                entity_id="address-target",
                entity_type="address",
                name="Sample Street 1, 1010 Example City",
                canonical_name="promenadegasse 53 1 1170 wien austria",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Sample Street 1, 1010 Example City",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Sample Street 1, 1010 Example City",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=50.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Sample Workshop GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=50.0,
            ),
        ]

        normalized, _notes = main.normalize_ownership_graph(
            entities,
            relationships,
            share_capital=None,
            contributions=[],
        )

        self.assertFalse(any(rel.relationship_type == "owns" for rel in normalized))

    def test_normalize_ownership_graph_adds_incomplete_total_note(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
            ),
            sample_entity(
                entity_id="company-owner-a",
                name="A GmbH",
                canonical_name="a gmbh",
                registration_number="FN 1",
            ),
            sample_entity(
                entity_id="company-owner-b",
                name="B GmbH",
                canonical_name="b gmbh",
                registration_number="FN 2",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="A GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=30.0,
                evidence_text="A GmbH 30%",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="B GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=30.0,
                evidence_text="B GmbH 30%",
            ),
        ]

        _normalized, notes = main.normalize_ownership_graph(
            entities,
            relationships,
            share_capital=100.0,
            contributions=[],
        )

        self.assertTrue(any("incomplete" in note.lower() for note in notes))

    def test_normalize_ownership_graph_downgrades_repaired_explicit_edge_confidence(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
                address="Sample Street 1, 1010 Example City",
            ),
            sample_entity(
                entity_id="company-owner",
                name="Northwind Sample Holdings GmbH",
                canonical_name="northwind sample holdings gmbh",
                registration_number="FN 100002 b",
            ),
            sample_entity(
                entity_id="address-target",
                entity_type="address",
                name="Sample Street 1, 1010 Example City",
                canonical_name="promenadegasse 53 1 1170 wien austria",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Sample Street 1, 1010 Example City",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Northwind Sample Holdings GmbH",
                to_entity_name="Sample Street 1, 1010 Example City",
                relationship_type="owns",
                ownership_percent=50.0,
                evidence_text="Northwind Sample Holdings GmbH 50%",
                confidence="high",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Sample Workshop GmbH",
                to_entity_name="Sample Street 1, 1010 Example City",
                relationship_type="registered_at",
                ownership_percent=None,
                evidence_text="Sitz Sample Street 1, 1010 Example City",
            ),
        ]

        repaired_relationships, repaired_keys = main.repair_relationship_targets(
            entities,
            relationships,
            share_capital=None,
            contributions=[],
        )
        normalized, _notes = main.normalize_ownership_graph(
            entities,
            repaired_relationships,
            share_capital=None,
            contributions=[],
            repaired_relationship_keys=repaired_keys,
        )

        owns_edges = [rel for rel in normalized if rel.relationship_type == "owns"]
        self.assertEqual(len(owns_edges), 1)
        self.assertEqual(owns_edges[0].to_entity_name, "Sample Workshop GmbH")
        self.assertEqual(owns_edges[0].confidence, "medium")

    def test_normalize_ownership_graph_fails_closed_for_tied_explicit_over_100_conflicts(self):
        entities = [
            sample_entity(
                entity_id="company-target",
                name="Sample Workshop GmbH",
                canonical_name="sample workshop gmbh",
                registration_number="FN 100001 a",
            ),
            sample_entity(entity_id="a", name="A GmbH", canonical_name="a gmbh", registration_number="FN 1"),
            sample_entity(entity_id="b", name="B GmbH", canonical_name="b gmbh", registration_number="FN 2"),
            sample_entity(entity_id="c", name="C GmbH", canonical_name="c gmbh", registration_number="FN 3"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="A GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=60.0,
                evidence_text="A GmbH 60%",
                confidence="high",
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="B GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=60.0,
                evidence_text="B GmbH 60%",
                confidence="medium",
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="C GmbH",
                to_entity_name="Sample Workshop GmbH",
                relationship_type="owns",
                ownership_percent=20.0,
                evidence_text="C GmbH 20%",
                confidence="medium",
            ),
        ]

        normalized, notes = main.normalize_ownership_graph(
            entities,
            relationships,
            share_capital=None,
            contributions=[],
        )

        owns_edges = [rel for rel in normalized if rel.relationship_type == "owns"]
        self.assertEqual(len(owns_edges), 3)
        self.assertTrue(all(rel.ownership_percent is None for rel in owns_edges))
        self.assertTrue(all(rel.confidence == "low" for rel in owns_edges))
        self.assertEqual(
            {rel.from_entity_name for rel in owns_edges},
            {"A GmbH", "B GmbH", "C GmbH"},
        )
        self.assertTrue(any("equal-ranked" in note for note in notes))
        self.assertTrue(any("target total > 100" in note for note in notes))

    def test_validate_relationship_graph_removes_invalid_edges(self):
        entities = [
            sample_entity(entity_id="c1", name="Target GmbH", canonical_name="target gmbh"),
            sample_entity(
                entity_id="a1",
                entity_type="address",
                name="Example Avenue 9, 1000 Example City",
                canonical_name="example avenue 9 1000 example city",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Example Avenue 9, 1000 Example City",
            ),
            sample_entity(
                entity_id="d1",
                entity_type="document",
                name="Registerauszug",
                canonical_name="registerauszug",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Registerauszug",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="r1",
                from_entity_name="Target GmbH",
                to_entity_name="Target GmbH",
                relationship_type="owns",
                ownership_percent=100.0,
            ),
            sample_relationship(
                relationship_id="r2",
                from_entity_name="Alice Example",
                to_entity_name="Example Avenue 9, 1000 Example City",
                relationship_type="owns",
                ownership_percent=50.0,
            ),
            sample_relationship(
                relationship_id="r3",
                from_entity_name="Target GmbH",
                to_entity_name="Registerauszug",
                relationship_type="registered_at",
                ownership_percent=None,
            ),
            sample_relationship(
                relationship_id="r4",
                from_entity_name="Alice Example",
                to_entity_name="Target GmbH",
                relationship_type="owns",
                ownership_percent=150.0,
            ),
        ]

        validated, notes = main.validate_relationship_graph(entities, relationships)

        self.assertEqual(validated, [])
        self.assertTrue(any("self-referential ownership" in note for note in notes))
        self.assertTrue(any("non-ownable target" in note for note in notes))
        self.assertTrue(any("did not resolve to an address" in note for note in notes))
        self.assertTrue(any("outside 0-100" in note for note in notes))

    def test_validate_relationship_graph_flags_duplicate_totals_and_loops(self):
        entities = [
            sample_entity(entity_id="a", name="A GmbH", canonical_name="a gmbh"),
            sample_entity(entity_id="b", name="B GmbH", canonical_name="b gmbh"),
            sample_entity(entity_id="c", name="Target GmbH", canonical_name="target gmbh"),
        ]
        relationships = [
            sample_relationship(relationship_id="r1", from_entity_name="A GmbH", to_entity_name="Target GmbH", relationship_type="owns", ownership_percent=60.0),
            sample_relationship(relationship_id="r2", from_entity_name="A GmbH", to_entity_name="Target GmbH", relationship_type="owns", ownership_percent=40.0),
            sample_relationship(relationship_id="r3", from_entity_name="B GmbH", to_entity_name="Target GmbH", relationship_type="owns", ownership_percent=70.0),
            sample_relationship(relationship_id="r4", from_entity_name="A GmbH", to_entity_name="B GmbH", relationship_type="owns", ownership_percent=50.0),
            sample_relationship(relationship_id="r5", from_entity_name="B GmbH", to_entity_name="A GmbH", relationship_type="owns", ownership_percent=50.0),
        ]

        validated, notes = main.validate_relationship_graph(entities, relationships)

        self.assertEqual(len(validated), 5)
        self.assertTrue(any("duplicate owner-target conflict" in note for note in notes))
        self.assertTrue(any("target total > 100" in note for note in notes))
        self.assertTrue(any("circular ownership loop detected" in note for note in notes))

    def test_recover_contributions_from_multiline_shareholder_row(self):
        final_output = FinalUBOResult(
            entities=[],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Casey Example, geb. 30.06.1997",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="C Casey Example, geb. 30.06.1997\nSTAMMEINLAGE EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                )
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )

        contributions = main.recover_contributions_from_extracted_evidence(final_output, [])

        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0]["amount"], 12000.0)
        self.assertEqual(contributions[0]["currency"], "EUR")

    def test_recover_contributions_keeps_same_named_holders_document_scoped(self):
        final_output = FinalUBOResult(
            entities=[],
            relationships=[
                sample_relationship(
                    relationship_id="doc-one-edge",
                    from_entity_name="Casey Example",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="Casey Example STAMMEINLAGE EUR 1.000",
                    source_document_id="document_0001",
                    source_file="one.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="doc-two-edge",
                    from_entity_name="Casey Example",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="Casey Example STAMMEINLAGE EUR 2.000",
                    source_document_id="document_0002",
                    source_file="two.pdf",
                    page=2,
                ),
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )

        contributions = main.recover_contributions_from_extracted_evidence(final_output, [])

        self.assertEqual(len(contributions), 2)
        by_document = {item["source_document_id"]: item for item in contributions}
        self.assertEqual(by_document["document_0001"]["amount"], 1000.0)
        self.assertEqual(by_document["document_0002"]["amount"], 2000.0)
        self.assertEqual(by_document["document_0001"]["source_file"], "one.pdf")
        self.assertEqual(by_document["document_0002"]["source_file"], "two.pdf")

    def test_post_process_corrects_wrong_shareholder_target_for_fmw_like_case(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="e0",
                    entity_type="company",
                    name="Sample Workshop GmbH",
                    canonical_name="sample workshop gmbh",
                    registration_number="FN 100001 a",
                    address="Sample Street 1, 1010 Example City",
                ),
                sample_entity(
                    entity_id="e1",
                    entity_type="company",
                    name="Northwind Sample Holdings GmbH",
                    canonical_name="northwind sample holdings gmbh",
                    registration_number="FN 100002 b",
                ),
                sample_entity(
                    entity_id="e2",
                    entity_type="company",
                    name="Sample Film Holding GmbH",
                    canonical_name="sample film holding gmbh",
                    registration_number="FN 100003 c",
                ),
                sample_entity(
                    entity_id="e3",
                    entity_type="person",
                    name="Casey Example, geb. 30.06.1997",
                    canonical_name="casey example",
                    jurisdiction=None,
                    source_file="synthetic_register_extract.pdf",
                    evidence_text="Casey Example, geb. 30.06.1997",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Northwind Sample Holdings GmbH",
                    to_entity_name="Northwind Sample Holdings GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="A Northwind Sample Holdings GmbH STAMMEINLAGE EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Sample Film Holding GmbH",
                    to_entity_name="Northwind Sample Holdings GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="B Sample Film Holding GmbH STAMMEINLAGE EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r3",
                    from_entity_name="Casey Example, geb. 30.06.1997",
                    to_entity_name="Northwind Sample Holdings GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="C Casey Example, geb. 30.06.1997 STAMMEINLAGE EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r4",
                    from_entity_name="Casey Example, geb. 30.06.1997",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="managing_director_of",
                    ownership_percent=None,
                    evidence_text="Geschäftsführer Casey Example",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
                sample_relationship(
                    relationship_id="r5",
                    from_entity_name="Sample Workshop GmbH",
                    to_entity_name="Sample Street 1, 1010 Example City",
                    relationship_type="registered_at",
                    ownership_percent=None,
                    evidence_text="Sitz Sample Street 1, 1010 Example City",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                ),
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )

        processed = main.post_process_final_output(
            final_output,
            [],
            ["Stammkapital EUR 36.000,00."],
        )

        owns_edges = [rel for rel in processed.relationships if rel.relationship_type == "owns"]
        self.assertEqual(len(owns_edges), 3)
        self.assertTrue(all(rel.to_entity_name == "Sample Workshop GmbH" for rel in owns_edges))
        self.assertEqual(processed.ubo_analysis.target_entity, "Sample Workshop GmbH")

    def test_recover_contributions_prefers_terminal_amount_over_birth_date(self):
        final_output = FinalUBOResult(
            entities=[],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Casey Example, geb. 30.06.1997",
                    to_entity_name="Sample Workshop GmbH",
                    relationship_type="shareholder_of",
                    ownership_percent=None,
                    evidence_text="C Casey Example, geb. 30.06.1997 STAMMEINLAGE EUR 12.000",
                    source_file="synthetic_register_extract.pdf",
                    page=1,
                )
            ],
            ubo_analysis=UBOAnalysis(ubo_list=[], chains=[], notes=[], unresolved_ambiguities=[]),
        )

        contributions = main.recover_contributions_from_extracted_evidence(final_output, [])

        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0]["name"], "Casey Example, geb. 30.06.1997")
        self.assertEqual(contributions[0]["amount"], 12000.0)
        self.assertEqual(contributions[0]["currency"], "EUR")

    def test_extract_routes_small_clean_document_to_single_call(self):
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        chunked_mock = AsyncMock(return_value=ChunkExtractionResult(entities=[], relationships=[], ambiguities=[]))
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(
            main,
            "extract_text_from_generic_bytes",
            lambda *_: "Alice Example owns 75% of Acme GmbH and is the shareholder.",
        ):
            with patch.object(main, "process_single_document_call", single_mock):
                with patch.object(main, "process_chunked_document_call", chunked_mock):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        single_mock.assert_awaited_once()
        chunked_mock.assert_not_awaited()

    def test_extract_skips_llm_when_parser_sufficiency_passes_for_structured_register(self):
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        chunked_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        register_text = (
            "FIRMA\nSample Workshop GmbH\nRECHTSFORM\nGesellschaft mit beschraenkter Haftung\n"
            "GESCHAEFTSANSCHRIFT\nSample Street 1, 1010 Example City\nGESCHAEFTSFUEHRER/IN\nCasey Example\n\n"
            "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
            "A Northwind Sample Holdings GmbH EUR 12.000\n"
            "B Sample Film Holding GmbH EUR 12.000\n"
            "C Casey Example EUR 12.000\nKAPITAL EUR 36.000"
        )
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "extract_text_from_generic_bytes", lambda *_: register_text):
            with patch.object(main, "process_single_document_call", single_mock):
                with patch.object(main, "process_chunked_document_call", chunked_mock):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        single_mock.assert_not_awaited()
        chunked_mock.assert_not_awaited()
        payload = response.json()
        self.assertIn("Sample Workshop GmbH", {entity["name"] for entity in payload["entities"]})

    def test_extract_skips_llm_for_hybrid_when_parser_sufficiency_passes(self):
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        plan = main.FileIngestionPlan(
            pipeline="hybrid",
            segments=[main.DocumentSegment(source_file="doc.pdf", page=1, text="structured text")],
            visual_pages=[sample_visual_page(source_file="doc.pdf", page=1)],
            relevant_segments=[main.DocumentSegment(source_file="doc.pdf", page=1, text="structured text")],
            document_class="corporate_register_excerpt",
            decision_trace=["commercial register headings detected"],
        )
        parser_result = ChunkExtractionResult(
            entities=[sample_entity(entity_id="parser-1", name="Structured Target GmbH", canonical_name="structured target gmbh")],
            relationships=[sample_relationship(relationship_id="parser-rel-1", from_entity_name="Alice Example", to_entity_name="Structured Target GmbH", relationship_type="shareholder_of", ownership_percent=None)],
            ambiguities=[],
        )
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "route_uploaded_file", return_value=plan):
            with patch.object(main, "build_deterministic_document_facts", return_value=(parser_result, True, [])):
                with patch.object(main, "process_single_document_call", single_mock):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        single_mock.assert_not_awaited()

    def test_extract_deescalates_hybrid_to_text_only_when_text_is_sufficient(self):
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        plan = main.FileIngestionPlan(
            pipeline="hybrid",
            segments=[
                main.DocumentSegment(
                    source_file="doc.pdf",
                    page=1,
                    text="Gesellschafter/in Stammeinlage hierauf geleistet\nA Alice Example EUR 12.000\nKapital EUR 12.000",
                )
            ],
            visual_pages=[sample_visual_page(source_file="doc.pdf", page=1)],
            relevant_segments=[
                main.DocumentSegment(
                    source_file="doc.pdf",
                    page=1,
                    text="Gesellschafter/in Stammeinlage hierauf geleistet\nA Alice Example EUR 12.000\nKapital EUR 12.000",
                )
            ],
            document_class="share_capital_table",
            decision_trace=["shareholder contribution markers detected"],
        )
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "route_uploaded_file", return_value=plan):
            with patch.object(main, "build_deterministic_document_facts", return_value=(None, False, [])):
                with patch.object(main, "process_single_document_call", single_mock):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(single_mock.await_args.args), 1)

    def test_extract_merges_parser_facts_with_llm_when_parser_is_insufficient(self):
        parser_result = ChunkExtractionResult(
            entities=[
                sample_entity(
                    entity_id="parser-entity-1",
                    name="Structured Target GmbH",
                    canonical_name="structured target gmbh",
                    evidence_text="FIRMA Structured Target GmbH",
                )
            ],
            relationships=[],
            ambiguities=["parser_register: subject entity found but no high-confidence structured relationships extracted"],
        )
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(
            main,
            "build_deterministic_document_facts",
            return_value=(parser_result, False, parser_result.ambiguities),
        ):
            with patch.object(main, "process_single_document_call", single_mock):
                with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "unstructured but short document"):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        single_mock.assert_awaited_once()
        entity_names = {entity["name"] for entity in response.json()["entities"]}
        self.assertIn("Structured Target GmbH", entity_names)
        self.assertIn("Acme GmbH", entity_names)

    def test_extract_routes_png_to_vision_single_call(self):
        vision_payload = fake_chunk_payload()
        for fact in [*vision_payload["entities"], *vision_payload["relationships"]]:
            fact["source_document_id"] = "document_0001"
            fact["source_file"] = "chart.png"
            fact["page"] = 1
            fact["extraction_method"] = "llm_vision"
            fact["evidence_references"] = [
                {
                    "source_document_id": "document_0001",
                    "source_file": "chart.png",
                    "page": 1,
                    "evidence_text": fact["evidence_text"],
                    "extraction_method": "llm_vision",
                    "provenance_type": "source",
                }
            ]
        single_mock = AsyncMock(
            return_value=ChunkExtractionResult.model_validate(vision_payload)
        )
        chunked_mock = AsyncMock(return_value=ChunkExtractionResult(entities=[], relationships=[], ambiguities=[]))
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "process_single_document_call", single_mock):
            with patch.object(main, "process_chunked_document_call", chunked_mock):
                response = self.upload(files={"files": ("chart.png", io.BytesIO(make_png_bytes()), "image/png")})
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        single_mock.assert_awaited_once()
        args = single_mock.await_args.args
        self.assertEqual(args[0], [])
        self.assertEqual(len(args[1]), 1)
        chunked_mock.assert_not_awaited()

    def test_extract_routes_large_document_to_chunked(self):
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        chunked_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "Alice owns 75% of Acme GmbH.\n" * 800):
            with patch.object(main, "process_single_document_call", single_mock):
                with patch.object(main, "process_chunked_document_call", chunked_mock):
                    response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        chunked_mock.assert_awaited_once()
        single_mock.assert_not_awaited()

    def test_extract_falls_back_to_chunked_when_single_payload_is_too_large(self):
        metrics = main.ProcessingStrategyMetrics(
            relevant_char_count=200,
            page_count=1,
            segment_count=1,
            ocr_noise_score=0.0,
            complexity_score=0.0,
        )
        single_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        chunked_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "choose_processing_strategy", return_value=("single_call", metrics)):
            with patch.object(main, "single_call_payload_too_large", return_value=True):
                with patch.object(main, "process_single_document_call", single_mock):
                    with patch.object(main, "process_chunked_document_call", chunked_mock):
                        with patch.object(
                            main,
                            "extract_text_from_generic_bytes",
                            lambda *_: "Alice Example owns 75% of Acme GmbH.",
                        ):
                            response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        chunked_mock.assert_awaited_once()
        single_mock.assert_not_awaited()

    def test_retry_openai_call_uses_short_ttl_cache_for_identical_inputs(self):
        call_count = 0

        def fake_call_openai_structured(**_kwargs):
            nonlocal call_count
            call_count += 1
            return json.dumps({"entities": [], "relationships": [], "ambiguities": []})

        with patch.object(main, "call_openai_structured", side_effect=fake_call_openai_structured):
            first = asyncio.run(
                main.retry_openai_call(
                    instructions=main.TEXT_EXTRACTION_PROMPT,
                    input_payload="Alice owns 50% of Acme GmbH",
                    schema=ChunkExtractionResult,
                    schema_name="chunk_extraction_result",
                    step="llm_chunk",
                    cache_scope="text_chunk",
                )
            )
            second = asyncio.run(
                main.retry_openai_call(
                    instructions=main.TEXT_EXTRACTION_PROMPT,
                    input_payload="Alice owns 50% of Acme GmbH",
                    schema=ChunkExtractionResult,
                    schema_name="chunk_extraction_result",
                    step="llm_chunk",
                    cache_scope="text_chunk",
                )
            )

        self.assertEqual(call_count, 1)
        self.assertEqual(first.entities, second.entities)
        self.assertEqual(len(main.extraction_result_cache), 1)

    def test_adaptive_chunking_keeps_small_ownership_excerpt_in_one_chunk(self):
        segments = [
            main.DocumentSegment(
                source_file="doc.pdf",
                page=1,
                text=(
                    "Gesellschafter/in Stammeinlage hierauf geleistet\n"
                    "A Alice Example EUR 12.000 33,33%\n"
                    "B Bob Example EUR 12.000 33,33%\n"
                    "C Carol Example EUR 12.000 33,33%\n"
                    "Kapital EUR 36.000"
                ),
            )
        ]

        chunks = main.adaptive_chunk_segments(segments, target_chars=3000, max_chars=4500, overlap_chars=150)

        self.assertEqual(len(chunks), 1)
        self.assertIn("Alice Example", chunks[0].text)

    def test_sanitize_text_for_logs_redacts_personal_and_sensitive_fields(self):
        raw = "Casey Example, 30.06.1997, Sample Street 1, 1010 Example City, 33.33%, FN 100001 a, mail@test.com"

        sanitized = main.sanitize_text_for_logs(raw)

        self.assertNotIn("Casey Example", sanitized)
        self.assertNotIn("Sample Street", sanitized)
        self.assertNotIn("33.33%", sanitized)
        self.assertNotIn("FN 100001 a", sanitized)
        self.assertNotIn("mail@test.com", sanitized)

    def test_sanitize_value_for_logging_truncates_large_dicts(self):
        payload = {f"key_{index}": f"value_{index}" for index in range(25)}

        sanitized = main.sanitize_value_for_logging(payload)

        self.assertEqual(sanitized["_truncated_keys"], 5)
        self.assertEqual(len([key for key in sanitized if key.startswith("key_")]), 20)

    def test_normalize_cache_payload_hashes_data_urls(self):
        normalized = main.normalize_cache_payload(
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,ZmFrZQ==",
                "data_url": "data:image/png;base64,QUJDRA==",
            }
        )

        self.assertNotEqual(normalized["image_url"], "data:image/png;base64,ZmFrZQ==")
        self.assertNotEqual(normalized["data_url"], "data:image/png;base64,QUJDRA==")
        self.assertEqual(len(normalized["image_url"]), 64)
        self.assertEqual(len(normalized["data_url"]), 64)

    def test_extract_falls_back_to_chunked_when_single_call_validation_fails(self):
        metrics = main.ProcessingStrategyMetrics(
            relevant_char_count=200,
            page_count=1,
            segment_count=1,
            ocr_noise_score=0.0,
            complexity_score=0.0,
        )
        single_mock = AsyncMock(side_effect=main.HTTPException(status_code=502, detail="Invalid upstream response."))
        chunked_mock = AsyncMock(return_value=ChunkExtractionResult.model_validate(fake_chunk_payload()))
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "choose_processing_strategy", return_value=("single_call", metrics)):
            with patch.object(main, "single_call_payload_too_large", return_value=False):
                with patch.object(main, "process_single_document_call", single_mock):
                    with patch.object(main, "process_chunked_document_call", chunked_mock):
                        with patch.object(
                            main,
                            "extract_text_from_generic_bytes",
                            lambda *_: "Alice Example owns 75% of Acme GmbH.",
                        ):
                            response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        single_mock.assert_awaited_once()
        chunked_mock.assert_awaited_once()

    def test_unexpected_exception_returns_500(self):
        def explode(*_args, **_kwargs):
            raise RuntimeError("boom")

        with patch.object(main, "extract_text_from_generic_bytes", explode):
            response = self.upload()

        self.assert_error(response, 500, "internal_server_error", "Internal server error.")


def awaitable_final_payload():
    return FinalUBOResult(
        entities=[
            sample_entity(entity_id="entity-1", name="Acme GmbH", canonical_name="acme gmbh"),
            sample_entity(
                entity_id="entity-2",
                entity_type="person",
                name="Alice Example",
                canonical_name="alice example",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Alice Example",
            ),
        ],
        relationships=[sample_relationship()],
        ubo_analysis=UBOAnalysis(
            ubo_list=[
                {
                    "person_name": "Alice Example",
                    "canonical_name": "alice example",
                    "total_effective_ownership_percent": 75.0,
                    "control_basis": ["direct_ownership"],
                    "chains": ["Alice Example -> Acme GmbH"],
                    "is_fallback_ubo": False,
                    "confidence": "high",
                }
            ],
            chains=[
                {
                    "ubo_name": "Alice Example",
                    "path": ["Alice Example", "Acme GmbH"],
                    "effective_ownership_percent": 75.0,
                    "basis": "direct",
                }
            ],
            notes=[],
            unresolved_ambiguities=[],
        ),
    ).model_dump(mode="json")


def fake_chunk_payload():
    return {
        "entities": [
            sample_entity(entity_id="entity-1", name="Acme GmbH", canonical_name="acme gmbh").model_dump(mode="json"),
            sample_entity(
                entity_id="entity-2",
                entity_type="person",
                name="Alice Example",
                canonical_name="alice example",
                jurisdiction=None,
                source_file="test.txt",
                evidence_text="Alice Example",
            ).model_dump(mode="json"),
        ],
        "relationships": [sample_relationship().model_dump(mode="json")],
        "ambiguities": [],
    }


def json_string(payload):
    return json.dumps(payload)


if __name__ == "__main__":
    unittest.main()
