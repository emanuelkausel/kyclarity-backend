"""Adversarial regression tests for async result and error boundaries."""

from __future__ import annotations

import io
import json
import logging
import unittest
from unittest.mock import MagicMock, patch

import httpx
from fastapi import HTTPException
from openai import APIStatusError
from starlette.requests import Request

from api.error_handlers import http_exception_handler, unhandled_exception_handler
from api.response_schemas import project_public_extraction_result
from config.runtime import ExtractionJob, UploadedFilePayload
from domain import logging_utils
from schemas import ChunkExtractionResult
from services.extraction_service import (
    _record_degraded_outcome,
    call_openai_structured,
    extract,
    retry_openai_call,
)
from services.ingestion_service import build_visual_page_from_image
from services.job_handlers import build_job_error_payload, process_extraction_job
from services.job_worker import _process_claimed_job
from services.job_service import serialize_job, update_job
from services.openai_service import UpstreamServiceError, serialize_processing_error
from services.upload_service import read_upload_bytes


PRIVATE_MARKER = "SYNTHETIC_PRIVATE_NAME Authorization: Bearer synthetic-secret-token"


def _job(*, status: str = "processing", result=None, last_error=None) -> ExtractionJob:
    return ExtractionJob(
        job_id="synthetic-job",
        client_id="synthetic-client",
        request_id="synthetic-request",
        status=status,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
        files=["synthetic.pdf"],
        result=result,
        last_error=last_error,
    )


def _public_entity(*, name: str = "Synthetic GmbH") -> dict:
    provenance = {
        "source_document_id": "document-1",
        "source_file": "synthetic.txt",
        "page": 1,
        "evidence_text": f"{name} source assertion",
        "extraction_method": "deterministic_parser",
    }
    return {
        "id": "company-1",
        "type": "company",
        "name": name,
        **provenance,
        "evidence_references": [dict(provenance)],
    }


class JobContractSafetyTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _request() -> Request:
        return Request(
            {
                "type": "http",
                "http_version": "1.1",
                "method": "GET",
                "scheme": "https",
                "path": "/synthetic",
                "raw_path": b"/synthetic",
                "query_string": b"",
                "headers": [],
                "client": ("127.0.0.1", 1),
                "server": ("testserver", 443),
            }
        )

    def test_public_details_off_removes_private_error_material_everywhere(self) -> None:
        upstream_error = UpstreamServiceError(
            status_code=502,
            message=PRIVATE_MARKER,
            stage="entity_extraction",
            upstream_service="openai",
            error_kind="connection",
            details=PRIVATE_MARKER,
        )
        historical_job = _job(
            status="failed",
            last_error={
                "code": "processing_error",
                "message": PRIVATE_MARKER,
                "type": "RuntimeError",
                "details": PRIVATE_MARKER,
            },
        )

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", False):
            projections = (
                build_job_error_payload(RuntimeError(PRIVATE_MARKER)),
                serialize_processing_error(upstream_error, default_stage="entity_extraction"),
                serialize_job(historical_job),
            )

        serialized = json.dumps(projections)
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized)
        self.assertNotIn("synthetic-secret-token", serialized)
        self.assertNotIn("details", projections[0])
        self.assertNotIn("details", projections[1])
        self.assertIsNone(projections[2]["error"].get("details"))

    async def test_job_failure_logs_only_projected_details(self) -> None:
        job = _job()
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.setFormatter(logging_utils.JsonFormatter())

        async def fail_extraction(_payloads):
            raise RuntimeError(PRIVATE_MARKER)

        def record_update(current_job, *, status=None, **_kwargs):
            if status is not None:
                current_job.status = status
            return current_job

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", True), patch(
            "domain.logging_utils.LOG_STACKTRACES", True
        ), patch.object(logging_utils.logger, "handlers", [handler]), patch(
            "services.job_handlers.load_job", return_value=job
        ), patch("services.job_handlers.execute_job_extraction", new=fail_extraction), patch(
            "services.job_handlers.update_job", side_effect=record_update
        ), patch("services.auth_service.release_concurrent_job_slot"):
            await process_extraction_job(
                job.job_id,
                [UploadedFilePayload(filename="synthetic.pdf", content_type="application/pdf", raw=b"pdf")],
                job.request_id,
            )

        serialized_log = log_stream.getvalue()
        self.assertIn('"status": "failed"', serialized_log)
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized_log)
        self.assertNotIn("synthetic-secret-token", serialized_log)
        self.assertNotIn('"stacktrace"', serialized_log)

    async def test_embedded_worker_never_logs_raw_exception_traceback(self) -> None:
        job = _job(status="processing")
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.setFormatter(logging_utils.JsonFormatter())

        async def fail_extraction(_payloads):
            raise RuntimeError(PRIVATE_MARKER)

        def record_update(current_job, *, status=None, **_kwargs):
            if status is not None:
                current_job.status = status
            return current_job

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", True), patch(
            "domain.logging_utils.LOG_STACKTRACES", True
        ), patch.object(logging_utils.logger, "handlers", [handler]), patch(
            "services.job_worker.get_job", return_value=job
        ), patch(
            "services.job_worker.extend_job_spool_retention", return_value=True
        ), patch(
            "services.job_worker.load_job_spool",
            return_value=[UploadedFilePayload("synthetic.pdf", "application/pdf", b"pdf")],
        ), patch(
            "services.job_worker.extend_job_claim", return_value=True
        ), patch("services.job_worker.execute_job_extraction", new=fail_extraction), patch(
            "services.job_worker.update_job", side_effect=record_update
        ), patch("services.job_worker.purge_job_spool"), patch(
            "services.job_worker.release_job_claim"
        ), patch("services.auth_service.release_concurrent_job_slot"):
            await _process_claimed_job(job.job_id, "synthetic-worker")

        serialized_log = log_stream.getvalue()
        self.assertIn('"status": "failed"', serialized_log)
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized_log)
        self.assertNotIn("synthetic-secret-token", serialized_log)
        self.assertNotIn('"stacktrace"', serialized_log)

    def test_extraction_validation_and_upstream_body_never_reach_logs(self) -> None:
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.setFormatter(logging_utils.JsonFormatter())
        fake_client = MagicMock()
        request = httpx.Request("POST", "https://api.openai.invalid/v1/responses")
        upstream_response = httpx.Response(
            500,
            request=request,
            json={"error": {"message": PRIVATE_MARKER}},
        )
        upstream_error = APIStatusError(
            PRIVATE_MARKER,
            response=upstream_response,
            body={"error": {"message": PRIVATE_MARKER}},
        )

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", False), patch(
            "domain.logging_utils.LOG_STACKTRACES", True
        ), patch.object(logging_utils.logger, "handlers", [handler]), patch(
            "services.extraction_service.ensure_upstream_ready"
        ), patch("services.extraction_service.mark_upstream_failure"):
            fake_client.responses.create.side_effect = upstream_error
            with patch("services.extraction_service.client", fake_client), self.assertRaises(
                UpstreamServiceError
            ):
                call_openai_structured(
                    instructions="synthetic",
                    input_payload="synthetic",
                    schema_model=ChunkExtractionResult,
                    schema_name="synthetic_schema",
                    step="synthetic_upstream",
                    max_transport_retries=0,
                )

            fake_client.responses.create.side_effect = None
            fake_client.responses.create.return_value = object()
            with patch("services.extraction_service.client", fake_client), patch(
                "services.extraction_service._extract_message_content",
                side_effect=ValueError(PRIVATE_MARKER),
            ), self.assertRaises(UpstreamServiceError):
                call_openai_structured(
                    instructions="synthetic",
                    input_payload="synthetic",
                    schema_model=ChunkExtractionResult,
                    schema_name="synthetic_schema",
                    step="synthetic_validation",
                    max_transport_retries=0,
                )

        serialized_log = log_stream.getvalue()
        self.assertIn('"response_status": 500', serialized_log)
        self.assertIn("failed local validation", serialized_log)
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized_log)
        self.assertNotIn("synthetic-secret-token", serialized_log)
        self.assertNotIn('"stacktrace"', serialized_log)

    async def test_retry_validation_and_degraded_projection_never_log_raw_values(self) -> None:
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.setFormatter(logging_utils.JsonFormatter())
        invalid_payload = json.dumps(
            {"entities": PRIVATE_MARKER, "relationships": [], "ambiguities": []}
        )
        processing_errors: list[dict] = []
        upstream_error = UpstreamServiceError(
            status_code=502,
            message=PRIVATE_MARKER,
            stage="entity_extraction",
            upstream_service="openai",
            error_kind="invalid_response",
            details=PRIVATE_MARKER,
        )

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", False), patch(
            "domain.logging_utils.LOG_STACKTRACES", True
        ), patch.object(logging_utils.logger, "handlers", [handler]), patch(
            "services.extraction_service.call_openai_structured",
            return_value=invalid_payload,
        ), patch("services.extraction_service.get_cached_extraction_result", return_value=None):
            with self.assertRaises(UpstreamServiceError):
                await retry_openai_call(
                    instructions="synthetic",
                    input_payload="synthetic",
                    schema=ChunkExtractionResult,
                    schema_name="synthetic_schema",
                    step="synthetic_retry",
                    cache_scope="synthetic-privacy-log-test",
                    max_validation_retries=0,
                )
            _record_degraded_outcome(
                exc=upstream_error,
                processing_errors=processing_errors,
                message="Synthetic degraded boundary",
            )

        serialized_log = log_stream.getvalue()
        self.assertEqual(processing_errors[0]["type"], "invalid_response")
        self.assertNotIn("details", processing_errors[0])
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized_log)
        self.assertNotIn("synthetic-secret-token", serialized_log)
        self.assertNotIn('"stacktrace"', serialized_log)

    async def test_api_upload_and_ingestion_boundaries_never_log_exception_tracebacks(self) -> None:
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        handler.setFormatter(logging_utils.JsonFormatter())

        class FailingUpload:
            async def read(self):
                raise RuntimeError(PRIVATE_MARKER)

            async def close(self):
                return None

        request = self._request()
        upstream_error = UpstreamServiceError(
            status_code=502,
            message=PRIVATE_MARKER,
            stage="entity_extraction",
            upstream_service="openai",
            error_kind="invalid_response",
            details=PRIVATE_MARKER,
        )

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", False), patch(
            "domain.logging_utils.LOG_STACKTRACES", True
        ), patch.object(logging_utils.logger, "handlers", [handler]):
            await unhandled_exception_handler(request, RuntimeError(PRIVATE_MARKER))
            upstream_response = await http_exception_handler(request, upstream_error)
            with self.assertRaises(HTTPException):
                await read_upload_bytes(FailingUpload())
            with patch(
                "services.ingestion_service.Image.open",
                side_effect=RuntimeError(PRIVATE_MARKER),
            ), self.assertRaises(HTTPException):
                build_visual_page_from_image(b"synthetic-image", "synthetic.png")

        serialized_log = log_stream.getvalue()
        serialized_response = upstream_response.body.decode("utf-8")
        self.assertIn('"step": "unhandled_exception"', serialized_log)
        self.assertIn('"step": "upload_read"', serialized_log)
        self.assertIn('"step": "image_validate"', serialized_log)
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized_log)
        self.assertNotIn("synthetic-secret-token", serialized_log)
        self.assertNotIn('"stacktrace"', serialized_log)
        self.assertNotIn("SYNTHETIC_PRIVATE_NAME", serialized_response)
        self.assertNotIn("synthetic-secret-token", serialized_response)

    def test_update_rejects_invalid_explicit_result_before_state_transition(self) -> None:
        job = _job()

        with patch("services.job_service.persist_job") as persist_job:
            with self.assertRaisesRegex(ValueError, "Invalid extraction job result payload"):
                update_job(
                    job,
                    status="completed",
                    result={"document_result_type": "corporate"},
                )

        persist_job.assert_not_called()
        self.assertEqual(job.status, "processing")
        self.assertIsNone(job.result)
        self.assertIsNone(job.completed_at)

    async def test_sync_and_job_boundaries_project_unknown_sensitive_fields(self) -> None:
        marker = "SYNTHETIC RAW OCR PASSPORT DATA"
        raw_payload = {
            "document_result_type": "identity",
            "identity_result": {
                "holders": [
                    {
                        "id": "holder-1",
                        "name": "Synthetic Holder",
                        "raw_ocr_text": marker,
                    }
                ],
                "documents": [],
                "prompt": marker,
            },
            "raw_ocr_text": marker,
            "prompt": marker,
        }

        projected = project_public_extraction_result(raw_payload)
        self.assertNotIn(marker, json.dumps(projected))
        self.assertNotIn("raw_ocr_text", json.dumps(projected))
        self.assertNotIn("prompt", json.dumps(projected))

        job = _job()
        with patch("services.job_service.persist_job", side_effect=lambda value: value):
            update_job(job, status="completed", result=raw_payload)
        self.assertNotIn(marker, json.dumps(job.result))
        self.assertNotIn("raw_ocr_text", json.dumps(job.result))
        self.assertNotIn("prompt", json.dumps(job.result))
        self.assertNotIn(marker, json.dumps(serialize_job(job)))

        upload = MagicMock(filename="synthetic.txt", content_type="text/plain")
        with patch(
            "services.extraction_service.read_upload_bytes",
            return_value=b"synthetic",
        ), patch("services.extraction_service.validate_upload"), patch(
            "services.extraction_service._requires_async_job_processing",
            return_value=(False, None),
        ), patch(
            "services.extraction_service.extract_payload_from_uploads",
            return_value=raw_payload,
        ):
            response = await extract([upload])
        self.assertNotIn(marker, response.body.decode("utf-8"))
        self.assertNotIn("raw_ocr_text", response.body.decode("utf-8"))
        self.assertNotIn("prompt", response.body.decode("utf-8"))

    def test_job_updates_reject_contradictory_terminal_states(self) -> None:
        result = {
            "document_result_type": "identity",
            "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
        }
        cases = (
            ({"status": "completed"}, "require a valid result"),
            ({"status": "processing", "result": result}, "cannot store a final result"),
            ({"status": "failed"}, "require a safe error"),
        )
        for kwargs, expected_error in cases:
            with self.subTest(kwargs=kwargs), patch("services.job_service.persist_job") as persist_job:
                with self.assertRaisesRegex(ValueError, expected_error):
                    update_job(_job(), **kwargs)
                persist_job.assert_not_called()

    def test_historical_invalid_result_is_omitted_with_safe_marker(self) -> None:
        job = _job(status="completed", result={"document_result_type": "corporate"})

        payload = serialize_job(job)

        self.assertNotIn("result", payload)
        self.assertEqual(payload["error"]["code"], "incompatible_result")
        self.assertEqual(payload["error"], payload["last_error"])
        self.assertNotIn("corporate", json.dumps(payload["error"]))

    def test_historical_populated_untyped_result_is_incompatible(self) -> None:
        job = _job(
            status="completed",
            result={
                "entities": [
                    {"id": "company-1", "type": "company", "name": "Synthetic GmbH"}
                ],
                "relationships": [],
            },
        )

        payload = serialize_job(job)

        self.assertNotIn("result", payload)
        self.assertEqual(payload["error"]["code"], "incompatible_result")
        self.assertEqual(payload["error"], payload["last_error"])
        self.assertNotIn("Synthetic GmbH", json.dumps(payload))

    def test_historical_invalid_provenance_is_fail_closed(self) -> None:
        entity = _public_entity()
        entity["evidence_references"][0].pop("source_file")
        job = _job(
            status="completed",
            result={
                "document_result_type": "other",
                "other_result": {"entities": [entity]},
            },
        )

        payload = serialize_job(job)

        self.assertEqual(payload["status"], "failed")
        self.assertNotIn("result", payload)
        self.assertEqual(payload["error"]["code"], "incompatible_result")

    def test_default_retention_preserves_atomic_contract_without_raw_provenance(self) -> None:
        raw_entity = _public_entity()
        raw_source_file = raw_entity["source_file"]
        raw_evidence = raw_entity["evidence_text"]
        job = _job()
        with patch("services.job_service.RETENTION_INCLUDE_EVIDENCE_TEXT", False), patch(
            "services.job_service.RETENTION_INCLUDE_SOURCE_FILE",
            False,
        ), patch("services.job_service.persist_job", side_effect=lambda value: value):
            update_job(
                job,
                status="completed",
                result={
                    "document_result_type": "other",
                    "other_result": {"entities": [raw_entity]},
                },
            )

        retained_entity = job.result["other_result"]["entities"][0]
        self.assertNotEqual(retained_entity["source_file"], raw_source_file)
        self.assertNotEqual(retained_entity["evidence_text"], raw_evidence)
        primary = tuple(
            retained_entity[field_name]
            for field_name in (
                "source_document_id",
                "source_file",
                "page",
                "evidence_text",
                "extraction_method",
            )
        )
        matching = [
            reference
            for reference in retained_entity["evidence_references"]
            if tuple(reference[field_name] for field_name in (
                "source_document_id",
                "source_file",
                "page",
                "evidence_text",
                "extraction_method",
            )) == primary
        ]
        self.assertEqual(len(matching), 1)
        self.assertEqual(
            project_public_extraction_result(job.result)["document_result_type"],
            "other",
        )
        self.assertEqual(serialize_job(job)["status"], "completed")

    def test_historical_contradictory_variant_is_fail_closed(self) -> None:
        job = _job(
            status="completed",
            result={
                "document_result_type": "identity",
                "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                "corporate_result": {"entities": [_public_entity()]},
            },
        )

        payload = serialize_job(job)

        self.assertEqual(payload["status"], "failed")
        self.assertNotIn("result", payload)
        self.assertEqual(payload["error"]["code"], "incompatible_result")

    def test_historical_ubo_name_mismatch_is_fail_closed(self) -> None:
        job = _job(
            status="completed",
            result={
                "document_result_type": "corporate",
                "corporate_result": {
                    "entities": [_public_entity()],
                    "graph": {"target_entity_id": "company-1"},
                    "ubo_analysis": {
                        "target_entity_id": "company-1",
                        "target_entity": "Different Synthetic GmbH",
                    },
                },
            },
        )

        payload = serialize_job(job)

        self.assertEqual(payload["status"], "failed")
        self.assertNotIn("result", payload)
        self.assertEqual(payload["error"]["code"], "incompatible_result")

    def test_historical_untyped_result_remains_backward_compatible(self) -> None:
        job = _job(status="completed", result={"entities": []})

        payload = serialize_job(job)

        self.assertEqual(payload["result"], {"entities": []})
        self.assertNotIn("error", payload)


if __name__ == "__main__":
    unittest.main()
