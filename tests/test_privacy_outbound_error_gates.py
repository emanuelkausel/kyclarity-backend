"""Adversarial tests for the final provider and public-error privacy gates."""

from __future__ import annotations

import base64
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from starlette.requests import Request

from api.dependencies import require_extract_access
from api.error_handlers import http_exception_handler
from api.response_schemas import ExtractionResultContract, project_public_extraction_result
from api.routes_extract import router as extract_router
from config.runtime import (
    DocumentSegment,
    ExtractionJob,
    FileIngestionPlan,
    UploadedFilePayload,
    VisualDocumentPage,
)
from domain.privacy import VISION_INPUT_WITHHELD_AMBIGUITY, redact_identity_text_for_upstream
from schemas import ChunkExtractionResult
from services.cache_service import extraction_result_cache
from services.extraction_service import call_openai_structured, extract_payload_from_uploads
from services.job_handlers import build_job_error_payload
from services.job_service import serialize_job
from services.openai_service import UpstreamServiceError, serialize_processing_error


IDENTITY_SECRET = (
    "Document number X1234567; Date of birth 01.02.1990\n"
    "P<AUTMUSTERMANN<<MAX<<<<<<<<<<<<<<<<\n"
    "X1234567<1AUT9002010M3001010<<<<<<<<<<<<<<02"
)
OCR_IDENTITY_SECRET = (
    "D0CUMENT N0: X1234567\n"
    "D 0 8: O1.O2.199O\n"
    "DATE 0F B1RTH: O1-O2-I99O"
)


def _response() -> SimpleNamespace:
    return SimpleNamespace(
        output_text='{"entities":[],"relationships":[],"ambiguities":[]}',
        output=[],
    )


def _synthetic_fact_response() -> SimpleNamespace:
    return SimpleNamespace(
        output_text=json.dumps(
            {
                "entities": [
                    {
                        "entity_id": "synthetic-target",
                        "entity_type": "company",
                        "name": "Synthetic Target GmbH",
                        "canonical_name": "synthetic target gmbh",
                        "page": 1,
                        "evidence_text": "Synthetic Target GmbH",
                        "confidence": "high",
                    }
                ],
                "relationships": [],
                "ambiguities": [],
            }
        ),
        output=[],
    )


def _image_data_url(*, non_blank: bool) -> str:
    image = Image.new("RGB", (240, 80), "white")
    if non_blank:
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 220, 50), fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _partial_ocr_image_data_url() -> str:
    """Build a synthetic page with upright safe text and a sideways ID label."""

    image = Image.new("RGB", (900, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 30), "Synthetic company heading", fill="black")
    sideways = Image.new("RGB", (220, 24), "white")
    ImageDraw.Draw(sideways).text((2, 2), "Document number X1234567", fill="black")
    image.paste(sideways.rotate(90, expand=True), (760, 250))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _synthetic_hybrid_plan(image_data_url: str) -> FileIngestionPlan:
    segment = DocumentSegment(
        source_file="synthetic.png",
        page=1,
        text="Synthetic Target GmbH\nCorporate filing summary.",
    )
    return FileIngestionPlan(
        pipeline="hybrid",
        segments=[segment],
        relevant_segments=[segment],
        visual_pages=[
            VisualDocumentPage(
                source_file="synthetic.png",
                page=1,
                mime_type="image/png",
                data_url=image_data_url,
            )
        ],
        document_class="generic_unstructured_document",
    )


class FinalOutboundIdentityGateTests(unittest.IsolatedAsyncioTestCase):
    def _call_and_capture(self, input_payload):
        client = MagicMock()
        client.responses.create.return_value = _response()
        with patch("services.extraction_service.client", client), patch(
            "services.extraction_service.ensure_upstream_ready"
        ), patch("services.extraction_service.mark_upstream_success"):
            call_openai_structured(
                instructions="Extract only evidence-backed corporate facts.",
                input_payload=input_payload,
                schema_model=ChunkExtractionResult,
                schema_name="chunk_extraction_result",
                step="llm_privacy_test",
                max_transport_retries=0,
            )
        return client.responses.create.call_args.kwargs["input"]

    def test_actual_text_payload_redacts_document_number_birth_date_and_mrz_for_both_settings(self) -> None:
        for strict_minimization in (False, True):
            with self.subTest(strict_minimization=strict_minimization), patch(
                "config.runtime.PRIVACY_STRICT_MINIMIZATION",
                strict_minimization,
            ):
                outbound = self._call_and_capture(
                    "Synthetic Target GmbH\n"
                    + IDENTITY_SECRET
                    + "\n"
                    + OCR_IDENTITY_SECRET
                    + "\nFN 123456 a\nOwnership 50%"
                )

            self.assertIn("Synthetic Target GmbH", outbound)
            self.assertIn("FN 123456 a", outbound)
            self.assertIn("Ownership 50%", outbound)
            self.assertNotIn("X1234567", outbound)
            self.assertNotIn("01.02.1990", outbound)
            self.assertNotIn("O1.O2.199O", outbound)
            self.assertNotIn("O1-O2-I99O", outbound)
            self.assertNotIn("MUSTERMANN", outbound)
            self.assertIn("[REDACTED_DOCUMENT_NUMBER]", outbound)
            self.assertIn("[REDACTED_BIRTH_DATE]", outbound)
            self.assertIn("[REDACTED_MRZ]", outbound)

    async def test_public_extraction_payload_is_redacted_with_broad_and_strict_minimization(self) -> None:
        source = (
            "Document number X1234567; Date of birth 01.02.1990\n"
            "D0CUMENT N0: Z7654321; D0B: O1.O2.199O\n"
            "FIRMA\nSynthetic Target GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschraenkter Haftung\n"
            "GESCHAEFTSFUEHRER/IN\nSynthetic Manager\n"
            "GESELLSCHAFTER/IN STAMMEINLAGE\nSynthetic Owner EUR 35.000\n"
            "STAMMKAPITAL EUR 35.000"
        )
        for strict_minimization in (False, True):
            with self.subTest(strict_minimization=strict_minimization):
                plan = FileIngestionPlan(
                    pipeline="text",
                    segments=[DocumentSegment("synthetic.txt", 1, source)],
                    relevant_segments=[DocumentSegment("synthetic.txt", 1, source)],
                    visual_pages=[],
                    document_class="corporate_register_excerpt",
                )
                client = MagicMock()
                client.responses.create.return_value = _response()
                with patch(
                    "services.extraction_service.route_uploaded_file",
                    return_value=plan,
                ), patch(
                    "services.extraction_service.build_deterministic_document_facts",
                    return_value=(None, False, []),
                ), patch(
                    "services.routing_service._privacy_strict_minimization_enabled",
                    return_value=strict_minimization,
                ), patch(
                    "services.extraction_service.get_cached_extraction_result",
                    return_value=None,
                ), patch(
                    "services.extraction_service.store_cached_extraction_result"
                ), patch(
                    "services.extraction_service.client",
                    client,
                ), patch(
                    "services.extraction_service.ensure_upstream_ready"
                ), patch(
                    "services.extraction_service.mark_upstream_success"
                ):
                    await extract_payload_from_uploads(
                        [UploadedFilePayload("synthetic.txt", "text/plain", b"synthetic")]
                    )

                self.assertGreaterEqual(client.responses.create.call_count, 1)
                serialized = json.dumps(
                    [call.kwargs["input"] for call in client.responses.create.call_args_list]
                )
                self.assertNotIn("X1234567", serialized)
                self.assertNotIn("Z7654321", serialized)
                self.assertNotIn("01.02.1990", serialized)
                self.assertNotIn("O1.O2.199O", serialized)

    def test_actual_hybrid_payload_applies_same_text_gate(self) -> None:
        blank_image = _image_data_url(non_blank=False)
        for strict_minimization in (False, True):
            with self.subTest(strict_minimization=strict_minimization), patch(
                "config.runtime.PRIVACY_STRICT_MINIMIZATION",
                strict_minimization,
            ), patch("domain.privacy._ocr_line_records", return_value=[]):
                outbound = self._call_and_capture(
                    [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": IDENTITY_SECRET + "\n" + OCR_IDENTITY_SECRET,
                                },
                                {"type": "input_image", "image_url": blank_image},
                            ],
                        }
                    ]
                )

            serialized = json.dumps(outbound)
            self.assertNotIn("X1234567", serialized)
            self.assertNotIn("01.02.1990", serialized)
            self.assertNotIn("O1.O2.199O", serialized)
            self.assertNotIn("O1-O2-I99O", serialized)
            self.assertNotIn("MUSTERMANN", serialized)
            self.assertTrue(outbound[0]["content"][1]["image_url"].startswith("data:image/png;base64,"))

    def test_split_ocr_labels_are_redacted_at_final_text_and_hybrid_boundary(self) -> None:
        split_secret = (
            "Synthetic Target GmbH\n"
            "D0CUMENT\nN0: X1234567\n"
            "DATE 0F\nB1RTH: O1.O2.199O"
        )
        payloads = (
            split_secret,
            [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": split_secret}],
                }
            ],
        )
        for strict_minimization in (False, True):
            for input_payload in payloads:
                with self.subTest(
                    strict_minimization=strict_minimization,
                    payload_type=type(input_payload).__name__,
                ), patch(
                    "config.runtime.PRIVACY_STRICT_MINIMIZATION",
                    strict_minimization,
                ):
                    outbound = self._call_and_capture(input_payload)

                serialized = json.dumps(outbound)
                self.assertNotIn("X1234567", serialized)
                self.assertNotIn("O1.O2.199O", serialized)
                self.assertIn("REDACTED_IDENTITY", serialized)

    def test_actual_vision_payload_redacts_pixels_before_transport(self) -> None:
        original_image = _image_data_url(non_blank=True)
        sensitive_record = {
            "text": "Document number X1234567",
            "box": (8, 8, 224, 54),
            "boxes": [(8, 8, 224, 54)],
            "top": 8,
            "confidence": 96.0,
        }
        payload = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Analyze this corporate page."},
                    {"type": "input_image", "image_url": original_image},
                ],
            }
        ]
        with patch(
            "domain.privacy._ocr_line_records",
            side_effect=[[sensitive_record], []],
        ):
            outbound = self._call_and_capture(payload)

        outbound_url = outbound[0]["content"][1]["image_url"]
        self.assertNotEqual(outbound_url, original_image)
        with Image.open(io.BytesIO(base64.b64decode(outbound_url.split(",", 1)[1]))) as image:
            self.assertEqual(image.getpixel((20, 20)), (255, 255, 255))

    def test_unscreenable_nonblank_image_is_replaced_before_transport(self) -> None:
        client = MagicMock()
        client.responses.create.return_value = _response()
        payload = [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": _image_data_url(non_blank=True)},
                ],
            }
        ]
        with patch("domain.privacy._ocr_line_records", return_value=[]), patch(
            "services.extraction_service.client",
            client,
        ), patch("services.extraction_service.ensure_upstream_ready"), patch(
            "services.extraction_service.mark_upstream_success"
        ):
            call_openai_structured(
                instructions="Analyze.",
                input_payload=payload,
                schema_model=ChunkExtractionResult,
                schema_name="chunk_extraction_result",
                step="llm_privacy_test",
                max_transport_retries=0,
            )

        outbound = client.responses.create.call_args.kwargs["input"]
        serialized = json.dumps(outbound)
        self.assertNotIn("input_image", serialized)
        self.assertNotIn("data:image", serialized)
        self.assertIn("IMAGE_WITHHELD_BY_PRIVACY_GUARD", serialized)

    def test_partial_ocr_with_missed_sideways_identifier_never_sends_original_pixels(self) -> None:
        original_image = _partial_ocr_image_data_url()
        harmless_record = {
            "text": "Synthetic company heading",
            "box": (25, 25, 220, 50),
            "boxes": [(25, 25, 220, 50)],
            "top": 25,
            "confidence": 97.0,
        }
        payload = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Analyze only safe corporate facts."},
                    {"type": "input_image", "image_url": original_image},
                ],
            }
        ]
        with patch("domain.privacy._ocr_line_records", return_value=[harmless_record]):
            outbound = self._call_and_capture(payload)

        serialized = json.dumps(outbound)
        self.assertNotIn("input_image", serialized)
        self.assertNotIn(original_image, serialized)
        self.assertNotIn("X1234567", serialized)
        self.assertIn("IMAGE_WITHHELD_BY_PRIVACY_GUARD", serialized)

    def test_public_extract_reports_partial_ocr_vision_degradation_for_both_minimization_modes(self) -> None:
        original_image = _partial_ocr_image_data_url()
        raw_image = base64.b64decode(original_image.split(",", 1)[1])
        harmless_record = {
            "text": "Synthetic company heading",
            "box": (25, 25, 220, 50),
            "boxes": [(25, 25, 220, 50)],
            "top": 25,
            "confidence": 97.0,
        }
        fake_client = MagicMock()
        fake_client.responses.create.return_value = _synthetic_fact_response()
        app = FastAPI()
        app.include_router(extract_router)
        app.dependency_overrides[require_extract_access] = lambda: None

        with patch(
            "services.extraction_service.route_uploaded_file",
            side_effect=lambda *_args, **_kwargs: _synthetic_hybrid_plan(original_image),
        ), patch(
            "services.extraction_service.build_deterministic_document_facts",
            return_value=(None, False, []),
        ), patch(
            "services.extraction_service.purge_expired_jobs"
        ), patch(
            "domain.privacy._ocr_line_records",
            return_value=[harmless_record],
        ), patch(
            "services.extraction_service.client",
            fake_client,
        ), patch(
            "services.extraction_service.ensure_upstream_ready"
        ), patch(
            "services.extraction_service.mark_upstream_success"
        ), patch(
            "socket.socket.connect",
            side_effect=AssertionError("network access is forbidden in this regression"),
        ), TestClient(app, raise_server_exceptions=False) as http_client:
            for strict_minimization in (False, True):
                with self.subTest(strict_minimization=strict_minimization), patch(
                    "services.routing_service._privacy_strict_minimization_enabled",
                    return_value=strict_minimization,
                ):
                    extraction_result_cache.clear()
                    fake_client.responses.create.reset_mock()
                    responses = [
                        http_client.post(
                            "/extract",
                            files={
                                "files": (
                                    "synthetic.png",
                                    io.BytesIO(raw_image),
                                    "image/png",
                                )
                            },
                        )
                        for _ in range(2)
                    ]

                # The second request must retain the same degradation via the
                # short-lived extraction cache without another provider call.
                self.assertEqual(fake_client.responses.create.call_count, 1)
                outbound = fake_client.responses.create.call_args.kwargs["input"]
                serialized_outbound = json.dumps(outbound)
                self.assertIn("Synthetic Target GmbH", serialized_outbound)
                self.assertIn("IMAGE_WITHHELD_BY_PRIVACY_GUARD", serialized_outbound)
                self.assertNotIn("input_image", serialized_outbound)
                self.assertNotIn(original_image, serialized_outbound)
                self.assertNotIn("X1234567", serialized_outbound)

                for response in responses:
                    self.assertEqual(response.status_code, 200, response.text)
                    payload = response.json()
                    ExtractionResultContract.model_validate(payload)
                    self.assertTrue(payload["partial"])
                    self.assertTrue(payload["degraded_mode"])
                    self.assertTrue(payload["quality"]["degraded_mode"])
                    self.assertNotEqual(payload["quality"]["evidence_coverage"], "complete")
                    self.assertIn(
                        VISION_INPUT_WITHHELD_AMBIGUITY,
                        payload["quality"]["ambiguity_flags"],
                    )
                    self.assertTrue(payload["degraded"]["minimization_starvation"])
                    privacy_errors = [
                        error
                        for error in payload["processing_errors"]
                        if error.get("type") == "privacy_guard"
                    ]
                    self.assertEqual(len(privacy_errors), 1)
                    self.assertEqual(
                        privacy_errors[0],
                        {
                            "code": "processing_error",
                            "message": "Upstream input was withheld by the privacy guard.",
                            "stage": "multimodal_guardrails",
                            "type": "privacy_guard",
                            "failure_category": "minimization_starvation",
                            "retryable": False,
                            "execution_mode": "multimodal",
                            "source_document_id": "document_0001",
                        },
                    )
                    self.assertNotIn("X1234567", response.text)

        extraction_result_cache.clear()

    def test_dense_partial_ocr_cannot_hide_identifier_inside_aggregate_line_box(self) -> None:
        image = Image.new("RGB", (1000, 1000), "white")
        draw = ImageDraw.Draw(image)
        records = []
        for index in range(80):
            top = 10 + index * 11
            bottom = top + 6
            left_box = (10, top, 330, bottom)
            right_box = (670, top, 990, bottom)
            draw.rectangle(left_box, fill="black")
            draw.rectangle(right_box, fill="black")
            records.append(
                {
                    "text": f"Synthetic safe row {index}",
                    # An aggregate line rectangle would incorrectly claim the
                    # unrecognized middle region as OCR-covered.
                    "box": (10, top, 990, bottom),
                    "boxes": [left_box, right_box],
                    "top": top,
                    "confidence": 98.0,
                }
            )
        draw.text((410, 450), "D0CUMENT N0 X1234567", fill="black")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        original_image = "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")
        payload = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Analyze safe corporate facts."},
                    {"type": "input_image", "image_url": original_image},
                ],
            }
        ]

        with patch("domain.privacy._ocr_line_records", return_value=records):
            outbound = self._call_and_capture(payload)

        serialized = json.dumps(outbound)
        self.assertNotIn("input_image", serialized)
        self.assertNotIn("data:image", serialized)
        self.assertNotIn(original_image, serialized)
        self.assertIn("IMAGE_WITHHELD_BY_PRIVACY_GUARD", serialized)

    def test_ocr_and_language_variants_are_redacted_without_removing_corporate_values(self) -> None:
        source = (
            "Docurnent nurnber: AB-1234-XYZ\n"
            "Pass-Nr.: P7654321\n"
            "Geburts datum: 1990-02-01\n"
            "Geb.-Datum: O1.O2.199O\n"
            "D0B: O1-O2-I99O\n"
            "D0CUMENT N0: X1234567\n"
            "P A S S P 0 R T N 0: Z7654321\n"
            "DATE 0F B1RTH: OB.IL.I99O\n"
            "Numéro du document FR123456\n"
            "Stammkapital EUR 35.000; FN 990001 z; Beteiligung 50 %\n"
            "Ergebnis 2024; Adobe workflow; Dokumentation abgeschlossen"
        )

        redacted = redact_identity_text_for_upstream(source)

        self.assertNotIn("AB-1234-XYZ", redacted)
        self.assertNotIn("P7654321", redacted)
        self.assertNotIn("1990-02-01", redacted)
        self.assertNotIn("O1.O2.199O", redacted)
        self.assertNotIn("O1-O2-I99O", redacted)
        self.assertNotIn("X1234567", redacted)
        self.assertNotIn("Z7654321", redacted)
        self.assertNotIn("OB.IL.I99O", redacted)
        self.assertNotIn("FR123456", redacted)
        self.assertIn("EUR 35.000", redacted)
        self.assertIn("FN 990001 z", redacted)
        self.assertIn("50 %", redacted)
        self.assertIn("Ergebnis 2024", redacted)
        self.assertIn("Adobe workflow", redacted)
        self.assertIn("Dokumentation abgeschlossen", redacted)


class PublicErrorAllowlistTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _request() -> Request:
        request = Request(
            {
                "type": "http",
                "http_version": "1.1",
                "method": "POST",
                "scheme": "https",
                "path": "/extract",
                "raw_path": b"/extract",
                "query_string": b"",
                "headers": [],
                "client": ("127.0.0.1", 1),
                "server": ("testserver", 443),
            }
        )
        request.state.request_id = "synthetic-request"
        return request

    async def test_sync_http_error_never_returns_mrz_or_document_identifiers_with_details_enabled(self) -> None:
        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", True):
            response = await http_exception_handler(
                self._request(),
                HTTPException(status_code=400, detail=IDENTITY_SECRET),
            )

        payload = json.loads(response.body)
        self.assertEqual(payload["error"]["code"], "bad_request")
        self.assertEqual(payload["error"]["message"], "Request could not be processed.")
        self.assertNotIn("details", payload["error"])
        self.assertNotIn("X1234567", response.body.decode())
        self.assertNotIn("MUSTERMANN", response.body.decode())

    def test_processing_error_uses_only_allowlisted_fields_and_standard_message(self) -> None:
        upstream_error = UpstreamServiceError(
            status_code=502,
            message=IDENTITY_SECRET,
            stage="entity_extraction",
            upstream_service="openai",
            error_kind="connection",
            details=IDENTITY_SECRET,
            upstream_status_code=500,
            failure_category="availability_failure",
        )
        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", True):
            payload = serialize_processing_error(upstream_error, default_stage="entity_extraction")

        self.assertEqual(payload["code"], "upstream_error")
        self.assertEqual(payload["message"], "Upstream document processing failed.")
        self.assertEqual(payload["type"], "connection")
        self.assertNotIn("details", payload)
        self.assertNotIn("X1234567", json.dumps(payload))
        self.assertNotIn("MUSTERMANN", json.dumps(payload))

    def test_new_and_historical_job_errors_drop_mrz_provider_and_exception_text(self) -> None:
        raw_error = {
            "code": "provider_dump_" + IDENTITY_SECRET,
            "message": IDENTITY_SECRET,
            "stage": IDENTITY_SECRET,
            "type": IDENTITY_SECRET,
            "details": IDENTITY_SECRET,
            "upstream_service": IDENTITY_SECRET,
        }
        job = ExtractionJob(
            job_id="synthetic-job",
            client_id="synthetic-client",
            request_id="synthetic-request",
            status="failed",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            files=["synthetic.pdf"],
            last_error=raw_error,
        )

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", True):
            new_error = build_job_error_payload(RuntimeError(IDENTITY_SECRET))
            historical_error = serialize_job(job)["error"]

        for payload in (new_error, historical_error):
            serialized = json.dumps(payload)
            self.assertEqual(payload["code"], "processing_error")
            self.assertEqual(payload["message"], "Document processing failed.")
            self.assertNotIn("details", payload)
            self.assertNotIn("X1234567", serialized)
            self.assertNotIn("MUSTERMANN", serialized)

    def test_historical_root_and_document_processing_errors_are_reprojected(self) -> None:
        raw_error = {
            "code": "provider_dump",
            "message": IDENTITY_SECRET,
            "stage": IDENTITY_SECRET,
            "type": IDENTITY_SECRET,
            "details": '{"provider_body":"' + IDENTITY_SECRET + '"}',
            "upstream_service": IDENTITY_SECRET,
            "source_document_id": "document_0001",
        }
        historical_result = {
            "document_result_type": "corporate",
            "corporate_result": {
                "documents": [
                    {
                        "source_document_id": "document_0001",
                        "processing_errors": [raw_error],
                    }
                ],
                "dossier": {
                    "scope": "all_documents",
                    "source_document_ids": ["document_0001"],
                    "unresolved_source_document_ids": ["document_0001"],
                    "target_count": 0,
                    "entity_count": 0,
                    "relationship_count": 0,
                },
            },
            "partial": True,
            "processing_errors": [raw_error],
        }

        with patch("domain.logging_utils.PUBLIC_ERROR_INCLUDE_DETAILS", True):
            projected = project_public_extraction_result(historical_result)

        errors = [
            projected["processing_errors"][0],
            projected["corporate_result"]["documents"][0]["processing_errors"][0],
        ]
        for error in errors:
            serialized = json.dumps(error)
            self.assertEqual(error["code"], "processing_error")
            self.assertEqual(error["message"], "Document processing failed.")
            self.assertEqual(error["type"], "processing_failure")
            self.assertEqual(error["source_document_id"], "document_0001")
            self.assertNotIn("details", error)
            self.assertNotIn("provider_body", serialized)
            self.assertNotIn("X1234567", serialized)
            self.assertNotIn("MUSTERMANN", serialized)


if __name__ == "__main__":
    unittest.main()
