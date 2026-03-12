import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError, APITimeoutError

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import main
from schemas import ChunkExtractionResult, Entity, FinalUBOResult, Relationship, UBOAnalysis


def make_openai_response(content: str):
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


async def fake_llm_final_ubo(_entities, _relationships, _ambiguities):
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
                    "control_basis": ["ownership"],
                    "chains": ["Alice Example -> Acme GmbH"],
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
    )


class ExtractHardeningTests(unittest.TestCase):
    def setUp(self):
        os.environ["KYCLARITY_API_KEY"] = "test-secret"
        self.client = TestClient(main.app, raise_server_exceptions=False)
        self.base_headers = {"X-API-Key": "test-secret"}
        self.default_patches = [
            patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5),
            patch.object(main, "llm_process_chunk", fake_llm_process_chunk),
            patch.object(main, "llm_final_ubo", fake_llm_final_ubo),
        ]
        for patcher in self.default_patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()
        os.environ.pop("KYCLARITY_API_KEY", None)

    def upload(self, *, files=None, headers=None):
        return self.client.post(
            "/extract",
            headers=self.base_headers if headers is None else headers,
            files=files if files is not None else {"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )

    def assert_error(self, response, status_code, code, message):
        self.assertEqual(response.status_code, status_code)
        payload = response.json()
        self.assertEqual(payload["error"]["code"], code)
        self.assertEqual(payload["error"]["message"], message)
        self.assertTrue(payload["error"]["request_id"])
        self.assertEqual(response.headers["X-Request-ID"], payload["error"]["request_id"])

    def test_extract_missing_header_returns_401(self):
        response = self.upload(headers={})
        self.assert_error(response, 401, "unauthorized", "Invalid or missing API key")

    def test_extract_wrong_key_returns_401(self):
        response = self.upload(headers={"X-API-Key": "wrong-secret"})
        self.assert_error(response, 401, "unauthorized", "Invalid or missing API key")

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

    def test_invalid_request_returns_422_with_request_id(self):
        response = self.client.post("/extract", headers=self.base_headers)
        self.assert_error(response, 422, "validation_error", "Invalid request payload.")

    def test_empty_upload_returns_400(self):
        response = self.upload(files={"files": ("empty.txt", io.BytesIO(b""), "text/plain")})
        self.assert_error(response, 400, "bad_request", "Uploaded file 'empty.txt' is empty.")

    def test_wrong_file_type_returns_415(self):
        response = self.upload(files={"files": ("malware.exe", io.BytesIO(b"abc"), "application/octet-stream")})
        self.assert_error(
            response,
            415,
            "unsupported_media_type",
            "Uploaded file 'malware.exe' has an unsupported file type.",
        )

    def test_wrong_content_type_returns_415(self):
        response = self.upload(files={"files": ("valid.txt", io.BytesIO(b"abc"), "application/xml")})
        self.assert_error(
            response,
            415,
            "unsupported_media_type",
            "Uploaded file 'valid.txt' has an unsupported content type.",
        )

    def test_oversized_upload_returns_413(self):
        with patch.object(main, "MAX_UPLOAD_SIZE_BYTES", 5):
            response = self.upload(files={"files": ("large.txt", io.BytesIO(b"123456"), "text/plain")})
        self.assert_error(
            response,
            413,
            "payload_too_large",
            "Uploaded file 'large.txt' exceeds the maximum allowed size.",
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

        self.assert_error(response, 504, "upstream_timeout", "Upstream timeout during document analysis.")

    def test_upstream_connection_error_returns_503(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        for patcher in reversed(self.default_patches):
            patcher.stop()
        with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
            with patch.object(main.client.responses, "create", side_effect=APIConnectionError(request=request)):
                response = self.upload()
        for patcher in self.default_patches:
            patcher.start()

        self.assert_error(response, 503, "upstream_unavailable", "Upstream connection error during document analysis.")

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

        self.assert_error(response, 502, "upstream_error", "Upstream service returned an error.")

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
        final_json = json_string((awaitable_final_payload()))

        with patch.object(main, "OPENAI_MODEL", "gpt-5.2"):
            with patch.object(main, "OPENAI_SERVICE_TIER", "flex"):
                with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                    with patch.object(
                        main.client.responses,
                        "create",
                        side_effect=[make_openai_response(chunk_json), make_openai_response(final_json)],
                    ) as create_mock:
                        response = self.upload()

        for patcher in self.default_patches:
            patcher.start()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(create_mock.call_count, 2)
        for call in create_mock.call_args_list:
            self.assertEqual(call.kwargs["model"], "gpt-5.2")
            self.assertEqual(call.kwargs["service_tier"], "flex")

    def test_schema_validation_failure_retries_and_returns_502(self):
        for patcher in reversed(self.default_patches):
            patcher.stop()

        invalid_chunk = json_string({"entities": [{}], "relationships": [], "ambiguities": []})
        with patch.object(main, "OPENAI_MAX_RETRIES", 1):
            with patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world " * 5):
                with patch.object(
                    main.client.responses,
                    "create",
                    side_effect=[make_openai_response(invalid_chunk), make_openai_response(invalid_chunk)],
                ):
                    response = self.upload()

        for patcher in self.default_patches:
            patcher.start()

        self.assert_error(response, 502, "upstream_error", "Invalid upstream response.")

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

    def test_prefilter_keeps_relevant_segments_and_skips_noise(self):
        relevant = main.DocumentSegment(source_file="a.pdf", page=1, text="Alice owns 75% of Acme GmbH.")
        noise = main.DocumentSegment(source_file="a.pdf", page=2, text="This page contains decorative footer text only.")
        filtered = main.filter_relevant_segments([relevant, noise])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].page, 1)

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
        payload = main.build_response_payload(FinalUBOResult.model_validate(awaitable_final_payload()))
        self.assertEqual(payload["entities"][0]["id"], "entity-1")
        self.assertEqual(payload["entities"][0]["type"], "company")
        self.assertNotIn("entity_id", payload["entities"][0])
        self.assertNotIn("entity_type", payload["entities"][0])
        self.assertEqual(payload["relationships"][0]["id"], "rel-1")
        self.assertEqual(payload["relationships"][0]["from"], "Alice Example")
        self.assertEqual(payload["relationships"][0]["to"], "Acme GmbH")
        self.assertEqual(payload["relationships"][0]["type"], "owns")
        self.assertNotIn("relationship_id", payload["relationships"][0])
        self.assertNotIn("from_entity_name", payload["relationships"][0])
        self.assertNotIn("to_entity_name", payload["relationships"][0])
        self.assertNotIn("relationship_type", payload["relationships"][0])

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
                    "control_basis": ["ownership"],
                    "chains": ["Alice Example -> Acme GmbH"],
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


def json_string(payload):
    return json.dumps(payload)


if __name__ == "__main__":
    unittest.main()
