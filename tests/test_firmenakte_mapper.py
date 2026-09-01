from __future__ import annotations

import copy
import unittest
from datetime import datetime, timezone

from domain.source_provenance import AvailabilityStatus, SourceAuthority, SourceCategory, SourceEnvironment
from services.registry.firmenakte_mapper import FirmenakteBusinessDetailDTO, map_firmenakte_response


RETRIEVED_AT = datetime(2026, 8, 20, 9, 30, tzinfo=timezone.utc)
CRAWLED_AT = "2026-08-19T18:00:00Z"


def complete_payload(*, is_active: bool = True, assignments: list[dict[str, object]] | None = None) -> dict[str, object]:
    """Minimal fictional payload shaped like official BusinessDetailResponse."""

    return {
        "fnr": "987654z",
        "name": "Fiktivtal Technik GmbH",
        "legalForm": {"code": "GMBH", "text": "Gesellschaft mit beschränkter Haftung"},
        "lastCrawledAt": CRAWLED_AT,
        "isActive": is_active,
        "addresses": [
            {
                "street": "Musterweg",
                "houseNumber": "7",
                "zipCode": "9999",
                "city": "Fiktivtal",
                "country": "Österreich",
            }
        ],
        "assignments": assignments or [],
    }


def confirmed_production_shape_payload() -> dict[str, object]:
    """Synthetic projection of the confirmed production response structure."""

    payload = complete_payload(
        assignments=[
            {
                "person": "synthetic-unmapped-person-shape",
                "functionCode": {"value": "synthetic-unmapped-function"},
            }
        ]
    )
    payload["legalForm"] = {
        "code": "GMBH",
        "createdAt": "2031-01-01T00:00:00Z",
        "updatedAt": "2031-01-02T00:00:00Z",
        "text": "Gesellschaft mit beschränkter Haftung",
    }
    payload["addresses"] = [
        {
            "id": 7001,
            "fnr": "987654z",
            "createdAt": "2031-01-01T00:00:00Z",
            "updatedAt": "2031-01-02T00:00:00Z",
            "street": "Musterweg",
            "houseNumber": "7",
            "zipCode": "9999",
            "city": "Fiktivtal",
            "country": "Österreich",
            "hash": "synthetic-address-hash",
            "latitude": 0.0,
            "longitude": 0.0,
            "futureAdministrativeField": "synthetic-unmapped-address-value",
        }
    ]
    payload.update(
        {
            "euid": "synthetic-euid",
            "purpose": "Synthetic unmapped purpose",
            "court": {"name": "Synthetic unmapped court"},
            "createdAt": "2031-01-01T00:00:00Z",
            "updatedAt": "2031-01-02T00:00:00Z",
            "isScheinunternehmen": False,
            "scheinunternehmenKundmachungen": [{"id": "synthetic-notice"}],
            "gisaLicenses": [{"id": "synthetic-gisa"}],
            "legalRecords": [{"id": "synthetic-record"}],
            "documents": [{"id": "synthetic-document"}],
            "parsedJahresabschluesse": [{"amount": "synthetic-financial"}],
            "latestKeyFigures": {"employees": 7},
            "oenaces": ["synthetic-oenace"],
            "edikte": [{"id": "synthetic-edict"}],
            "futureTopLevelSection": {"value": "synthetic-future-value"},
        }
    )
    return payload


def observations_by_field(snapshot: object) -> dict[str, list[object]]:
    result: dict[str, list[object]] = {}
    for item in snapshot.observations:
        result.setdefault(item.normalized_field, []).append(item)
    return result


class FirmenakteOfficialContractTests(unittest.TestCase):
    def test_direct_business_detail_response_maps_verified_fields(self):
        snapshot = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        fields = observations_by_field(snapshot)

        self.assertEqual(snapshot.availability, AvailabilityStatus.AVAILABLE)
        self.assertEqual(fields["company.registration_number"][0].normalized_value, "987654z")
        self.assertEqual(fields["company.name"][0].display_value, "Fiktivtal Technik GmbH")
        self.assertEqual(fields["company.legal_form"][0].normalized_value, "gmbh")
        self.assertEqual(
            fields["company.legal_form"][0].display_value,
            "Gesellschaft mit beschränkter Haftung",
        )
        self.assertEqual(fields["company.status"][0].normalized_value, "active")
        self.assertEqual(
            fields["company.registered_address"][0].display_value,
            "Musterweg 7, 9999 Fiktivtal, Österreich",
        )
        self.assertEqual(snapshot.retrieved_at, RETRIEVED_AT)
        self.assertEqual(snapshot.effective_at.isoformat(), "2026-08-19T18:00:00+00:00")
        self.assertEqual(snapshot.source.source_record_reference, "business:987654z")

    def test_source_classification_remains_commercial_and_non_official(self):
        snapshot = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        source = snapshot.source
        self.assertEqual(source.source_id, "firmenakte_at")
        self.assertEqual(source.provider_name, "Firmenakte")
        self.assertEqual(source.category, SourceCategory.COMMERCIAL_REGISTRY_AGGREGATOR)
        self.assertEqual(source.authority, SourceAuthority.COMMERCIAL)
        self.assertNotEqual(source.authority, SourceAuthority.OFFICIAL)
        self.assertEqual(source.environment, SourceEnvironment.PRODUCTION)
        self.assertEqual(source.retrieval_method, "api")

    def test_inactive_boolean_maps_without_inference(self):
        snapshot = map_firmenakte_response(
            complete_payload(is_active=False),
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="synthetic-subject",
        )
        self.assertEqual(observations_by_field(snapshot)["company.status"][0].normalized_value, "inactive")

    def test_first_documented_address_is_used_as_geschaeftsanschrift(self):
        payload = complete_payload()
        payload["addresses"].append(
            {"street": "Nebenweg", "houseNumber": "2", "zipCode": "9998", "city": "Nebenort"}
        )
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        address = observations_by_field(snapshot)["company.registered_address"][0]
        self.assertIn("Musterweg", address.display_value)
        self.assertNotIn("Nebenweg", address.display_value)

    def test_assignments_are_discarded_without_current_role_semantics(self):
        payload = complete_payload(
            assignments=[
                {
                    "fnr": "987654z",
                    "vnr": "4",
                    "pnr": "1",
                    "personId": "alex-fiktiv-x",
                    "functionCode": "GF",
                    "person": {"id": "alex-fiktiv-x", "firstName": "Alex", "lastName": "Fiktiv"},
                },
                {
                    "fnr": "987654z",
                    "vnr": "2",
                    "pnr": "2",
                    "personId": "bea-muster-x",
                    "functionCode": "GF",
                    "person": {"id": "bea-muster-x", "firstName": "Bea", "lastName": "Muster"},
                },
            ]
        )
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        self.assertNotIn("company.managing_director", observations_by_field(snapshot))
        self.assertNotIn("company.managing_director", snapshot.missing_fields)

    def test_nullable_documented_fields_produce_partial_snapshot(self):
        payload = complete_payload()
        payload["legalForm"] = None
        payload["lastCrawledAt"] = None
        payload["addresses"] = []
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        self.assertEqual(snapshot.availability, AvailabilityStatus.PARTIAL)
        self.assertIn("company.legal_form", snapshot.missing_fields)
        self.assertIn("company.registered_address", snapshot.missing_fields)
        self.assertIsNone(snapshot.effective_at)
        self.assertTrue(all(item.normalized_value != "" for item in snapshot.observations))

    def test_legal_form_uses_documented_code_and_text_without_closed_enum(self):
        payload = complete_payload()
        payload["legalForm"] = {"code": "FIK", "text": "Fiktive Rechtsform"}
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        legal_form = observations_by_field(snapshot)["company.legal_form"][0]
        self.assertEqual(legal_form.normalized_value, "fik")
        self.assertEqual(legal_form.display_value, "Fiktive Rechtsform")

    def test_legal_form_text_is_preserved_when_optional_code_is_missing(self):
        payload = complete_payload()
        payload["legalForm"] = {"text": "Gesellschaft mit beschränkter Haftung"}
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        legal_form = observations_by_field(snapshot)["company.legal_form"][0]
        self.assertEqual(legal_form.normalized_value, "gesellschaftmitbeschrankterhaftung")
        self.assertEqual(legal_form.display_value, "Gesellschaft mit beschränkter Haftung")
        self.assertNotIn("company.legal_form", snapshot.missing_fields)

    def test_deterministic_ids_serialization_and_no_confidence(self):
        first = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        second = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        self.assertEqual(first.model_dump_json(), second.model_dump_json())
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertTrue(all(item.extraction_confidence is None for item in first.observations))
        self.assertTrue(all(item.entity_match_confidence is None for item in first.observations))

    def test_generated_dto_schema_uses_official_field_aliases_and_types(self):
        schema = FirmenakteBusinessDetailDTO.model_json_schema(by_alias=True)
        properties = schema["properties"]
        expected = {"fnr", "name", "legalForm", "lastCrawledAt", "isActive", "addresses"}
        self.assertTrue(expected.issubset(properties))
        self.assertNotIn("assignments", properties)
        self.assertEqual(properties["isActive"]["anyOf"][0]["type"], "boolean")
        self.assertEqual(properties["addresses"]["type"], "array")


class FirmenakteStrictnessAndFailureTests(unittest.TestCase):
    def test_missing_identity_and_noncanonical_fnr_are_distinct_failures(self):
        payload = complete_payload()
        payload.pop("name")
        missing = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        malformed_payload = complete_payload()
        malformed_payload["fnr"] = "FN 0987654 Z"
        malformed = map_firmenakte_response(
            malformed_payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        self.assertEqual(missing.failure_classification, "incomplete_identity")
        self.assertEqual(malformed.failure_classification, "invalid_response")

    def test_wrong_mapped_types_and_malformed_nested_fields_are_rejected(self):
        mutations = (
            lambda payload: payload.update({"isActive": "true"}),
            lambda payload: payload.update({"addresses": "not-an-array"}),
            lambda payload: payload.update({"legalForm": {"code": "GMBH"}}),
            lambda payload: payload.update({"legalForm": {"code": {"bad": "type"}, "text": "Fiktiv"}}),
            lambda payload: payload.update(
                {"addresses": [{"street": "Musterweg", "houseNumber": {"bad": "type"}}]}
            ),
            lambda payload: payload.update({"lastCrawledAt": "not-a-date"}),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                payload = complete_payload()
                mutate(payload)
                snapshot = map_firmenakte_response(
                    payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
                )
                self.assertEqual(snapshot.failure_classification, "invalid_response")
                self.assertEqual(snapshot.observations, ())

    def test_confirmed_production_shape_is_projected_without_retention(self):
        payload = confirmed_production_shape_payload()
        before = copy.deepcopy(payload)
        snapshot = map_firmenakte_response(
            payload,
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="synthetic-subject",
        )
        fields = observations_by_field(snapshot)
        serialized = snapshot.model_dump_json()

        self.assertEqual(snapshot.availability, AvailabilityStatus.AVAILABLE)
        self.assertEqual(
            fields["company.registered_address"][0].display_value,
            "Musterweg 7, 9999 Fiktivtal, Österreich",
        )
        self.assertEqual(fields["company.legal_form"][0].normalized_value, "gmbh")
        self.assertEqual(payload, before)
        self.assertFalse(hasattr(snapshot, "raw_response"))
        self.assertFalse(hasattr(snapshot, "provider_payload"))
        for discarded in (
            "createdAt",
            "updatedAt",
            "synthetic-address-hash",
            "latitude",
            "longitude",
            "futureAdministrativeField",
            "assignments",
            "synthetic-unmapped-person-shape",
            "synthetic-financial",
            "synthetic-document",
            "synthetic-gisa",
            "synthetic-euid",
            "Synthetic unmapped court",
            "Synthetic unmapped purpose",
            "synthetic-future-value",
        ):
            self.assertNotIn(discarded, serialized)

    def test_unmapped_official_and_unknown_fields_are_ignored_not_retained(self):
        payload = complete_payload()
        payload.update(
            {
                "latestKeyFigures": {"employees": 12},
                "documents": [{"documentKey": "synthetic-document"}],
                "ownership": {"ubo": "Synthetic Person"},
                "authorization": "synthetic-placeholder",
            }
        )
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        serialized = snapshot.model_dump_json()
        self.assertEqual(snapshot.availability, AvailabilityStatus.AVAILABLE)
        for forbidden in ("employees", "documentKey", "ownership", "authorization", "synthetic-placeholder"):
            self.assertNotIn(forbidden, serialized)

    def test_input_is_not_mutated_or_retained(self):
        payload = complete_payload()
        before = copy.deepcopy(payload)
        snapshot = map_firmenakte_response(
            payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="synthetic-subject"
        )
        self.assertEqual(payload, before)
        self.assertFalse(hasattr(snapshot, "raw_response"))
        self.assertFalse(hasattr(snapshot, "provider_payload"))

    def test_documented_error_statuses_use_documented_body_shapes(self):
        cases = (
            (400, {"title": "Invalid request", "status": 400}, "invalid_response"),
            (401, {"error": "Unauthorized"}, "unauthorized"),
            (404, {"title": "Not found", "status": 404}, "not_found"),
            (429, {"error": "Rate limit exceeded"}, "rate_limited"),
            (500, {"title": "Server error", "status": 500}, "provider_unavailable"),
        )
        for status, body, expected in cases:
            with self.subTest(status=status):
                snapshot = map_firmenakte_response(
                    body,
                    http_status=status,
                    retrieved_at=RETRIEVED_AT,
                    subject_entity_reference="synthetic-subject",
                )
                self.assertEqual(snapshot.failure_classification, expected)
                self.assertEqual(snapshot.observations, ())

    def test_cloudflare_403_is_access_denied_without_body_validation(self):
        snapshot = map_firmenakte_response(
            {"untrusted_edge_body": "synthetic content"},
            http_status=403,
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="synthetic-subject",
        )
        self.assertEqual(snapshot.failure_classification, "access_denied")
        self.assertEqual(snapshot.observations, ())
        self.assertNotIn("untrusted_edge_body", snapshot.model_dump_json())

    def test_wrong_error_body_and_undocumented_status_are_not_invented(self):
        malformed = map_firmenakte_response(
            {"title": "wrong body"},
            http_status=401,
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="synthetic-subject",
        )
        undocumented = map_firmenakte_response(
            {},
            http_status=503,
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="synthetic-subject",
        )
        self.assertEqual(malformed.failure_classification, "invalid_response")
        self.assertEqual(undocumented.failure_classification, "unexpected_provider_response")


if __name__ == "__main__":
    unittest.main()
