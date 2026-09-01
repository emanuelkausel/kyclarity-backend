from __future__ import annotations

import copy
import unittest
from datetime import datetime, timezone

from domain.source_provenance import AvailabilityStatus, SourceAuthority, SourceCategory, SourceEnvironment
from services.registry.firmenakte_mapper import map_firmenakte_response


RETRIEVED_AT = datetime(2026, 2, 10, 9, 30, tzinfo=timezone.utc)
UPDATED_AT = "2026-02-09T18:00:00+01:00"


def complete_payload(*, status: str = "ACTIVE", directors: list[dict[str, str]] | None = None) -> dict[str, object]:
    return {
        "schema_version": "1",
        "outcome": "success",
        "company": {
            "record_id": "synthetic-record-100",
            "registration_number": " fn 123456 A ",
            "company_name": "Synthetic Mapping GmbH",
            "legal_form": "GMBH",
            "status": status,
            "registered_address": "Teststraße 10, 1010 Wien",
            "managing_directors": directors
            if directors is not None
            else [{"name": "Erika Beispiel", "role": "managing_director"}],
            "updated_at": UPDATED_AT,
        },
    }


def observations_by_field(snapshot: object) -> dict[str, list[object]]:
    result: dict[str, list[object]] = {}
    for item in snapshot.observations:
        result.setdefault(item.normalized_field, []).append(item)
    return result


class FirmenakteValidMappingTests(unittest.TestCase):
    def test_complete_company_maps_explicit_fields_and_fixed_source(self):
        snapshot = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
        )
        fields = observations_by_field(snapshot)

        self.assertEqual(snapshot.availability, AvailabilityStatus.AVAILABLE)
        self.assertEqual(snapshot.missing_fields, ())
        self.assertEqual(fields["company.registration_number"][0].normalized_value, "FN 123456a")
        self.assertEqual(fields["company.name"][0].display_value, "Synthetic Mapping GmbH")
        self.assertEqual(fields["company.name"][0].normalized_value, "synthetic mapping gmbh")
        self.assertEqual(fields["company.legal_form"][0].normalized_value, "GmbH")
        self.assertEqual(fields["company.status"][0].normalized_value, "active")
        self.assertEqual(fields["company.registered_address"][0].display_value, "Teststraße 10, 1010 Wien")
        self.assertEqual(len(fields["company.managing_director"]), 1)
        self.assertEqual(snapshot.retrieved_at, RETRIEVED_AT)
        self.assertEqual(snapshot.effective_at.isoformat(), "2026-02-09T18:00:00+01:00")

        source = snapshot.source
        self.assertEqual(source.source_id, "firmenakte_at")
        self.assertEqual(source.provider_name, "Firmenakte")
        self.assertEqual(source.category, SourceCategory.COMMERCIAL_REGISTRY_AGGREGATOR)
        self.assertEqual(source.authority, SourceAuthority.COMMERCIAL)
        self.assertNotEqual(source.authority, SourceAuthority.OFFICIAL)
        self.assertEqual(source.environment, SourceEnvironment.PRODUCTION)
        self.assertEqual(source.retrieval_method, "api")
        self.assertTrue(all(item.source == source for item in snapshot.observations))

    def test_inactive_status_is_mapped_explicitly(self):
        snapshot = map_firmenakte_response(
            complete_payload(status="INACTIVE"), retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
        )
        self.assertEqual(observations_by_field(snapshot)["company.status"][0].normalized_value, "inactive")

    def test_multiple_directors_are_separate_stably_ordered_observations(self):
        payload = complete_payload(
            directors=[
                {"name": "Zora Beispiel", "role": "managing_director"},
                {"name": "Anna Beispiel", "role": "managing_director"},
            ]
        )
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")
        directors = observations_by_field(snapshot)["company.managing_director"]
        self.assertEqual([item.display_value for item in directors], ["Anna Beispiel", "Zora Beispiel"])
        self.assertEqual(len({item.observation_id for item in directors}), 2)

    def test_serialization_and_ids_are_deterministic(self):
        first = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
        )
        second = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
        )
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertEqual(first.model_dump_json(), second.model_dump_json())
        self.assertEqual(
            [item.observation_id for item in first.observations],
            [item.observation_id for item in second.observations],
        )

    def test_no_artificial_confidence_is_assigned(self):
        snapshot = map_firmenakte_response(
            complete_payload(), retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
        )
        self.assertTrue(all(item.extraction_confidence is None for item in snapshot.observations))
        self.assertTrue(all(item.entity_match_confidence is None for item in snapshot.observations))


class FirmenaktePartialAndStrictnessTests(unittest.TestCase):
    def test_optional_fields_can_be_absent_without_empty_observations(self):
        payload = complete_payload(directors=[])
        company = payload["company"]
        company.pop("registered_address")
        company.pop("updated_at")
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")

        self.assertEqual(snapshot.availability, AvailabilityStatus.PARTIAL)
        self.assertIn("company.registered_address", snapshot.missing_fields)
        self.assertIn("company.managing_director", snapshot.missing_fields)
        self.assertIsNone(snapshot.effective_at)
        self.assertTrue(all(item.normalized_value != "" for item in snapshot.observations))
        self.assertNotIn("company.registered_address", observations_by_field(snapshot))
        self.assertNotIn("company.managing_director", observations_by_field(snapshot))

    def test_missing_essential_identity_is_explicit_failure(self):
        for field in ("registration_number", "company_name"):
            with self.subTest(field=field):
                payload = complete_payload()
                payload["company"].pop(field)
                snapshot = map_firmenakte_response(
                    payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
                )
                self.assertEqual(snapshot.availability, AvailabilityStatus.UNAVAILABLE)
                self.assertEqual(snapshot.failure_classification, "incomplete_identity")
                self.assertEqual(snapshot.observations, ())

    def test_malformed_registration_number_is_not_silently_mapped(self):
        payload = complete_payload()
        payload["company"]["registration_number"] = "123456"
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")
        self.assertEqual(snapshot.failure_classification, "invalid_response")
        self.assertEqual(snapshot.observations, ())

    def test_wrong_types_unknown_codes_and_ambiguous_roles_are_invalid(self):
        mutations = (
            ("wrong_type", lambda company: company.update({"company_name": ["Synthetic Mapping GmbH"]})),
            ("legal_form", lambda company: company.update({"legal_form": "SE"})),
            ("status", lambda company: company.update({"status": "UNKNOWN"})),
            (
                "person_role",
                lambda company: company.update(
                    {"managing_directors": [{"name": "Erika Beispiel", "role": "shareholder"}]}
                ),
            ),
        )
        for label, mutate in mutations:
            with self.subTest(case=label):
                payload = complete_payload()
                mutate(payload["company"])
                snapshot = map_firmenakte_response(
                    payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100"
                )
                self.assertEqual(snapshot.failure_classification, "invalid_response")
                self.assertEqual(snapshot.observations, ())

    def test_unknown_outer_fields_are_ignored_but_never_retained(self):
        payload = complete_payload()
        payload["authorization"] = "synthetic-secret-value"
        payload["raw_response"] = {"arbitrary": "provider content"}
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")
        serialized = snapshot.model_dump_json()
        self.assertEqual(snapshot.availability, AvailabilityStatus.AVAILABLE)
        self.assertNotIn("synthetic-secret-value", serialized)
        self.assertNotIn("raw_response", serialized)
        self.assertNotIn("authorization", serialized)

    def test_mapped_nested_unknown_fields_are_rejected(self):
        payload = complete_payload()
        payload["company"]["shareholders"] = [{"name": "Synthetic Owner"}]
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")
        self.assertEqual(snapshot.failure_classification, "invalid_response")
        self.assertEqual(snapshot.observations, ())

    def test_mapper_does_not_mutate_or_retain_input(self):
        payload = complete_payload()
        before = copy.deepcopy(payload)
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")
        self.assertEqual(payload, before)
        self.assertFalse(hasattr(snapshot, "raw_response"))
        self.assertFalse(hasattr(snapshot, "provider_payload"))

    def test_mapper_creates_no_ownership_or_ubo_observations(self):
        payload = complete_payload()
        payload["ownership"] = {"ubo": "Synthetic Person", "percentage": 100}
        snapshot = map_firmenakte_response(payload, retrieved_at=RETRIEVED_AT, subject_entity_reference="subject-100")
        fields = {item.normalized_field for item in snapshot.observations}
        self.assertFalse(any("ownership" in field or "ubo" in field for field in fields))


class FirmenakteFailureMappingTests(unittest.TestCase):
    def test_typed_provider_failures_create_empty_unavailable_snapshots(self):
        expected = {
            "not_found": "not_found",
            "unavailable": "provider_unavailable",
            "rate_limited": "rate_limited",
            "unauthorized": "unauthorized",
        }
        for outcome, failure_classification in expected.items():
            with self.subTest(outcome=outcome):
                snapshot = map_firmenakte_response(
                    {"schema_version": "1", "outcome": outcome},
                    retrieved_at=RETRIEVED_AT,
                    subject_entity_reference="subject-100",
                )
                self.assertEqual(snapshot.availability, AvailabilityStatus.UNAVAILABLE)
                self.assertEqual(snapshot.failure_classification, failure_classification)
                self.assertEqual(snapshot.observations, ())

    def test_malformed_response_and_unsupported_version_are_distinct(self):
        malformed = map_firmenakte_response(
            {"schema_version": "1", "outcome": "success", "company": "wrong-type"},
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="subject-100",
        )
        unsupported = map_firmenakte_response(
            {"schema_version": "2", "outcome": "success"},
            retrieved_at=RETRIEVED_AT,
            subject_entity_reference="subject-100",
        )
        self.assertEqual(malformed.failure_classification, "invalid_response")
        self.assertEqual(unsupported.failure_classification, "unsupported_schema")


if __name__ == "__main__":
    unittest.main()
