from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from domain.source_provenance import (
    AvailabilityStatus,
    ComparisonType,
    EscalationCategory,
    FreshnessPolicy,
    ObservationMetadata,
    SourceAuthority,
    SourceCategory,
    SourceEnvironment,
    SourceIdentity,
    SourceObservation,
    SourceSnapshot,
    compare_observations,
    compare_snapshots,
)


NOW = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)


def source(
    source_id: str,
    *,
    authority: SourceAuthority = SourceAuthority.DERIVED,
    category: SourceCategory = SourceCategory.DETERMINISTIC_PARSER,
) -> SourceIdentity:
    return SourceIdentity(
        source_id=source_id,
        category=category,
        authority=authority,
        retrieval_method="local_parse",
        environment=SourceEnvironment.TEST,
    )


def observation(
    observation_id: str,
    field: str,
    value: object,
    *,
    source_identity: SourceIdentity | None = None,
    effective_at: datetime | None = NOW,
    retrieved_at: datetime = NOW,
    extraction_confidence: float | None = 0.9,
    entity_match_confidence: float | None = 0.95,
    value_type: str = "string",
) -> SourceObservation:
    return SourceObservation(
        observation_id=observation_id,
        normalized_field=field,
        normalized_value=value,
        value_type=value_type,
        source=source_identity or source("parser"),
        retrieved_at=retrieved_at,
        effective_at=effective_at,
        extraction_method="deterministic_parser",
        extraction_confidence=extraction_confidence,
        entity_match_confidence=entity_match_confidence,
    )


class SourceProvenanceValidationTests(unittest.TestCase):
    def test_timestamps_must_be_timezone_aware(self):
        with self.assertRaisesRegex(ValidationError, "timezone-aware"):
            observation("one", "company_name", "Example GmbH", retrieved_at=datetime(2026, 1, 1))
        with self.assertRaisesRegex(ValidationError, "timezone-aware"):
            observation("one", "company_name", "Example GmbH", effective_at=datetime(2026, 1, 1))

    def test_confidences_are_independent_and_bounded(self):
        item = observation(
            "one",
            "company_name",
            "Example GmbH",
            extraction_confidence=0.2,
            entity_match_confidence=0.9,
        )
        self.assertEqual(item.extraction_confidence, 0.2)
        self.assertEqual(item.entity_match_confidence, 0.9)
        with self.assertRaises(ValidationError):
            observation("bad", "company_name", "Example GmbH", extraction_confidence=1.01)
        with self.assertRaises(ValidationError):
            observation("bad", "company_name", "Example GmbH", entity_match_confidence=-0.01)

    def test_invalid_category_and_empty_strings_are_rejected(self):
        payload = source("parser").model_dump()
        payload["category"] = "firmenakte"
        with self.assertRaises(ValidationError):
            SourceIdentity.model_validate(payload)
        with self.assertRaisesRegex(ValidationError, "empty string"):
            observation("one", "company_name", "")
        with self.assertRaisesRegex(ValidationError, "empty string"):
            SourceIdentity(
                source_id=" ",
                category=SourceCategory.MOCK_TEST,
                authority=SourceAuthority.UNKNOWN,
                retrieval_method="fixture",
            )

    def test_sensitive_or_raw_metadata_is_forbidden(self):
        for forbidden_key in ("authorization", "api_key", "token", "password", "cookie", "raw_response", "raw_html", "ocr_text"):
            with self.subTest(forbidden_key=forbidden_key), self.assertRaises(ValidationError):
                ObservationMetadata.model_validate({forbidden_key: "secret-or-content"})
        with self.assertRaises(ValidationError):
            SourceObservation.model_validate(
                {
                    **observation("one", "company_name", "Example GmbH").model_dump(),
                    "raw_response": {"company": "Example GmbH"},
                }
            )
        with self.assertRaisesRegex(ValidationError, "secret-like"):
            SourceIdentity(
                source_id="registry",
                category=SourceCategory.OFFICIAL_REGISTRY,
                authority=SourceAuthority.OFFICIAL,
                retrieval_method="Authorization: Bearer abcdefghijklmnop",
            )

    def test_serialization_is_deterministic_and_model_is_immutable(self):
        item = observation("one", "company_name", "Example GmbH")
        self.assertEqual(item.model_dump_json(), item.model_dump_json())
        with self.assertRaises(ValidationError):
            item.normalized_value = "Changed GmbH"


class SourceProvenanceComparisonTests(unittest.TestCase):
    def assert_type(self, expected: ComparisonType, *items: SourceObservation, **kwargs: object) -> None:
        results = compare_observations(items, **kwargs)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].comparison_type, expected)

    def test_exact_and_normalized_company_name_agreement(self):
        self.assert_type(
            ComparisonType.AGREEMENT,
            observation("a", "company_name", "Example GmbH"),
            observation("b", "company_name", "Example GmbH"),
        )
        self.assert_type(
            ComparisonType.AGREEMENT,
            observation("a", "company_name", "Müller Gesellschaft m.b.H."),
            observation("b", "company_name", "Muller GmbH"),
        )

    def test_legal_form_agreement_and_mismatch(self):
        self.assert_type(
            ComparisonType.AGREEMENT,
            observation("a", "legal_form", "Ges.m.b.H."),
            observation("b", "legal_form", "GmbH"),
        )
        self.assert_type(
            ComparisonType.VALUE_MISMATCH,
            observation("a", "legal_form", "GmbH"),
            observation("b", "legal_form", "AG"),
        )

    def test_registration_number_mismatch_and_missing_are_distinct(self):
        self.assert_type(
            ComparisonType.VALUE_MISMATCH,
            observation("a", "company_registration_number", "FN 100 a"),
            observation("b", "company_registration_number", "FN 200 b"),
        )
        self.assert_type(
            ComparisonType.MISSING_FROM_ONE_SOURCE,
            observation("a", "company_registration_number", None),
            observation("b", "company_registration_number", "FN 200 b"),
        )

    def test_different_effective_dates_are_surfaced(self):
        self.assert_type(
            ComparisonType.TEMPORAL_DIFFERENCE,
            observation("a", "company_status", "active", effective_at=NOW - timedelta(days=1)),
            observation("b", "company_status", "ACTIVE", effective_at=NOW),
        )

    def test_stale_observation_requires_explicit_policy(self):
        policy = FreshnessPolicy(maximum_age_seconds=3600, reference_time=NOW)
        self.assert_type(
            ComparisonType.STALE_OBSERVATION,
            observation("a", "company_status", "active", retrieved_at=NOW - timedelta(hours=2)),
            observation("b", "company_status", "active"),
            freshness_policy=policy,
        )

    def test_managing_director_uses_safe_normalization(self):
        self.assert_type(
            ComparisonType.AGREEMENT,
            observation("a", "managing_director_name", "Dr. Erika Müller"),
            observation("b", "managing_director_name", "Erika Muller"),
        )

    def test_multiple_conflicts_and_source_order_independence(self):
        items = [
            observation("c", "company_status", "dissolved"),
            observation("a", "company_status", "active"),
            observation("b", "company_status", "inactive"),
        ]
        forward = compare_observations(items)
        reverse = compare_observations(list(reversed(items)))
        self.assertEqual(forward, reverse)
        self.assertEqual(len(forward), 3)
        self.assertTrue(all(item.comparison_type == ComparisonType.VALUE_MISMATCH for item in forward))

    def test_authority_is_reported_without_automatic_winner(self):
        official = source("official", authority=SourceAuthority.OFFICIAL, category=SourceCategory.OFFICIAL_REGISTRY)
        parser = source("parser", authority=SourceAuthority.DERIVED)
        result = compare_observations(
            [
                observation("a", "company_status", "active", source_identity=official),
                observation("b", "company_status", "inactive", source_identity=parser),
            ]
        )[0]
        self.assertEqual(result.comparison_type, ComparisonType.VALUE_MISMATCH)
        self.assertEqual(result.recommended_escalation, EscalationCategory.AUTHORITATIVE_VERIFICATION)
        self.assertEqual({item.authority for item in result.source_authorities}, {SourceAuthority.OFFICIAL, SourceAuthority.DERIVED})
        self.assertEqual(result.resolution_status, "unresolved")

    def test_source_unavailable_is_not_a_value_contradiction(self):
        available_source = source("parser")
        unavailable_source = source("registry", authority=SourceAuthority.OFFICIAL, category=SourceCategory.OFFICIAL_REGISTRY)
        available = SourceSnapshot(
            snapshot_id="a",
            source=available_source,
            subject_entity_reference="entity-1",
            retrieved_at=NOW,
            observations=(observation("obs", "company_name", "Example GmbH", source_identity=available_source),),
        )
        unavailable = SourceSnapshot(
            snapshot_id="b",
            source=unavailable_source,
            subject_entity_reference="entity-1",
            retrieved_at=NOW,
            availability=AvailabilityStatus.UNAVAILABLE,
            failure_classification="timeout",
        )
        results = compare_snapshots([available, unavailable])
        self.assertTrue(results)
        self.assertTrue(all(item.comparison_type == ComparisonType.SOURCE_UNAVAILABLE for item in results))
        self.assertTrue(all(item.comparison_type != ComparisonType.VALUE_MISMATCH for item in results))

    def test_identity_ambiguity_uses_only_match_confidence(self):
        self.assert_type(
            ComparisonType.IDENTITY_AMBIGUITY,
            observation("a", "company_name", "Example GmbH", extraction_confidence=1.0, entity_match_confidence=0.79),
            observation("b", "company_name", "Example GmbH", extraction_confidence=0.1, entity_match_confidence=1.0),
        )
        self.assert_type(
            ComparisonType.AGREEMENT,
            observation("a", "company_name", "Example GmbH", extraction_confidence=0.01, entity_match_confidence=0.8),
            observation("b", "company_name", "Example GmbH", extraction_confidence=1.0, entity_match_confidence=1.0),
        )

    def test_incomparable_values(self):
        self.assert_type(
            ComparisonType.INCOMPARABLE_VALUES,
            observation("a", "company_status", "1", value_type="string"),
            observation("b", "company_status", 1, value_type="integer"),
        )

    def test_comparison_never_mutates_inputs(self):
        items = [
            observation("b", "registered_address_or_seat", "Main Street 1"),
            observation("a", "registered_address_or_seat", "main street 1"),
        ]
        before = tuple(item.model_dump_json() for item in items)
        compare_observations(items)
        self.assertEqual(tuple(item.model_dump_json() for item in items), before)
        self.assertEqual([item.observation_id for item in items], ["b", "a"])

    def test_snapshot_missing_field_does_not_overwrite_existing_fact(self):
        left_source = source("left")
        right_source = source("right")
        existing = observation("existing", "company_name", "Example GmbH", source_identity=left_source)
        left = SourceSnapshot(
            snapshot_id="left",
            source=left_source,
            subject_entity_reference="entity-1",
            retrieved_at=NOW,
            observations=(existing,),
        )
        right = SourceSnapshot(
            snapshot_id="right",
            source=right_source,
            subject_entity_reference="entity-1",
            retrieved_at=NOW,
        )
        results = compare_snapshots([left, right])
        self.assertTrue(any(item.comparison_type == ComparisonType.MISSING_FROM_ONE_SOURCE for item in results))
        self.assertEqual(existing.normalized_value, "Example GmbH")


if __name__ == "__main__":
    unittest.main()
