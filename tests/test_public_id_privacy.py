"""Privacy regressions for dossier-scoped public entity identifiers."""

from __future__ import annotations

import re
import unittest

from domain.entity_utils import person_birth_token
from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.postprocess_service import build_identity_response_payload, build_response_payload


def _entity(
    entity_id: str,
    *,
    entity_type: str,
    name: str,
    evidence_text: str,
) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": name.casefold(),
            "source_file": "synthetic-register.txt",
            "source_document_id": "document_0001",
            "page": 1,
            "evidence_text": evidence_text,
            "confidence": "high",
        }
    )


class PublicIdentifierPrivacyTests(unittest.TestCase):
    def test_public_ids_are_opaque_consistent_and_dossier_scoped(self) -> None:
        person = _entity(
            "internal-person",
            entity_type="person",
            name="Avery Synthetic",
            evidence_text="Avery Synthetic manages the synthetic company since 02.03.2024.",
        )
        company = _entity(
            "internal-company",
            entity_type="company",
            name="Northstar Synthetic GmbH",
            evidence_text="Northstar Synthetic GmbH; synthetic register record.",
        )
        relationship = Relationship.model_validate(
            {
                "relationship_id": "internal-relationship",
                "from_entity_name": person.name,
                "to_entity_name": company.name,
                "relationship_type": "owns",
                "ownership_percent": 100,
                "ownership_basis": "direct",
                "source_file": "synthetic-register.txt",
                "source_document_id": "document_0001",
                "page": 1,
                "evidence_text": "Avery Synthetic owns 100 percent of Northstar Synthetic GmbH.",
                "confidence": "high",
            }
        )
        result = FinalUBOResult(
            entities=[person, company],
            relationships=[relationship],
            ubo_analysis=UBOAnalysis(target_entity=company.name),
        )

        first = build_response_payload(result, public_id_key=b"synthetic-dossier-key-one")
        repeated = build_response_payload(result, public_id_key=b"synthetic-dossier-key-one")
        second_dossier = build_response_payload(result, public_id_key=b"synthetic-dossier-key-two")

        first_ids = {entity["name"]: entity["id"] for entity in first["entities"]}
        repeated_ids = {entity["name"]: entity["id"] for entity in repeated["entities"]}
        second_ids = {entity["name"]: entity["id"] for entity in second_dossier["entities"]}
        self.assertEqual(first_ids, repeated_ids)
        self.assertNotEqual(first_ids, second_ids)
        for public_id in first_ids.values():
            self.assertRegex(public_id, r"^entity_[a-z_]+_[0-9a-f]{24}$")
            self.assertNotRegex(public_id, re.compile(r"avery|northstar|2024|02_03", re.I))

        public_relationship = first["relationships"][0]
        self.assertEqual(public_relationship["from_entity_id"], first_ids[person.name])
        self.assertEqual(public_relationship["to_entity_id"], first_ids[company.name])

    def test_role_start_date_is_not_treated_as_birth_date(self) -> None:
        role_entity = _entity(
            "role-person",
            entity_type="person",
            name="Morgan Synthetic",
            evidence_text="Morgan Synthetic has acted as manager since 02.03.2024.",
        )
        birth_entity = _entity(
            "birth-person",
            entity_type="person",
            name="Taylor Synthetic",
            evidence_text="Taylor Synthetic, geboren am 04.05.1990.",
        )

        self.assertEqual(person_birth_token(role_entity), "")
        self.assertEqual(person_birth_token(birth_entity), "1990_05_04")

        identity_payload = build_identity_response_payload(
            [role_entity, birth_entity],
            [],
            public_id_key=b"synthetic-identity-key",
        )
        birth_dates = {
            holder["name"]: holder["birth_date"]
            for holder in identity_payload["holders"]
        }
        self.assertIsNone(birth_dates[role_entity.name])
        self.assertEqual(birth_dates[birth_entity.name], "1990-05-04")

    def test_explicit_english_and_german_birth_labels_survive_identity_projection(self) -> None:
        first = _entity(
            "identity-person-a",
            entity_type="person",
            name="Casey Synthetic",
            evidence_text="Casey Synthetic, Date of birth: 1990-02-01.",
        )
        second = _entity(
            "identity-person-b",
            entity_type="person",
            name="Casey Synthetic",
            evidence_text="Casey Synthetic, Geburtsdatum: 03.04.1991.",
        )

        payload = build_identity_response_payload(
            [first, second],
            [],
            public_id_key=b"synthetic-explicit-birth-key",
        )

        self.assertEqual(
            {holder["birth_date"] for holder in payload["holders"]},
            {"1990-02-01", "1991-04-03"},
        )
        self.assertEqual(len({holder["id"] for holder in payload["holders"]}), 2)

    def test_impossible_explicit_birth_date_is_not_projected(self) -> None:
        person = _entity(
            "identity-person-invalid-date",
            entity_type="person",
            name="Riley Synthetic",
            evidence_text="Riley Synthetic, DOB 31.02.1990.",
        )

        self.assertEqual(person_birth_token(person), "")
        payload = build_identity_response_payload(
            [person],
            [],
            public_id_key=b"synthetic-invalid-birth-key",
        )

        self.assertIsNone(payload["holders"][0]["birth_date"])

    def test_unresolved_relationship_ids_are_not_linkable_across_dossiers(self) -> None:
        unresolved = Relationship.model_validate(
            {
                "relationship_id": "internal-unresolved",
                "from_entity_name": "Synthetic Missing Source",
                "to_entity_name": "Synthetic Missing Target GmbH",
                "relationship_type": "owns",
                "ownership_percent": None,
                "ownership_basis": "unknown",
                "source_file": "synthetic-register.txt",
                "source_document_id": "document_0001",
                "page": 1,
                "evidence_text": "Synthetic unresolved relationship evidence.",
                "confidence": "low",
            }
        )
        result = FinalUBOResult(
            entities=[],
            relationships=[unresolved],
            ubo_analysis=UBOAnalysis(),
        )

        first_id = build_response_payload(
            result,
            public_id_key=b"synthetic-unresolved-key-one",
        )["relationships"][0]["id"]
        second_id = build_response_payload(
            result,
            public_id_key=b"synthetic-unresolved-key-two",
        )["relationships"][0]["id"]

        self.assertNotEqual(first_id, second_id)
        self.assertRegex(first_id, r"^relationship_owns_[0-9a-f]{24}$")
        self.assertNotIn("synthetic", first_id.casefold())


if __name__ == "__main__":
    unittest.main()
