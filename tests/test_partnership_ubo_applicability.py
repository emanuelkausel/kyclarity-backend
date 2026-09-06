"""Synthetic regressions for partnership UBO applicability semantics."""

from __future__ import annotations

import unittest

from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.postprocess_service import post_process_final_output


def synthetic_entity(entity_id: str, entity_type: str, name: str) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": name.casefold(),
            "jurisdiction": "AT",
            "source_document_id": "document_synthetic_partnership",
            "source_file": "synthetic-partnership-register.txt",
            "page": 1,
            "evidence_text": "Synthetic entity evidence.",
            "extraction_method": "deterministic_parser",
            "confidence": "high",
        }
    )


def synthetic_relationship(
    relationship_id: str,
    from_name: str,
    to_name: str,
    relationship_type: str,
    *,
    ownership_percent: float | None = None,
    liability_amount: float | None = None,
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": relationship_id,
            "from_entity_name": from_name,
            "to_entity_name": to_name,
            "relationship_type": relationship_type,
            "ownership_percent": ownership_percent,
            "ownership_basis": "direct" if ownership_percent is not None else "unknown",
            "amount": liability_amount,
            "currency": "EUR" if liability_amount is not None else None,
            "amount_kind": "liability_amount" if liability_amount is not None else None,
            "source_document_id": "document_synthetic_partnership",
            "source_file": "synthetic-partnership-register.txt",
            "page": 1,
            "evidence_text": "Synthetic relationship evidence.",
            "extraction_method": "deterministic_parser",
            "confidence": "high",
        }
    )


class PartnershipUboApplicabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = synthetic_entity(
            "target",
            "company",
            "Synthetic Partnership Alpha KG",
        )
        self.limited_partner = synthetic_entity(
            "limited-partner",
            "person",
            "Synthetic Limited Partner",
        )
        self.liability = synthetic_relationship(
            "liability",
            self.limited_partner.name,
            self.target.name,
            "limited_partner_of",
            liability_amount=80.0,
        )

    def process(self, extra_entities: list[Entity], extra_relationships: list[Relationship]) -> FinalUBOResult:
        initial = FinalUBOResult(
            entities=[self.target, self.limited_partner, *extra_entities],
            relationships=[self.liability, *extra_relationships],
            ubo_analysis=UBOAnalysis(target_entity=None),
        )
        return post_process_final_output(initial, [], [])

    def test_liability_only_partnership_is_not_applicable(self) -> None:
        processed = self.process([], [])

        self.assertEqual(processed.ubo_analysis.ubo_resolution_status, "not_applicable")
        self.assertEqual(processed.ubo_analysis.ubo_list, [])
        self.assertTrue(
            any(
                relationship.amount_kind == "liability_amount"
                and relationship.amount == 80.0
                and relationship.ownership_percent is None
                for relationship in processed.relationships
            )
        )

    def test_explicit_ownership_preserves_partnership_ubo_analysis(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Economic Owner")
        ownership = synthetic_relationship(
            "ownership",
            owner.name,
            self.target.name,
            "owns",
            ownership_percent=100.0,
        )

        processed = self.process([owner], [ownership])

        self.assertNotEqual(processed.ubo_analysis.ubo_resolution_status, "not_applicable")
        self.assertEqual(
            [item.person_name for item in processed.ubo_analysis.ownership_ubos],
            [owner.name],
        )

    def test_explicit_control_preserves_partnership_ubo_analysis(self) -> None:
        controller = synthetic_entity("controller", "person", "Synthetic Controller")
        control = synthetic_relationship(
            "control",
            controller.name,
            self.target.name,
            "controls",
        )

        processed = self.process([controller], [control])

        self.assertNotEqual(processed.ubo_analysis.ubo_resolution_status, "not_applicable")
        self.assertEqual(
            [item.person_name for item in processed.ubo_analysis.control_ubos],
            [controller.name],
        )


if __name__ == "__main__":
    unittest.main()
