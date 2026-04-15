"""Deterministic regression coverage for high-value extraction accuracy fixes."""

from __future__ import annotations

import unittest

from domain.deduplication import deduplicate_entities
from schemas import Entity, Relationship
from services.ubo_service import build_ubo_analysis


class AccuracyRegressionTests(unittest.TestCase):
    def test_person_alias_dedupe_prefers_clean_name_variant(self):
        entities = [
            Entity.model_validate(
                {
                    "entity_id": "manager",
                    "entity_type": "person",
                    "name": "Casey Example",
                    "canonical_name": "Casey Example",
                    "evidence_text": "Casey Example",
                    "confidence": "high",
                }
            ),
            Entity.model_validate(
                {
                    "entity_id": "shareholder",
                    "entity_type": "person",
                    "name": "Casey Exampel, geb. 03.03.1992",
                    "canonical_name": "Casey Exampel, geb. 03.03.1992",
                    "evidence_text": "Casey Exampel, geb. 03.03.1992",
                    "confidence": "high",
                }
            ),
        ]

        deduped = deduplicate_entities(entities)

        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].name, "Casey Example")
        self.assertEqual(deduped[0].canonical_name, "casey example")

    def test_fallback_ubo_uses_resolved_manager_entity_name(self):
        company = Entity.model_validate(
            {
                "entity_id": "company",
                "entity_type": "company",
                "name": "Registry Example GmbH",
                "canonical_name": "Registry Example GmbH",
                "evidence_text": "Registry Example GmbH",
                "confidence": "high",
            }
        )
        person = Entity.model_validate(
            {
                "entity_id": "person",
                "entity_type": "person",
                "name": "Nina Example",
                "canonical_name": "Nina Example",
                "evidence_text": "Nina Example, geb. 08.08.1988",
                "confidence": "high",
            }
        )
        relationship = Relationship.model_validate(
            {
                "relationship_id": "manager-rel",
                "from_entity_name": "Nina Example, geb. 08.08.1988",
                "to_entity_name": "Registry Example GmbH",
                "relationship_type": "managing_director_of",
                "ownership_basis": "unknown",
                "ownership_percent": None,
                "evidence_text": "Nina Example, geb. 08.08.1988",
                "confidence": "high",
            }
        )

        analysis = build_ubo_analysis(
            entities=[company, person],
            relationships=[relationship],
            share_capital=None,
            capital_evidence=None,
            ambiguities=[],
        )

        self.assertEqual(len(analysis.ubo_list), 1)
        self.assertEqual(analysis.ubo_list[0].person_name, "Nina Example")
        self.assertTrue(analysis.ubo_list[0].is_fallback_ubo)


if __name__ == "__main__":
    unittest.main()
