"""Deterministic regression coverage for high-value extraction accuracy fixes."""

from __future__ import annotations

import unittest

from config.runtime import DocumentSegment, FileIngestionPlan
from domain.deduplication import deduplicate_entities, normalize_entity
from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference
from schemas import Entity, Relationship
from services.postprocess_service import build_response_payload, post_process_final_output
from services.routing_service import build_deterministic_document_facts
from services.ubo_service import build_ubo_analysis
from schemas import FinalUBOResult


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

        self.assertEqual(analysis.ubo_list, [])
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertEqual(len(analysis.fallback_candidates), 1)
        self.assertEqual(analysis.fallback_candidates[0].person_name, "Nina Example")
        self.assertFalse(analysis.fallback_candidates[0].is_fallback_ubo)
        self.assertEqual(analysis.ubo_resolution_status, "fallback_candidate")

    def test_ocr_register_parser_keeps_attached_legal_forms_as_companies(self):
        ocr_register = (
            "JUSTIZ FIRMENBUCH FB FN 10001 a "
            "FIRMA 1 Sample Repair GmbH "
            "RECHTSFORM 1 Gesellschaft mit beschränkter Haftung "
            "GESCHÄFTSFÜHRER/IN (handelsrechtlich) Jordan Example, geb. 30.06.1997 1 vertritt seit 18.01.2024 selbständig "
            "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET "
            "A W1 Marketing Gmbit EUR 12.000 "
            "B Synthetic FilmgesmbR EUR 12.000 "
            "C Jordan Exampel, geb. 30.06.1997 EUR 12.000 "
            "Summen EUR 36.000"
        )
        plan = FileIngestionPlan(
            pipeline="vision",
            segments=[DocumentSegment(source_file="synthetic_scan.pdf", page=1, text=ocr_register)],
            visual_pages=[],
            relevant_segments=[DocumentSegment(source_file="synthetic_scan.pdf", page=1, text=ocr_register)],
            document_class="shareholder_list",
            decision_trace=["synthetic ocr register regression"],
        )

        parsed, sufficient, _notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertIsNotNone(parsed)
        entity_types = {entity.name: entity.entity_type for entity in parsed.entities}
        self.assertEqual(entity_types["Sample Repair GmbH"], "company")
        self.assertTrue(any(name.startswith("W1 Marketing Gmb") for name in entity_types))
        self.assertTrue(any(name.lower().startswith("synthetic filmgesmb") for name in entity_types))
        self.assertTrue(all(entity_types[name] == "company" for name in entity_types if "Marketing Gmb" in name or "Filmgesmb" in name))
        self.assertEqual(entity_types["Jordan Example"], "person")

        final_output = post_process_final_output(
            FinalUBOResult.model_validate(
                {
                    "entities": [entity.model_dump(mode="json") for entity in parsed.entities],
                    "relationships": [relationship.model_dump(mode="json") for relationship in parsed.relationships],
                    "ubo_analysis": {
                        "target_entity": None,
                        "methodology_version": "python-ubo-engine-v2",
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
            ),
            plan.segments,
            [],
        )

        person_names = {entity.name for entity in final_output.entities if entity.entity_type == "person"}
        self.assertEqual(person_names, {"Jordan Example"})
        person_registration_numbers = {
            entity.name: entity.registration_number for entity in final_output.entities if entity.entity_type == "person"
        }
        self.assertEqual(person_registration_numbers, {"Jordan Example": None})

        ubo_names = {item.person_name for item in final_output.ubo_analysis.ubo_list}
        self.assertEqual(ubo_names, {"Jordan Example"})
        relationship_types = {(rel.from_entity_name, rel.relationship_type) for rel in final_output.relationships}
        self.assertIn(("Jordan Example", "managing_director_of"), relationship_types)

        payload = build_response_payload(final_output)
        payload_relationship_types = {(rel["from"], rel["type"]) for rel in payload["relationships"]}
        self.assertIn(("Jordan Example", "owns"), payload_relationship_types)

    def test_normalize_entity_repairs_company_ocr_suffixes_and_keeps_company_fn_off_people(self):
        company = normalize_entity(
            Entity.model_validate(
                {
                    "entity_id": "company",
                    "entity_type": "company",
                    "name": "Synthetic Workshop Operations. GmbH",
                    "canonical_name": "Synthetic Workshop Operations. GmbH",
                    "evidence_text": "FN 610001a Synthetic Workshop Operations. GmbH",
                    "confidence": "high",
                }
            )
        )
        ocr_company = normalize_entity(
            Entity.model_validate(
                {
                    "entity_id": "ocr-company",
                    "entity_type": "company",
                    "name": "Synthetic Alpha Holdings Gmbi",
                    "canonical_name": "Synthetic Alpha Holdings Gmbi",
                    "evidence_text": "Synthetic Alpha Holdings Gmbi",
                    "confidence": "high",
                }
            )
        )
        person = normalize_entity(
            Entity.model_validate(
                {
                    "entity_id": "person",
                    "entity_type": "person",
                    "name": "Morgan Example, geb. 01.02.1980",
                    "canonical_name": "Morgan Example, geb. 01.02.1980",
                    "evidence_text": "FN 610001a Morgan Example, geb. 01.02.1980",
                    "confidence": "high",
                }
            )
        )

        self.assertEqual(company.name, "Synthetic Workshop Operations GmbH")
        self.assertEqual(company.canonical_name, "synthetic workshop operations gmbh")
        self.assertEqual(ocr_company.name, "Synthetic Alpha Holdings GmbH")
        self.assertEqual(ocr_company.canonical_name, "synthetic alpha holdings gmbh")
        self.assertIsNone(person.registration_number)

    def test_reference_resolution_maps_ocr_company_relation_names_to_normalized_entity(self):
        company = normalize_entity(
            Entity.model_validate(
                {
                    "entity_id": "ocr-company",
                    "entity_type": "company",
                    "name": "Synthetic Alpha Holdings GmbH",
                    "canonical_name": "Synthetic Alpha Holdings GmbH",
                    "evidence_text": "Synthetic Alpha Holdings GmbH",
                    "confidence": "high",
                }
            )
        )

        resolved = resolve_entity_reference(
            "Synthetic Alpha Holdings Gmbi",
            alias_index=build_entity_alias_index([company]),
            preferred_types=("company",),
        )

        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, "Synthetic Alpha Holdings GmbH")

    def test_management_parser_strips_registry_markers_and_ignores_prose_lines(self):
        register_excerpt = """
        FIRMA 1 Synthetic Management GmbH
        VERTRETUNGSBEFUGNIS 1 Die Vertretungsbefugnis der Geschäftsführer wird mit Gesellschafterbeschluß geregelt.
        GESCHÄFTSFÜHRER/IN (handelsrechtlich)
        B Morgan Example, geb. 01.02.1980
        13 vertritt seit 25.10.2007 selbständig
        GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET
        B Morgan Example, geb. 01.02.1980 EUR 34.626,23
        C Riley Example, geb. 03.04.1982 EUR 2.210,19
        Summen EUR 36.836,42
        """
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[DocumentSegment(source_file="synthetic_register.pdf", page=1, text=register_excerpt)],
            visual_pages=[],
            relevant_segments=[DocumentSegment(source_file="synthetic_register.pdf", page=1, text=register_excerpt)],
            document_class="shareholder_list",
            decision_trace=["synthetic management parser regression"],
        )

        parsed, sufficient, _notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertIsNotNone(parsed)

        final_output = post_process_final_output(
            FinalUBOResult.model_validate(
                {
                    "entities": [entity.model_dump(mode="json") for entity in parsed.entities],
                    "relationships": [relationship.model_dump(mode="json") for relationship in parsed.relationships],
                    "ubo_analysis": {
                        "target_entity": None,
                        "methodology_version": "python-ubo-engine-v2",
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
            ),
            plan.segments,
            [],
        )

        person_names = {entity.name for entity in final_output.entities if entity.entity_type == "person"}
        self.assertIn("Morgan Example", person_names)
        self.assertNotIn("B Morgan Example", person_names)
        self.assertNotIn("wird mit", person_names)

        relationship_pairs = {(rel.from_entity_name, rel.relationship_type) for rel in final_output.relationships}
        self.assertIn(("Morgan Example", "managing_director_of"), relationship_pairs)
        self.assertNotIn(("wird mit", "managing_director_of"), relationship_pairs)

    def test_management_parser_ignores_role_labels_and_bestellt_ist_fragments(self):
        register_excerpt = """
        FIRMA 1 Synthetic Insolvency Holdings GmbH
        GESCHÄFTSFÜHRER/IN (handelsrechtlich)
        MASSEVERWALTER/IN
        Morgan Example
        GESCHÄFTSFÜHRER/IN (handelsrechtlich)
        bestellt ist
        GESELLSCHAFTER/IN
        """
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[DocumentSegment(source_file="synthetic_register.pdf", page=1, text=register_excerpt)],
            visual_pages=[],
            relevant_segments=[DocumentSegment(source_file="synthetic_register.pdf", page=1, text=register_excerpt)],
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic management noise regression"],
        )

        parsed, sufficient, _notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertIsNotNone(parsed)

        final_output = post_process_final_output(
            FinalUBOResult.model_validate(
                {
                    "entities": [entity.model_dump(mode="json") for entity in parsed.entities],
                    "relationships": [relationship.model_dump(mode="json") for relationship in parsed.relationships],
                    "ubo_analysis": {
                        "target_entity": None,
                        "methodology_version": "python-ubo-engine-v2",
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
            ),
            plan.segments,
            [],
        )

        person_names = {entity.name for entity in final_output.entities if entity.entity_type == "person"}
        self.assertIn("Morgan Example", person_names)
        self.assertNotIn("MASSEVERWALTER/IN", person_names)
        self.assertNotIn("bestellt ist", person_names)

        relationship_pairs = {(rel.from_entity_name, rel.relationship_type) for rel in final_output.relationships}
        # The closest explicit section heading controls the role.  Treating a
        # name below MASSEVERWALTER/IN as a managing director would recreate
        # the cross-block role leak this regression is intended to prevent.
        self.assertIn(("Morgan Example", "insolvency_administrator_of"), relationship_pairs)
        self.assertNotIn(("Morgan Example", "managing_director_of"), relationship_pairs)
        self.assertNotIn(("MASSEVERWALTER/IN", "managing_director_of"), relationship_pairs)
        self.assertNotIn(("bestellt ist", "managing_director_of"), relationship_pairs)


if __name__ == "__main__":
    unittest.main()
