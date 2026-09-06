"""Synthetic Phase-2 tests for role semantics and confidence dimensions."""

from __future__ import annotations

import unittest

from domain.deduplication import merge_entity_pair, merge_relationship_pair
from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.postprocess_service import build_response_payload, relationship_endpoint_type_preferences
from services.ubo_service import build_ubo_analysis
from services.relationship_service import merge_ownership_relationship_pair


def synthetic_entity(
    entity_id: str,
    entity_type: str,
    name: str,
    *,
    registration_number: str | None = None,
    confidence: str = "high",
) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": name.casefold(),
            "jurisdiction": "AT",
            "registration_number": registration_number,
            "address": name if entity_type == "address" else None,
            "source_file": "synthetic-register.txt",
            "page": 1,
            "evidence_text": f"Synthetic evidence for {name}.",
            "confidence": confidence,
        }
    )


def synthetic_relationship(
    relationship_id: str,
    from_name: str,
    to_name: str,
    relationship_type: str,
    *,
    confidence: str = "high",
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": relationship_id,
            "from_entity_name": from_name,
            "to_entity_name": to_name,
            "relationship_type": relationship_type,
            "ownership_percent": None,
            "ownership_basis": "unknown",
            "source_file": "synthetic-register.txt",
            "page": 1,
            "evidence_text": f"Synthetic {relationship_type} evidence.",
            "confidence": confidence,
        }
    )


def synthetic_ownership(
    relationship_id: str,
    from_name: str,
    to_name: str,
    percent: float,
    *,
    ownership_basis: str = "direct",
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": relationship_id,
            "from_entity_name": from_name,
            "to_entity_name": to_name,
            "relationship_type": "owns",
            "ownership_percent": percent,
            "ownership_basis": ownership_basis,
            "source_file": "synthetic-register.txt",
            "page": 1,
            "evidence_text": f"{from_name} owns {percent}% of {to_name}.",
            "confidence": "high",
        }
    )


class Phase2RelationshipConfidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = synthetic_entity(
            "target",
            "company",
            "Synthetic Target GmbH",
            registration_number="FN 123456 a",
            confidence="medium",
        )
        self.administrator = synthetic_entity(
            "administrator",
            "person",
            "Alex Example",
            confidence="low",
        )
        self.deputy = synthetic_entity("deputy", "person", "Dana Example")
        self.auditor = synthetic_entity("auditor", "company", "Synthetic Audit GmbH")
        self.representative = synthetic_entity("representative", "person", "Robin Example")
        self.street = synthetic_entity("street", "address", "Example Street 1")
        self.seat = synthetic_entity("seat", "address", "Example City")

    def test_new_role_and_address_edges_have_narrow_endpoint_preferences(self):
        corporate_types = ("company", "foundation", "trust")
        for relationship_type in ("registered_at", "registered_address", "registered_seat"):
            with self.subTest(relationship_type=relationship_type):
                self.assertEqual(
                    relationship_endpoint_type_preferences(relationship_type),
                    (corporate_types, ("address",)),
                )

        for relationship_type in (
            "insolvency_administrator_of",
            "deputy_insolvency_administrator_of",
            "authorized_representative_of",
        ):
            with self.subTest(relationship_type=relationship_type):
                self.assertEqual(
                    relationship_endpoint_type_preferences(relationship_type),
                    (("person", "company"), corporate_types),
                )

        self.assertEqual(
            relationship_endpoint_type_preferences("auditor_of"),
            (("company", "person"), corporate_types),
        )

    def test_role_edges_are_non_structural_and_keep_fact_confidence_separate(self):
        relationships = [
            synthetic_relationship(
                "administrator-role",
                self.administrator.name,
                self.target.name,
                "insolvency_administrator_of",
                confidence="low",
            ),
            synthetic_relationship(
                "deputy-role",
                self.deputy.name,
                self.target.name,
                "deputy_insolvency_administrator_of",
            ),
            synthetic_relationship("audit-role", self.auditor.name, self.target.name, "auditor_of"),
            synthetic_relationship(
                "authorization-role",
                self.representative.name,
                self.target.name,
                "authorized_representative_of",
            ),
            synthetic_relationship("address-role", self.target.name, self.street.name, "registered_address"),
            synthetic_relationship("seat-role", self.target.name, self.seat.name, "registered_seat"),
        ]
        result = FinalUBOResult(
            entities=[
                self.target,
                self.administrator,
                self.deputy,
                self.auditor,
                self.representative,
                self.street,
                self.seat,
            ],
            relationships=relationships,
            ubo_analysis=UBOAnalysis(target_entity=self.target.name),
        )

        payload = build_response_payload(result)
        by_type = {relationship["type"]: relationship for relationship in payload["relationships"]}
        expected_categories = {
            "insolvency_administrator_of": "insolvency_role",
            "deputy_insolvency_administrator_of": "insolvency_role",
            "auditor_of": "audit_role",
            "authorized_representative_of": "authorization_role",
            "registered_address": "address",
            "registered_seat": "address",
        }
        for relationship_type, category in expected_categories.items():
            with self.subTest(relationship_type=relationship_type):
                public_relationship = by_type[relationship_type]
                self.assertFalse(public_relationship["is_structural"])
                self.assertEqual(public_relationship["category"], category)
                self.assertEqual(public_relationship["resolution_status"], "resolved")
                self.assertEqual(public_relationship["resolution_confidence"], "high")

        low_fact = by_type["insolvency_administrator_of"]
        self.assertEqual(low_fact["confidence"], "low")
        self.assertEqual(low_fact["confidence_dimensions"]["factual_confidence"], "low")
        self.assertEqual(low_fact["confidence_dimensions"]["endpoint_resolution_confidence"], "high")
        self.assertIsNone(payload["graph"]["graph_type"])
        self.assertEqual(payload["graph"]["relationship_resolution_confidence"], "high")
        self.assertEqual(
            payload["quality"]["confidence_dimensions"]["relationship_factual_confidence"],
            "low",
        )
        self.assertEqual(
            payload["quality"]["confidence_dimensions"]["relationship_endpoint_resolution_confidence"],
            "high",
        )
        self.assertEqual(
            payload["graph"]["confidence_dimensions"]["target_entity_factual_confidence"],
            "medium",
        )

    def test_ubo_fact_confidence_is_not_upgraded_by_person_resolution(self):
        ubo_item = {
            "person_name": self.administrator.name,
            "canonical_name": self.administrator.name.casefold(),
            "total_effective_ownership_percent": None,
            "control_basis": ["other_control"],
            "chains": [],
            "is_fallback_ubo": False,
            "confidence": "low",
        }
        result = FinalUBOResult(
            entities=[self.target, self.administrator],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=self.target.name,
                ubo_list=[ubo_item],
                control_ubos=[ubo_item],
            ),
        )

        payload = build_response_payload(result)
        public_ubo = payload["ubo_analysis"]["ubo_list"][0]
        self.assertEqual(public_ubo["confidence"], "low")
        self.assertEqual(public_ubo["confidence_dimensions"]["factual_confidence"], "low")
        self.assertEqual(
            public_ubo["confidence_dimensions"]["person_endpoint_resolution_confidence"],
            "high",
        )
        self.assertEqual(payload["quality"]["confidence_dimensions"]["ubo_factual_confidence"], "low")

    def test_titled_general_partner_endpoint_resolves_to_normalized_person(self):
        edge = synthetic_relationship(
            "general-partner",
            "Dr. Alex Example",
            self.target.name,
            "general_partner_of",
            confidence="medium",
        )
        analysis = build_ubo_analysis(
            [self.target, self.administrator.model_copy(update={"name": "Alex Example", "canonical_name": "alex example"})],
            [edge],
            None,
            None,
            [],
        )

        self.assertEqual([item.person_name for item in analysis.control_ubos], ["Alex Example"])

    def test_historical_general_partner_edge_does_not_override_stronger_current_target(self):
        historical_partnership = synthetic_entity(
            "historical-partnership",
            "company",
            "Historical GmbH & Co KG",
        )
        former_general_partner = synthetic_entity(
            "former-general-partner",
            "company",
            "Legacy Verwaltungs GmbH",
        )
        relationships = [
            synthetic_relationship(
                "current-manager",
                self.administrator.name,
                self.target.name,
                "managing_director_of",
            ),
            synthetic_relationship(
                "current-address",
                self.target.name,
                self.street.name,
                "registered_at",
            ),
            synthetic_relationship(
                "historical-general-partner",
                former_general_partner.name,
                historical_partnership.name,
                "general_partner_of",
            ),
        ]

        analysis = build_ubo_analysis(
            [
                self.target,
                self.administrator,
                self.street,
                historical_partnership,
                former_general_partner,
            ],
            relationships,
            None,
            None,
            [],
        )

        self.assertEqual(analysis.target_entity, self.target.name)
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertEqual(analysis.ubo_list, [])
        self.assertEqual(
            [item.person_name for item in analysis.fallback_candidates],
            [self.administrator.name],
        )
        self.assertEqual(analysis.ubo_resolution_status, "fallback_candidate")

    def test_current_target_that_was_historical_general_partner_is_not_retargeted(self):
        current_company = synthetic_entity(
            "current-company",
            "company",
            "Current Verwaltungs GmbH",
            registration_number="FN 111111 a",
        )
        historical_partnership = synthetic_entity(
            "historical-partnership",
            "company",
            "Old Historical GmbH & Co KG",
        )
        relationships = [
            synthetic_relationship(
                "current-manager",
                self.administrator.name,
                current_company.name,
                "managing_director_of",
            ),
            synthetic_relationship(
                "historical-general-partner",
                current_company.name,
                historical_partnership.name,
                "general_partner_of",
            ),
        ]

        analysis = build_ubo_analysis(
            [current_company, historical_partnership, self.administrator],
            relationships,
            None,
            None,
            [],
        )

        self.assertEqual(analysis.target_entity, current_company.name)
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertEqual(analysis.ubo_list, [])
        self.assertEqual(
            [item.person_name for item in analysis.fallback_candidates],
            [self.administrator.name],
        )
        self.assertEqual(analysis.ubo_resolution_status, "fallback_candidate")

    def test_indirect_summary_is_not_counted_alongside_its_explicit_chain(self):
        owner = synthetic_entity("owner", "person", "Taylor Example")
        holding = synthetic_entity("holding", "company", "Synthetic Holding GmbH")
        relationships = [
            synthetic_ownership(
                "indirect-summary",
                owner.name,
                self.target.name,
                30.0,
                ownership_basis="indirect",
            ),
            synthetic_ownership("owner-holding", owner.name, holding.name, 60.0),
            synthetic_ownership("holding-target", holding.name, self.target.name, 50.0),
        ]

        analysis = build_ubo_analysis(
            [self.target, owner, holding],
            relationships,
            35000.0,
            "Synthetic share capital evidence.",
            [],
        )

        self.assertEqual(len(analysis.ownership_ubos), 1)
        self.assertEqual(analysis.ownership_ubos[0].total_effective_ownership_percent, 30.0)
        self.assertEqual(
            [chain.path for chain in analysis.chains],
            [[owner.name, holding.name, self.target.name]],
        )

    def test_conflicting_indirect_summary_and_explicit_chain_fail_closed(self):
        owner = synthetic_entity("owner", "person", "Taylor Example")
        holding = synthetic_entity("holding", "company", "Synthetic Holding GmbH")
        relationships = [
            synthetic_ownership(
                "indirect-summary",
                owner.name,
                self.target.name,
                40.0,
                ownership_basis="indirect",
            ),
            synthetic_ownership("owner-holding", owner.name, holding.name, 50.0),
            synthetic_ownership("holding-target", holding.name, self.target.name, 50.0),
        ]

        for ordered_relationships in (relationships, list(reversed(relationships))):
            with self.subTest(
                order=[relationship.relationship_id for relationship in ordered_relationships]
            ):
                analysis = build_ubo_analysis(
                    [self.target, owner, holding],
                    ordered_relationships,
                    35000.0,
                    "Synthetic share capital evidence.",
                    [],
                )

                self.assertEqual(analysis.ownership_ubos, [])
                self.assertEqual(analysis.ubo_list, [])
                self.assertEqual(analysis.chains, [])
                self.assertIn(
                    "ownership:indirect_summary_explicit_chain_conflict",
                    analysis.unresolved_ambiguities,
                )

    def test_reachable_ownership_cycle_suppresses_numeric_ubo_and_fallback(self):
        owner = synthetic_entity("owner", "person", "Taylor Example")
        holding_a = synthetic_entity("holding-a", "company", "Synthetic Holding A GmbH")
        holding_b = synthetic_entity("holding-b", "company", "Synthetic Holding B GmbH")
        relationships = [
            synthetic_ownership("owner-a", owner.name, holding_a.name, 60.0),
            synthetic_ownership("b-a", holding_b.name, holding_a.name, 40.0),
            synthetic_ownership("owner-b", owner.name, holding_b.name, 60.0),
            synthetic_ownership("a-b", holding_a.name, holding_b.name, 40.0),
            synthetic_ownership("a-target", holding_a.name, self.target.name, 100.0),
            synthetic_relationship(
                "manager",
                owner.name,
                self.target.name,
                "managing_director_of",
            ),
        ]

        analysis = build_ubo_analysis(
            [self.target, owner, holding_a, holding_b],
            relationships,
            35000.0,
            "Synthetic share capital evidence.",
            [],
        )

        self.assertEqual(analysis.ownership_ubos, [])
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertFalse(any(chain.effective_ownership_percent is not None for chain in analysis.chains))
        self.assertIn(
            "ownership:reachable_cycle_numeric_analysis_suppressed",
            analysis.unresolved_ambiguities,
        )

    def test_deleted_general_partner_edge_cannot_create_current_control_or_fallback(self):
        former_partner = synthetic_entity("former-partner", "person", "Former Partner")
        current_manager = synthetic_entity("current-manager", "person", "Current Manager")
        deleted_edge = synthetic_relationship(
            "deleted-general-partner",
            former_partner.name,
            self.target.name,
            "general_partner_of",
        ).model_copy(
            update={
                "evidence_text": (
                    "Former Partner war Komplementär; diese Funktion wurde am 01.01.2020 gelöscht."
                )
            }
        )
        manager_edge = synthetic_relationship(
            "current-manager-edge",
            current_manager.name,
            self.target.name,
            "managing_director_of",
        )

        analysis = build_ubo_analysis(
            [self.target, former_partner, current_manager],
            [deleted_edge, manager_edge],
            None,
            None,
            [],
        )

        self.assertEqual(analysis.control_ubos, [])
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertEqual(analysis.ubo_list, [])
        self.assertIn(
            "control:historical_general_partner_edge_excluded",
            analysis.unresolved_ambiguities,
        )

    def test_independent_foundation_paths_are_summed_before_thresholding(self):
        foundation = synthetic_entity("foundation", "foundation", "Synthetic Family Foundation")
        holding_a = synthetic_entity("holding-a", "company", "Foundation Holding A GmbH")
        holding_b = synthetic_entity("holding-b", "company", "Foundation Holding B GmbH")
        board_member = synthetic_entity("board-member", "person", "Board Member")
        relationships = [
            synthetic_ownership("foundation-a", foundation.name, holding_a.name, 100.0),
            synthetic_ownership("a-target", holding_a.name, self.target.name, 20.0),
            synthetic_ownership("foundation-b", foundation.name, holding_b.name, 100.0),
            synthetic_ownership("b-target", holding_b.name, self.target.name, 20.0),
            synthetic_relationship(
                "foundation-board",
                board_member.name,
                foundation.name,
                "foundation_board_member_of",
            ),
        ]

        analysis = build_ubo_analysis(
            [self.target, foundation, holding_a, holding_b, board_member],
            relationships,
            35000.0,
            "Synthetic share capital evidence.",
            [],
        )

        self.assertEqual([item.person_name for item in analysis.foundation_ubos], [board_member.name])
        foundation_paths = [
            chain.effective_ownership_percent
            for chain in analysis.chains
            if chain.ubo_name == board_member.name
        ]
        self.assertEqual(foundation_paths, [40.0])

    def test_corporate_general_partner_control_is_recursive(self):
        owner = synthetic_entity("owner", "person", "Recursive Owner")
        holding = synthetic_entity("holding", "company", "Recursive Holding GmbH")
        general_partner = synthetic_entity("gp", "company", "Recursive GP GmbH")
        target_partnership = synthetic_entity("target-kg", "company", "Recursive Target GmbH & Co KG")
        relationships = [
            synthetic_ownership("owner-holding", owner.name, holding.name, 60.0),
            synthetic_ownership("holding-gp", holding.name, general_partner.name, 60.0),
            synthetic_relationship(
                "gp-target",
                general_partner.name,
                target_partnership.name,
                "general_partner_of",
            ),
        ]

        analysis = build_ubo_analysis(
            [target_partnership, general_partner, holding, owner],
            relationships,
            None,
            None,
            [],
        )

        self.assertEqual(analysis.target_entity, target_partnership.name)
        self.assertEqual([item.person_name for item in analysis.control_ubos], [owner.name])
        self.assertEqual(
            analysis.control_ubos[0].chains,
            [f"{owner.name} -> {holding.name} -> {general_partner.name} -> {target_partnership.name}"],
        )
        self.assertEqual(analysis.fallback_ubos, [])

    def test_corporate_general_partner_cycle_fails_closed(self):
        general_partner = synthetic_entity("gp", "company", "Cycle GP GmbH")
        holding = synthetic_entity("holding", "company", "Cycle Holding GmbH")
        target_partnership = synthetic_entity("target-kg", "company", "Cycle Target GmbH & Co KG")
        manager = synthetic_entity("manager", "person", "Cycle Manager")
        relationships = [
            synthetic_ownership("holding-gp", holding.name, general_partner.name, 100.0),
            synthetic_ownership("gp-holding", general_partner.name, holding.name, 100.0),
            synthetic_relationship(
                "gp-target",
                general_partner.name,
                target_partnership.name,
                "general_partner_of",
            ),
            synthetic_relationship(
                "manager-target",
                manager.name,
                target_partnership.name,
                "managing_director_of",
            ),
        ]

        analysis = build_ubo_analysis(
            [target_partnership, general_partner, holding, manager],
            relationships,
            None,
            None,
            [],
        )

        self.assertEqual(analysis.control_ubos, [])
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertIn(
            "control:corporate_general_partner_cycle",
            analysis.unresolved_ambiguities,
        )

    def test_low_confidence_ownership_edge_caps_ubo_confidence(self):
        owner = synthetic_entity("owner", "person", "Taylor Example", confidence="high")
        edge = Relationship.model_validate(
            {
                "relationship_id": "low-ownership",
                "from_entity_name": owner.name,
                "to_entity_name": self.target.name,
                "relationship_type": "owns",
                "ownership_percent": 94.0,
                "ownership_basis": "direct",
                "source_file": "synthetic-register.txt",
                "page": 1,
                "evidence_text": "Taylor Example owns 94% of Synthetic Target GmbH.",
                "confidence": "low",
            }
        )

        analysis = build_ubo_analysis(
            [self.target, owner],
            [edge],
            35000.0,
            "Synthetic share capital evidence.",
            [],
        )

        self.assertEqual(len(analysis.ownership_ubos), 1)
        self.assertEqual(analysis.ownership_ubos[0].confidence, "low")

    def test_control_basis_does_not_upgrade_weak_ownership_percentage(self):
        owner = synthetic_entity("owner", "person", "Taylor Example", confidence="high")
        ownership = Relationship.model_validate(
            {
                "relationship_id": "weak-ownership",
                "from_entity_name": owner.name,
                "to_entity_name": self.target.name,
                "relationship_type": "owns",
                "ownership_percent": 30.0,
                "ownership_basis": "direct",
                "source_file": "synthetic-register.txt",
                "page": 1,
                "evidence_text": "Taylor Example owns 30% of Synthetic Target GmbH.",
                "confidence": "low",
            }
        )
        control = synthetic_relationship(
            "strong-control",
            owner.name,
            self.target.name,
            "controls",
            confidence="high",
        )

        analysis = build_ubo_analysis(
            [self.target, owner],
            [ownership, control],
            35000.0,
            "Synthetic share capital evidence.",
            [],
        )

        self.assertEqual(len(analysis.ubo_list), 1)
        combined = analysis.ubo_list[0]
        self.assertEqual(combined.total_effective_ownership_percent, 30.0)
        self.assertEqual(set(combined.control_basis), {"direct_ownership", "other_control"})
        self.assertEqual(combined.confidence, "low")

    def test_ubo_list_aggregation_does_not_mutate_category_items(self):
        owner = synthetic_entity("owner", "person", "Taylor Example", confidence="high")
        ownership = Relationship.model_validate(
            {
                "relationship_id": "ownership",
                "from_entity_name": owner.name,
                "to_entity_name": self.target.name,
                "relationship_type": "owns",
                "ownership_percent": 30.0,
                "ownership_basis": "direct",
                "source_file": "synthetic-register.txt",
                "page": 1,
                "evidence_text": "Taylor Example owns 30% of Synthetic Target GmbH.",
                "confidence": "low",
            }
        )
        control = synthetic_relationship(
            "control",
            owner.name,
            self.target.name,
            "controls",
            confidence="high",
        )

        analysis = build_ubo_analysis(
            [self.target, owner],
            [ownership, control],
            35000.0,
            "Synthetic share capital evidence.",
            [],
        )

        self.assertEqual(len(analysis.ownership_ubos), 1)
        self.assertEqual(analysis.ownership_ubos[0].control_basis, ["direct_ownership"])
        self.assertEqual(analysis.ownership_ubos[0].confidence, "low")
        self.assertEqual(analysis.ownership_ubos[0].total_effective_ownership_percent, 30.0)

        self.assertEqual(len(analysis.control_ubos), 1)
        self.assertEqual(analysis.control_ubos[0].control_basis, ["other_control"])
        self.assertEqual(analysis.control_ubos[0].confidence, "medium")
        self.assertIsNone(analysis.control_ubos[0].total_effective_ownership_percent)

        self.assertEqual(len(analysis.ubo_list), 1)
        self.assertEqual(
            set(analysis.ubo_list[0].control_basis),
            {"direct_ownership", "other_control"},
        )
        self.assertEqual(analysis.ubo_list[0].confidence, "low")
        self.assertEqual(analysis.ubo_list[0].total_effective_ownership_percent, 30.0)

    def test_entity_merge_keeps_top_level_provenance_tuple_atomic(self):
        first = synthetic_entity("first", "company", "Atomic Synthetic GmbH").model_copy(
            update={
                "source_document_id": "doc-a",
                "source_file": "synthetic-source-a-with-long-name.txt",
                "page": 1,
                "evidence_text": "Short entity evidence A.",
                "extraction_method": "parser_a",
            }
        )
        second = synthetic_entity("second", "company", "Atomic Synthetic GmbH").model_copy(
            update={
                "source_document_id": "document-b-with-long-id",
                "source_file": "b.txt",
                "page": 2,
                "evidence_text": "Longer entity evidence from source B for Atomic Synthetic GmbH.",
                "extraction_method": "parser_b",
            }
        )

        merged = merge_entity_pair(first, second)

        self.assertEqual(merged.evidence_text, second.evidence_text)
        self.assertEqual(
            (
                merged.source_document_id,
                merged.source_file,
                merged.page,
                merged.extraction_method,
            ),
            ("document-b-with-long-id", "b.txt", 2, "parser_b"),
        )

    def test_relationship_merges_keep_evidence_and_provenance_tuple_atomic(self):
        first = Relationship.model_validate(
            {
                "relationship_id": "first",
                "from_entity_name": "Taylor Example",
                "to_entity_name": "Atomic Synthetic GmbH",
                "relationship_type": "owns",
                "ownership_percent": 40.0,
                "ownership_basis": "direct",
                "source_document_id": "doc-a",
                "source_file": "synthetic-source-a-with-long-name.txt",
                "page": 1,
                "evidence_text": "Taylor Example owns 40%.",
                "extraction_method": "parser_a",
                "confidence": "high",
            }
        )
        second = Relationship.model_validate(
            {
                "relationship_id": "second",
                "from_entity_name": "Taylor Example",
                "to_entity_name": "Atomic Synthetic GmbH",
                "relationship_type": "owns",
                "ownership_percent": 40.0,
                "ownership_basis": "direct",
                "source_document_id": "document-b-with-long-id",
                "source_file": "b.txt",
                "page": 2,
                "evidence_text": "Taylor Example owns 40% of Atomic Synthetic GmbH according to source B.",
                "extraction_method": "parser_b",
                "evidence_references": [
                    {
                        "source_document_id": None,
                        "source_file": "b.txt",
                        "page": 2,
                        "evidence_text": "Supporting source-B ownership row.",
                        "extraction_method": "parser_b",
                        "provenance_type": "source",
                    }
                ],
                "confidence": "high",
            }
        )

        merged = merge_relationship_pair(first, second)
        ownership_merged, _repaired = merge_ownership_relationship_pair(first, second)

        for relationship in (merged, ownership_merged):
            with self.subTest(relationship_id=relationship.relationship_id):
                self.assertEqual(relationship.evidence_text, second.evidence_text)
                self.assertEqual(
                    (
                        relationship.source_document_id,
                        relationship.source_file,
                        relationship.page,
                        relationship.extraction_method,
                    ),
                    ("document-b-with-long-id", "b.txt", 2, "parser_b"),
                )
                supporting_reference = next(
                    reference
                    for reference in relationship.evidence_references
                    if reference.evidence_text == "Supporting source-B ownership row."
                )
                self.assertEqual(supporting_reference.source_document_id, "document-b-with-long-id")
                self.assertEqual(supporting_reference.source_file, "b.txt")


if __name__ == "__main__":
    unittest.main()
