"""Synthetic regression tests for conservative UBO resolution states."""

from __future__ import annotations

import unittest

from api.response_schemas import ExtractionResultContract, project_public_extraction_result
from config.runtime import DocumentSegment
from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.postprocess_service import build_response_payload, post_process_final_output
from services.ubo_service import build_ubo_analysis


def synthetic_entity(entity_id: str, entity_type: str, name: str) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": name.casefold(),
            "jurisdiction": "AT",
            "source_document_id": "document_synthetic",
            "source_file": "synthetic-register.txt",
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
    percent: float | None = None,
    source_document_id: str = "document_synthetic",
    source_file: str = "synthetic-register.txt",
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": relationship_id,
            "from_entity_name": from_name,
            "to_entity_name": to_name,
            "relationship_type": relationship_type,
            "ownership_percent": percent,
            "ownership_basis": "direct" if percent is not None else "unknown",
            "source_document_id": source_document_id,
            "source_file": source_file,
            "page": 1,
            "evidence_text": "Synthetic relationship evidence.",
            "extraction_method": "deterministic_parser",
            "confidence": "high",
        }
    )


class UBOResolutionCompletenessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = synthetic_entity("target", "company", "Synthetic Target GmbH")
        self.manager = synthetic_entity("manager", "person", "Synthetic Manager")

    def analyse(
        self,
        entities: list[Entity],
        relationships: list[Relationship],
        **kwargs: bool,
    ) -> UBOAnalysis:
        return build_ubo_analysis(
            entities,
            relationships,
            10000.0,
            "Synthetic capital evidence.",
            [],
            **kwargs,
        )

    def test_complete_natural_person_ownership_is_determined(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Natural Owner")
        analysis = self.analyse(
            [self.target, owner],
            [synthetic_relationship("owner-target", owner.name, self.target.name, "owns", percent=100.0)],
        )

        self.assertTrue(analysis.direct_ownership_layer_complete)
        self.assertTrue(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_direct_ownership_percent, 100.0)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 100.0)
        self.assertEqual(analysis.unresolved_upstream_entities, [])
        self.assertEqual(analysis.ubo_resolution_status, "determined")
        self.assertEqual([item.person_name for item in analysis.ubo_list], [owner.name])

    def test_corporate_owner_without_upstream_is_explicitly_unresolved(self) -> None:
        corporate_owner = synthetic_entity("corporate-owner", "company", "Synthetic Holding GmbH")
        analysis = self.analyse(
            [self.target, corporate_owner],
            [
                synthetic_relationship(
                    "holding-target",
                    corporate_owner.name,
                    self.target.name,
                    "owns",
                    percent=100.0,
                )
            ],
        )

        self.assertTrue(analysis.direct_ownership_layer_complete)
        self.assertFalse(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_direct_ownership_percent, 100.0)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 0.0)
        self.assertEqual(analysis.unresolved_upstream_entities, [corporate_owner.name])
        self.assertEqual(analysis.ubo_resolution_status, "unresolved")
        self.assertEqual(analysis.ubo_list, [])
        self.assertIn(
            "ownership:upstream_corporate_chain_unresolved",
            analysis.unresolved_ambiguities,
        )

    def test_manager_is_candidate_but_never_finalized_when_upstream_is_missing(self) -> None:
        corporate_owner = synthetic_entity("corporate-owner", "company", "Synthetic Holding GmbH")
        analysis = self.analyse(
            [self.target, corporate_owner, self.manager],
            [
                synthetic_relationship(
                    "holding-target",
                    corporate_owner.name,
                    self.target.name,
                    "owns",
                    percent=100.0,
                ),
                synthetic_relationship(
                    "manager-target",
                    self.manager.name,
                    self.target.name,
                    "managing_director_of",
                ),
            ],
        )

        self.assertEqual(analysis.ubo_resolution_status, "fallback_candidate")
        self.assertEqual(analysis.ubo_list, [])
        self.assertEqual(analysis.fallback_ubos, [])
        self.assertEqual(
            [candidate.person_name for candidate in analysis.fallback_candidates],
            [self.manager.name],
        )
        self.assertFalse(analysis.fallback_candidates[0].is_fallback_ubo)
        self.assertEqual(analysis.chains, [])

    def test_known_natural_ubo_with_unresolved_corporate_branches_is_partial(self) -> None:
        natural_owner = synthetic_entity("natural-owner", "person", "Synthetic Natural Owner")
        holding_a = synthetic_entity("holding-a", "company", "Synthetic Holding A GmbH")
        holding_b = synthetic_entity("holding-b", "company", "Synthetic Holding B GmbH")
        analysis = self.analyse(
            [self.target, natural_owner, holding_a, holding_b],
            [
                synthetic_relationship(
                    "natural-target",
                    natural_owner.name,
                    self.target.name,
                    "owns",
                    percent=33.3333,
                ),
                synthetic_relationship(
                    "holding-a-target",
                    holding_a.name,
                    self.target.name,
                    "owns",
                    percent=33.3333,
                ),
                synthetic_relationship(
                    "holding-b-target",
                    holding_b.name,
                    self.target.name,
                    "owns",
                    percent=33.3334,
                ),
            ],
        )

        self.assertTrue(analysis.direct_ownership_layer_complete)
        self.assertFalse(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_direct_ownership_percent, 100.0)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 33.3333)
        self.assertEqual(
            analysis.unresolved_upstream_entities,
            [holding_a.name, holding_b.name],
        )
        self.assertEqual(analysis.ubo_resolution_status, "partial")
        self.assertEqual(
            [item.person_name for item in analysis.ubo_list],
            [natural_owner.name],
        )
        self.assertEqual(analysis.fallback_candidates, [])

    def test_fully_resolved_corporate_chain_is_determined(self) -> None:
        corporate_owner = synthetic_entity("corporate-owner", "company", "Synthetic Holding GmbH")
        natural_owner = synthetic_entity("natural-owner", "person", "Synthetic Natural Owner")
        analysis = self.analyse(
            [self.target, corporate_owner, natural_owner],
            [
                synthetic_relationship(
                    "holding-target",
                    corporate_owner.name,
                    self.target.name,
                    "owns",
                    percent=100.0,
                ),
                synthetic_relationship(
                    "natural-holding",
                    natural_owner.name,
                    corporate_owner.name,
                    "owns",
                    percent=100.0,
                ),
            ],
        )

        self.assertTrue(analysis.direct_ownership_layer_complete)
        self.assertTrue(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 100.0)
        self.assertEqual(analysis.unresolved_upstream_entities, [])
        self.assertEqual(analysis.ubo_resolution_status, "determined")

    def test_summary_only_indirect_edge_keeps_indirect_ubo_basis(self) -> None:
        natural_owner = synthetic_entity("natural-owner", "person", "Synthetic Natural Owner")
        indirect_summary = synthetic_relationship(
            "indirect-summary",
            natural_owner.name,
            self.target.name,
            "owns",
            percent=30.0,
        ).model_copy(update={"ownership_basis": "indirect"})

        analysis = self.analyse(
            [self.target, natural_owner],
            [indirect_summary],
        )

        self.assertEqual(analysis.ubo_resolution_status, "partial")
        self.assertFalse(analysis.direct_ownership_layer_complete)
        self.assertEqual(len(analysis.ownership_ubos), 1)
        self.assertEqual(
            analysis.ownership_ubos[0].control_basis,
            ["indirect_ownership"],
        )

    def test_overallocated_direct_layer_abstains_and_projects_safely(self) -> None:
        owner_a = synthetic_entity("owner-a", "person", "Synthetic Natural Owner A")
        owner_b = synthetic_entity("owner-b", "person", "Synthetic Natural Owner B")
        relationships = [
            synthetic_relationship(
                "owner-a-target",
                owner_a.name,
                self.target.name,
                "owns",
                percent=100.0,
            ),
            synthetic_relationship(
                "owner-b-target",
                owner_b.name,
                self.target.name,
                "owns",
                percent=100.0,
            ),
        ]
        entities = [self.target, owner_a, owner_b]

        analysis = self.analyse(entities, relationships)

        self.assertFalse(analysis.direct_ownership_layer_complete)
        self.assertFalse(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_direct_ownership_percent, 0.0)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 0.0)
        self.assertEqual(analysis.ubo_resolution_status, "unresolved")
        self.assertEqual(analysis.ubo_list, [])
        self.assertEqual(analysis.ownership_ubos, [])
        self.assertEqual(analysis.chains, [])
        self.assertIn(
            "ownership:direct_layer_exceeds_100",
            analysis.unresolved_ambiguities,
        )
        self.assertIn(
            "ownership:ultimate_chain_exceeds_100",
            analysis.unresolved_ambiguities,
        )

        response_payload = build_response_payload(
            FinalUBOResult(
                entities=entities,
                relationships=relationships,
                ubo_analysis=analysis,
            ),
            public_id_key=b"synthetic-overallocation-test-key",
        )
        projected = project_public_extraction_result(
            {
                "document_result_type": "other",
                "other_result": response_payload,
            }
        )
        ExtractionResultContract.model_validate(projected)
        public_analysis = projected["other_result"]["ubo_analysis"]
        self.assertEqual(public_analysis["resolved_direct_ownership_percent"], 0.0)
        self.assertEqual(public_analysis["resolved_ultimate_ownership_percent"], 0.0)
        self.assertEqual(public_analysis["ubo_resolution_status"], "unresolved")
        self.assertIn(
            "ownership:direct_layer_exceeds_100",
            public_analysis["unresolved_ambiguities"],
        )
        self.assertIn(
            "ownership:ultimate_chain_exceeds_100",
            public_analysis["unresolved_ambiguities"],
        )
        self.assertEqual(
            sorted(
                relationship["ownership_percent"]
                for relationship in projected["other_result"]["relationships"]
            ),
            [100.0, 100.0],
        )

    def test_overallocated_corporate_branch_is_not_derived_but_raw_edges_remain(self) -> None:
        safe_owner = synthetic_entity("safe-owner", "person", "Synthetic Safe Owner")
        intermediate = synthetic_entity(
            "intermediate",
            "company",
            "Synthetic Intermediate GmbH",
        )
        branch_owner_a = synthetic_entity(
            "branch-owner-a",
            "person",
            "Synthetic Branch Owner A",
        )
        branch_owner_b = synthetic_entity(
            "branch-owner-b",
            "person",
            "Synthetic Branch Owner B",
        )
        relationships = [
            synthetic_relationship(
                "safe-owner-target",
                safe_owner.name,
                self.target.name,
                "owns",
                percent=99.5,
            ),
            synthetic_relationship(
                "intermediate-target",
                intermediate.name,
                self.target.name,
                "owns",
                percent=0.5,
            ),
            synthetic_relationship(
                "branch-a-intermediate",
                branch_owner_a.name,
                intermediate.name,
                "owns",
                percent=60.0,
            ),
            synthetic_relationship(
                "branch-b-intermediate",
                branch_owner_b.name,
                intermediate.name,
                "owns",
                percent=60.0,
            ),
        ]
        entities = [
            self.target,
            safe_owner,
            intermediate,
            branch_owner_a,
            branch_owner_b,
        ]

        analysis = self.analyse(entities, relationships)

        self.assertTrue(analysis.direct_ownership_layer_complete)
        self.assertFalse(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_direct_ownership_percent, 100.0)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 99.5)
        self.assertEqual(analysis.unresolved_upstream_entities, [intermediate.name])
        self.assertEqual(analysis.ubo_resolution_status, "partial")
        self.assertEqual(
            [item.person_name for item in analysis.ownership_ubos],
            [safe_owner.name],
        )
        self.assertEqual(
            [chain.path for chain in analysis.chains],
            [[safe_owner.name, self.target.name]],
        )
        self.assertIn(
            "ownership:corporate_layer_exceeds_100",
            analysis.unresolved_ambiguities,
        )
        self.assertNotIn(
            "ownership:ultimate_chain_exceeds_100",
            analysis.unresolved_ambiguities,
        )

        response_payload = build_response_payload(
            FinalUBOResult(
                entities=entities,
                relationships=relationships,
                ubo_analysis=analysis,
            ),
            public_id_key=b"synthetic-corporate-layer-test-key",
        )
        projected = project_public_extraction_result(
            {
                "document_result_type": "other",
                "other_result": response_payload,
            }
        )
        ExtractionResultContract.model_validate(projected)
        self.assertEqual(
            sorted(
                relationship["ownership_percent"]
                for relationship in projected["other_result"]["relationships"]
            ),
            [0.5, 60.0, 60.0, 99.5],
        )

    def test_historical_and_not_applicable_states_are_explicit(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Natural Owner")
        ownership = synthetic_relationship(
            "owner-target",
            owner.name,
            self.target.name,
            "owns",
            percent=100.0,
        )

        historical = self.analyse([self.target, owner], [ownership], historical=True)
        self.assertEqual(historical.ubo_resolution_status, "historical_only")
        self.assertEqual([item.person_name for item in historical.ubo_list], [owner.name])

        not_applicable = self.analyse(
            [self.target, owner],
            [ownership],
            not_applicable=True,
        )
        self.assertEqual(not_applicable.ubo_resolution_status, "not_applicable")
        self.assertEqual(not_applicable.ubo_list, [])
        self.assertEqual(not_applicable.fallback_candidates, [])

    def test_missing_eligible_target_is_unresolved_not_not_applicable(self) -> None:
        empty = build_ubo_analysis(
            [],
            [],
            None,
            None,
            ["synthetic:target_missing"],
        )
        person_only = build_ubo_analysis(
            [self.manager],
            [],
            None,
            None,
            [],
        )

        self.assertEqual(empty.ubo_resolution_status, "unresolved")
        self.assertEqual(empty.unresolved_ambiguities, ["synthetic:target_missing"])
        self.assertEqual(person_only.ubo_resolution_status, "unresolved")
        self.assertEqual(person_only.ubo_list, [])

    def test_current_register_history_mention_is_not_a_historical_result(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Natural Owner")
        ownership = synthetic_relationship(
            "owner-target",
            owner.name,
            self.target.name,
            "owns",
            percent=100.0,
        )
        current_register = DocumentSegment(
            source_file="synthetic-register.txt",
            source_document_id="document_synthetic",
            page=1,
            extraction_method="pdf_text",
            text=(
                "FIRMENBUCH\nFN 100001 a\nFIRMA\nSynthetic Target GmbH\n"
                "RECHTSFORM\nGesellschaft mit beschränkter Haftung\n"
                "VOLLZUGSUEBERSICHT\nHistorische Eintragung: "
                "ERRICHTUNGSERKLÄRUNG vom 01.01.2020"
            ),
        )
        initial = FinalUBOResult(
            entities=[self.target, owner],
            relationships=[ownership],
            ubo_analysis=UBOAnalysis(target_entity=None),
        )

        processed = post_process_final_output(initial, [current_register], [])

        self.assertEqual(processed.ubo_analysis.ubo_resolution_status, "determined")

    def test_current_register_in_group_overrides_formation_history_semantics(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Natural Owner")
        ownership = synthetic_relationship(
            "owner-target",
            owner.name,
            self.target.name,
            "owns",
            percent=100.0,
        )
        formation = DocumentSegment(
            source_file="synthetic-deed.txt",
            source_document_id="document_deed",
            page=1,
            extraction_method="pdf_text",
            text=(
                "ERRICHTUNGSERKLÄRUNG\n"
                "Die Firma der Gesellschaft lautet Synthetic Target GmbH."
            ),
        )
        current_register = DocumentSegment(
            source_file="synthetic-register.txt",
            source_document_id="document_synthetic",
            page=1,
            extraction_method="pdf_text",
            text="FIRMENBUCH\nFIRMA\nSynthetic Target GmbH\nRECHTSFORM\nGmbH",
        )
        initial = FinalUBOResult(
            entities=[self.target, owner],
            relationships=[ownership],
            ubo_analysis=UBOAnalysis(target_entity=None),
        )

        processed = post_process_final_output(
            initial,
            [formation, current_register],
            [],
            historical=False,
        )

        self.assertEqual(processed.ubo_analysis.ubo_resolution_status, "determined")

    def test_historical_percentage_is_not_borrowed_by_current_unknown_edge(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Natural Owner")
        historical_ownership = synthetic_relationship(
            "historical-owner-target",
            owner.name,
            self.target.name,
            "owns",
            percent=100.0,
            source_document_id="document_deed",
            source_file="synthetic-deed.txt",
        )
        current_unknown_ownership = synthetic_relationship(
            "current-owner-target",
            owner.name,
            self.target.name,
            "owns",
            source_document_id="document_synthetic",
            source_file="synthetic-register.txt",
        )
        formation = DocumentSegment(
            source_file="synthetic-deed.txt",
            source_document_id="document_deed",
            page=1,
            extraction_method="pdf_text",
            text="ERRICHTUNGSERKLÄRUNG\nSynthetic historical assertion.",
        )
        current_register = DocumentSegment(
            source_file="synthetic-register.txt",
            source_document_id="document_synthetic",
            page=1,
            extraction_method="pdf_text",
            text="FIRMENBUCH\nSynthetic current assertion without a percentage.",
        )
        initial = FinalUBOResult(
            entities=[self.target, owner],
            relationships=[historical_ownership, current_unknown_ownership],
            ubo_analysis=UBOAnalysis(target_entity=None),
        )

        processed = post_process_final_output(
            initial,
            [formation, current_register],
            [],
            historical=False,
            historical_source_document_ids={"document_deed"},
        )

        # The full graph remains auditable and retains both source assertions.
        self.assertEqual(len(processed.relationships), 1)
        self.assertEqual(processed.relationships[0].ownership_percent, 100.0)
        self.assertEqual(
            {
                reference.source_document_id
                for reference in processed.relationships[0].evidence_references
            },
            {"document_deed", "document_synthetic"},
        )
        # Current UBO reasoning cannot borrow the deed's numeric material fact.
        self.assertEqual(processed.ubo_analysis.ubo_resolution_status, "unresolved")
        self.assertEqual(processed.ubo_analysis.resolved_direct_ownership_percent, 0.0)
        self.assertEqual(processed.ubo_analysis.ubo_list, [])

    def test_current_percentage_remains_eligible_when_historical_edge_matches(self) -> None:
        owner = synthetic_entity("owner", "person", "Synthetic Natural Owner")
        relationships = [
            synthetic_relationship(
                "historical-owner-target",
                owner.name,
                self.target.name,
                "owns",
                percent=100.0,
                source_document_id="document_deed",
                source_file="synthetic-deed.txt",
            ),
            synthetic_relationship(
                "current-owner-target",
                owner.name,
                self.target.name,
                "owns",
                percent=100.0,
                source_document_id="document_synthetic",
                source_file="synthetic-register.txt",
            ),
        ]
        segments = [
            DocumentSegment(
                source_file="synthetic-deed.txt",
                source_document_id="document_deed",
                page=1,
                extraction_method="pdf_text",
                text="ERRICHTUNGSERKLÄRUNG\nSynthetic historical assertion.",
            ),
            DocumentSegment(
                source_file="synthetic-register.txt",
                source_document_id="document_synthetic",
                page=1,
                extraction_method="pdf_text",
                text="FIRMENBUCH\nSynthetic current numeric assertion.",
            ),
        ]
        initial = FinalUBOResult(
            entities=[self.target, owner],
            relationships=relationships,
            ubo_analysis=UBOAnalysis(target_entity=None),
        )

        processed = post_process_final_output(
            initial,
            segments,
            [],
            historical=False,
            historical_source_document_ids={"document_deed"},
        )

        self.assertEqual(processed.ubo_analysis.ubo_resolution_status, "determined")
        self.assertEqual(processed.ubo_analysis.resolved_direct_ownership_percent, 100.0)
        self.assertEqual(
            [item.person_name for item in processed.ubo_analysis.ubo_list],
            [owner.name],
        )

    def test_additive_schema_defaults_preserve_legacy_construction(self) -> None:
        analysis = UBOAnalysis(target_entity=self.target.name)

        self.assertFalse(analysis.direct_ownership_layer_complete)
        self.assertFalse(analysis.ultimate_ownership_chain_complete)
        self.assertEqual(analysis.resolved_direct_ownership_percent, 0.0)
        self.assertEqual(analysis.resolved_ultimate_ownership_percent, 0.0)
        self.assertEqual(analysis.unresolved_upstream_entities, [])
        self.assertEqual(analysis.fallback_candidates, [])
        self.assertEqual(analysis.ubo_resolution_status, "unresolved")


if __name__ == "__main__":
    unittest.main()
