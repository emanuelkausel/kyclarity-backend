from __future__ import annotations

import unittest

from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference_detailed
from domain.target_resolution import resolve_target_entity_detailed
from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.postprocess_service import build_fast_chart_partial_output, build_response_payload, post_process_final_output


def sample_entity(
    *,
    entity_id: str,
    entity_type: str = "company",
    name: str,
    canonical_name: str | None = None,
    registration_number: str | None = None,
    confidence: str = "high",
    evidence_text: str | None = None,
) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": canonical_name or name.lower(),
            "jurisdiction": "AT",
            "registration_number": registration_number,
            "address": None,
            "source_file": "scan.pdf",
            "page": 1,
            "evidence_text": evidence_text or name,
            "confidence": confidence,
        }
    )


def sample_relationship(
    *,
    relationship_id: str,
    from_name: str,
    to_name: str,
    relationship_type: str = "owns",
    confidence: str = "high",
    evidence_text: str = "",
    ownership_percent: float | None = None,
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": relationship_id,
            "from_entity_name": from_name,
            "to_entity_name": to_name,
            "relationship_type": relationship_type,
            "ownership_percent": ownership_percent,
            "ownership_basis": "unknown" if ownership_percent is None else "direct",
            "source_file": "scan.pdf",
            "page": 1,
            "evidence_text": evidence_text or f"{from_name} -> {to_name}",
            "confidence": confidence,
        }
    )


class UncertaintyContractTests(unittest.TestCase):
    def test_reference_resolution_returns_ambiguous_for_multiple_plausible_company_matches(self):
        entities = [
            sample_entity(entity_id="a", name="Acme GmbH", registration_number="FN 1"),
            sample_entity(entity_id="b", name="Acme GmbH", registration_number="FN 2"),
        ]
        result = resolve_entity_reference_detailed("Acme GmbH", alias_index=build_entity_alias_index(entities), preferred_types=("company",))
        self.assertIsNone(result.entity)
        self.assertEqual(result.status, "ambiguous")

    def test_reference_resolution_supports_safe_company_short_form_aliases(self):
        entities = [
            sample_entity(entity_id="a", name="IMFARR Beteiligungs GmbH"),
            sample_entity(entity_id="b", name="NFL Capital Partners S.à r.l.", confidence="medium"),
        ]

        result = resolve_entity_reference_detailed(
            "IMFARR",
            alias_index=build_entity_alias_index(entities),
            preferred_types=("company",),
        )

        self.assertIsNotNone(result.entity)
        self.assertEqual(result.entity.name, "IMFARR Beteiligungs GmbH")
        self.assertEqual(result.status, "resolved")

    def test_reference_resolution_expands_company_abbreviation_tokens(self):
        entities = [
            sample_entity(entity_id="a", name="SN Beteiligungen Holding AG"),
            sample_entity(entity_id="b", name="Virtus Siebenundzwanzig Beteiligungs GmbH"),
        ]

        short_result = resolve_entity_reference_detailed(
            "SN Bet. Holding AG",
            alias_index=build_entity_alias_index(entities),
            preferred_types=("company",),
        )
        numeric_result = resolve_entity_reference_detailed(
            "Virtus 27 Bet. GmbH",
            alias_index=build_entity_alias_index(entities),
            preferred_types=("company",),
        )

        self.assertEqual(short_result.entity.name, "SN Beteiligungen Holding AG")
        self.assertEqual(numeric_result.entity.name, "Virtus Siebenundzwanzig Beteiligungs GmbH")

    def test_target_resolution_returns_ambiguous_when_fallback_candidates_are_tied(self):
        entities = [
            sample_entity(entity_id="a", name="Acme Holding GmbH", confidence="medium"),
            sample_entity(entity_id="b", name="Acme Beteiligungs GmbH", confidence="medium"),
        ]
        result = resolve_target_entity_detailed(entities, [])
        self.assertIsNone(result.entity)
        self.assertEqual(result.status, "ambiguous")

    def test_new_address_and_insolvency_roles_support_target_resolution(self):
        entities = [
            sample_entity(entity_id="target", name="Lifecycle Target GmbH"),
            sample_entity(entity_id="decoy", name="Historical Mention GmbH"),
            sample_entity(
                entity_id="seat",
                entity_type="address",
                name="Synthetic City",
            ),
            sample_entity(
                entity_id="administrator",
                entity_type="person",
                name="Alex Example",
            ),
        ]
        relationships = [
            sample_relationship(
                relationship_id="seat-role",
                from_name="Lifecycle Target GmbH",
                to_name="Synthetic City",
                relationship_type="registered_seat",
            ),
            sample_relationship(
                relationship_id="insolvency-role",
                from_name="Alex Example",
                to_name="Lifecycle Target GmbH",
                relationship_type="insolvency_administrator_of",
            ),
        ]

        result = resolve_target_entity_detailed(entities, relationships)

        self.assertEqual(result.status, "resolved")
        self.assertEqual(result.entity.name, "Lifecycle Target GmbH")

    def test_build_response_payload_exposes_quality_and_ambiguity_flags(self):
        entities = [
            sample_entity(entity_id="a", name="Acme GmbH", registration_number="FN 1", confidence="medium"),
            sample_entity(entity_id="synthetic-person-1", entity_type="person", name="Max Mustermann", canonical_name="max mustermann", confidence="low"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="rel-1",
                from_name="Unknown Owner",
                to_name="Acme GmbH",
                confidence="low",
                evidence_text="unclear chart arrow",
            )
        ]
        result = FinalUBOResult(
            entities=entities,
            relationships=relationships,
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=["target unresolved"],
            ),
        )
        payload = build_response_payload(result)
        self.assertEqual(payload["quality"]["confidence"], "low")
        self.assertTrue(payload["ambiguity_flags"])
        synthetic_person = next(entity for entity in payload["entities"] if entity["name"] == "Max Mustermann")
        self.assertEqual(synthetic_person["provenance"], "repaired")
        rel_payload = payload["relationships"][0]
        self.assertEqual(rel_payload["provenance"], "repaired")
        self.assertTrue(rel_payload["ambiguity_flags"])

    def test_build_response_payload_exposes_structured_chart_uncertainty_fields(self):
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="a", name="Acme GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity="Acme GmbH",
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[
                    "chart_ambiguous_entity:SN Bet. Holding AG",
                    "chart_unresolved_percentage:50% ALARA Co",
                    "chart_weak_evidence:Acme Holding GmbH 75% Beta Projekt GmbH",
                ],
                ambiguous_entities=["SN Bet. Holding AG"],
                unresolved_percentages=["50% ALARA Co"],
                weak_evidence_flags=["Acme Holding GmbH 75% Beta Projekt GmbH"],
            ),
        )

        payload = build_response_payload(result)

        self.assertIn("chart:ambiguous_entity", payload["quality"]["ambiguity_flags"])
        self.assertEqual(payload["ubo_analysis"]["ambiguous_entities"], ["SN Bet. Holding AG"])
        self.assertEqual(payload["ubo_analysis"]["unresolved_percentages"], ["50% ALARA Co"])
        self.assertEqual(
            payload["ubo_analysis"]["weak_evidence_flags"],
            ["Acme Holding GmbH 75% Beta Projekt GmbH"],
        )

    def test_post_process_skips_weak_endpoint_materialization(self):
        final_output = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Acme KG", canonical_name="acme kg")],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="wird mit",
                    to_name="Acme KG",
                    relationship_type="general_partner_of",
                    confidence="low",
                    evidence_text="wird mit Komplementaer",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )
        processed = post_process_final_output(final_output, [], [])
        self.assertFalse(any(entity.name == "wird mit" for entity in processed.entities))
        self.assertTrue(
            any("Skipped weak endpoint materialization" in note for note in processed.ubo_analysis.unresolved_ambiguities)
        )

    def test_post_process_extracts_structured_chart_uncertainty_from_builder_markers(self):
        final_output = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Acme GmbH", canonical_name="acme gmbh")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity="Acme GmbH",
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        processed = post_process_final_output(
            final_output,
            [],
            [
                "chart_ambiguous_edge:Acme Holding GmbH 75% Beta Projekt GmbH",
                "chart_unresolved_direction:Acme Holding GmbH 75% Beta Projekt GmbH",
            ],
        )

        self.assertEqual(
            processed.ubo_analysis.ambiguous_edges,
            ["Acme Holding GmbH 75% Beta Projekt GmbH"],
        )
        self.assertEqual(
            processed.ubo_analysis.unresolved_directions,
            ["Acme Holding GmbH 75% Beta Projekt GmbH"],
        )

    def test_fast_chart_partial_output_preserves_structured_uncertainty_without_ubo_reconstruction(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="NFL Capital Partners S.à r.l.", confidence="medium"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="NFL Capital Partners S.à r.l.",
                    ownership_percent=75.0,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        processed = build_fast_chart_partial_output(
            final_output,
            [
                "chart_builder:local_partial_timeout_avoidance",
                "chart_unresolved_percentage:50% ALARA Co",
            ],
        )

        self.assertEqual(processed.ubo_analysis.ubo_list, [])
        self.assertIn("Fast chart partial finalization used to avoid worker timeout.", processed.ubo_analysis.notes)
        self.assertEqual(processed.ubo_analysis.unresolved_percentages, ["50% ALARA Co"])
        self.assertIn("chart_builder:local_partial_timeout_avoidance", processed.ubo_analysis.unresolved_ambiguities)

    def test_fast_chart_partial_output_filters_garbage_chart_entities_and_role_edges(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="SN Beteiligungen Holding AG"),
                sample_entity(entity_id="company-2", name="Leipzig 416 GmbH"),
                sample_entity(
                    entity_id="company-3",
                    name=(
                        "Rathausstr. 20/1, Wien | FN 488389w Käthe-Kollwitz-Straße 5, 04109 Leipzig "
                        "Rathausstr. 20/1, Wien | FN 502002p 50% Partner SN Beteiligungen Holding AG Weitere LUX"
                    ),
                    confidence="medium",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="SN Beteiligungen Holding AG",
                    to_name="Leipzig 416 GmbH",
                    ownership_percent=50.0,
                    confidence="medium",
                ),
                sample_relationship(
                    relationship_id="rel-2",
                    from_name=(
                        "Rathausstr. 20/1, Wien | FN 488389w Käthe-Kollwitz-Straße 5, 04109 Leipzig "
                        "Rathausstr. 20/1, Wien | FN 502002p 50% Partner SN Beteiligungen Holding AG Weitere LUX"
                    ),
                    to_name="Leipzig 416 GmbH",
                    relationship_type="managing_director_of",
                    confidence="medium",
                ),
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        processed = build_fast_chart_partial_output(final_output, ["chart_builder:local_partial_timeout_avoidance"])

        self.assertEqual(processed.ubo_analysis.target_entity, "Leipzig 416 GmbH")
        self.assertEqual([entity.name for entity in processed.entities], ["SN Beteiligungen Holding AG", "Leipzig 416 GmbH"])
        self.assertEqual(len(processed.relationships), 1)
        self.assertEqual(processed.relationships[0].relationship_type, "owns")

    def test_build_response_payload_downgrades_fallback_only_ubo_confidence(self):
        entities = [
            sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
            sample_entity(entity_id="person-1", entity_type="person", name="Katharina Widhalm-Budak"),
            sample_entity(entity_id="person-2", entity_type="person", name="Nemat Farrokhnia"),
            sample_entity(entity_id="person-3", entity_type="person", name="Stephan RIEL"),
        ]
        relationships = [
            sample_relationship(
                relationship_id="rel-1",
                from_name="Katharina Widhalm-Budak",
                to_name="IMFARR Beteiligungs GmbH",
                relationship_type="managing_director_of",
                confidence="high",
            ),
            sample_relationship(
                relationship_id="rel-2",
                from_name="Nemat Farrokhnia",
                to_name="IMFARR Beteiligungs GmbH",
                relationship_type="managing_director_of",
                confidence="high",
            ),
            sample_relationship(
                relationship_id="rel-3",
                from_name="Stephan RIEL",
                to_name="IMFARR Beteiligungs GmbH",
                relationship_type="managing_director_of",
                confidence="high",
            ),
        ]
        fallback_ubos = [
            {
                "person_name": "Katharina Widhalm-Budak",
                "canonical_name": "katharina widhalm-budak",
                "total_effective_ownership_percent": None,
                "control_basis": ["senior_managing_official"],
                "chains": ["Katharina Widhalm-Budak -> IMFARR Beteiligungs GmbH"],
                "is_fallback_ubo": True,
                "confidence": "low",
            },
            {
                "person_name": "Nemat Farrokhnia",
                "canonical_name": "nemat farrokhnia",
                "total_effective_ownership_percent": None,
                "control_basis": ["senior_managing_official"],
                "chains": ["Nemat Farrokhnia -> IMFARR Beteiligungs GmbH"],
                "is_fallback_ubo": True,
                "confidence": "low",
            },
            {
                "person_name": "Stephan RIEL",
                "canonical_name": "stephan riel",
                "total_effective_ownership_percent": None,
                "control_basis": ["senior_managing_official"],
                "chains": ["Stephan RIEL -> IMFARR Beteiligungs GmbH"],
                "is_fallback_ubo": True,
                "confidence": "low",
            },
        ]
        result = FinalUBOResult(
            entities=entities,
            relationships=relationships,
            ubo_analysis=UBOAnalysis(
                target_entity="IMFARR Beteiligungs GmbH",
                ubo_list=fallback_ubos,
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=fallback_ubos,
                chains=[],
                notes=["Senior managing official fallback applied because no ownership or control UBO could be established."],
                unresolved_ambiguities=[],
            ),
        )

        payload = build_response_payload(result)

        self.assertEqual(payload["quality"]["confidence"], "low")
        self.assertEqual(payload["quality"]["evidence_strength"], "weak")
        self.assertEqual(payload["quality"]["evidence_coverage"], "partial")
        self.assertIn("ubo:fallback_only", payload["quality"]["ambiguity_flags"])

    def test_post_process_downgrades_sparse_organigram_graph(self):
        final_output = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="ACF Privatstiftung", entity_type="foundation"),
                sample_entity(entity_id="person-1", entity_type="person", name="Nemat Farrokhnia"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="Nemat Farrokhnia",
                    to_name="ACF Privatstiftung",
                    relationship_type="foundation_board_member_of",
                    confidence="high",
                ),
                sample_relationship(
                    relationship_id="rel-2",
                    from_name="ACF Privatstiftung",
                    to_name="IMFARR Beteiligungs GmbH",
                    relationship_type="owns",
                    ownership_percent=100.0,
                    confidence="high",
                ),
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        processed = post_process_final_output(
            final_output,
            [type("Segment", (), {"source_file": "Struktur IMFARR Group.pdf", "page": 1, "text": "Group structure organigram"})()],
            [],
        )
        payload = build_response_payload(processed)

        self.assertEqual(payload["quality"]["confidence"], "low")
        self.assertEqual(payload["quality"]["evidence_strength"], "weak")
        self.assertEqual(payload["quality"]["evidence_coverage"], "partial")
        self.assertIn("chart:ownership_chain_partial", payload["quality"]["ambiguity_flags"])

    def test_build_response_payload_normalizes_verbose_chart_ambiguities(self):
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity="IMFARR Beteiligungs GmbH",
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[
                    (
                        "Page 7 contains multiple standalone percentages (e.g., \"50%\", \"100%\", \"6%\") "
                        "near several company names but the chunk does not explicitly state which entity "
                        "owns which target company for these percentages; therefore no ownership relationships "
                        "were created for them."
                    ),
                    "The OCR-corrupted section containing multiple '100% GF ...' does not allow reliable attribution.",
                ],
            ),
        )

        payload = build_response_payload(result)

        self.assertIn("chart:ownership_context_missing", payload["quality"]["ambiguity_flags"])
        self.assertIn("chart:ocr_corruption_detected", payload["quality"]["ambiguity_flags"])
        self.assertIn("chart:ownership_context_missing", payload["ubo_analysis"]["unresolved_ambiguities"])
        self.assertIn("chart:ocr_corruption_detected", payload["ubo_analysis"]["unresolved_ambiguities"])

    def test_build_response_payload_preserves_ambiguity_details_for_operator_context(self):
        message = (
            "The 'R.C.S. Luxembourg: B213.160' references appear without clearly associated entity names "
            "in the provided excerpt."
        )
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity="IMFARR Beteiligungs GmbH",
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[message],
            ),
        )

        payload = build_response_payload(result)

        self.assertEqual(payload["ubo_analysis"]["ambiguity_details"][0]["code"], "chart:registration_reference_unbound")
        self.assertEqual(payload["ubo_analysis"]["ambiguity_details"][0]["message"], message)

    def test_build_response_payload_deduplicates_partnership_detail_by_normalized_code(self):
        liability_note = (
            "Liability amounts were not converted into ownership percentages; "
            "explicit synthetic amounts remain attached to legal-role relationships."
        )
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Synthetic Partnership GmbH & Co KG")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity="Synthetic Partnership GmbH & Co KG",
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[
                    liability_note,
                    f"parser_partnership: {liability_note}",
                ],
            ),
        )

        payload = build_response_payload(result)

        self.assertEqual(
            payload["ubo_analysis"]["ambiguity_details"],
            [
                {
                    "code": "partnership:liability_not_ownership",
                    "message": (
                        "The register states partner liability amounts, not economic ownership percentages; "
                        "no ownership percentage was inferred."
                    ),
                }
            ],
        )

    def test_build_response_payload_remaps_target_candidates_to_public_entity_ids_from_name_and_register(self):
        first_name = "Northwind Holdings Synthetic GmbH"
        second_name = "Meridian Projects Synthetic GmbH"
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name=first_name),
                sample_entity(
                    entity_id="company-2",
                    name=second_name,
                    registration_number="FN 700001 a",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name=first_name,
                    to_name=second_name,
                    ownership_percent=74.5,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=["Fast chart partial finalization used to avoid worker timeout."],
                unresolved_ambiguities=[
                    "chart_builder:local_partial_timeout_avoidance",
                    "graph:partial_survivor_only",
                    "target_entity:ambiguous",
                ],
            ),
        )

        payload = build_response_payload(result)

        candidates_by_name = {candidate["name"]: candidate["entity_id"] for candidate in payload["graph"]["target_candidates"]}
        entity_ids_by_name = {entity["name"]: entity["id"] for entity in payload["entities"]}
        self.assertEqual(
            candidates_by_name[first_name],
            entity_ids_by_name[first_name],
        )
        self.assertEqual(
            candidates_by_name[second_name],
            entity_ids_by_name[second_name],
        )

    def test_build_response_payload_persists_survivor_filtered_ambiguity_details(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(
                    entity_id="company-2",
                    name="MONTIBUS Projektentwicklungs GmbH",
                    registration_number="FN 450364a",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    ownership_percent=74.5,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=["Fast chart partial finalization used to avoid worker timeout."],
                unresolved_ambiguities=[
                    "chart_ambiguous_edge:Projekt: Palais am Parlament | 50% Farro Construction GmbH",
                    "chart_unresolved_percentage:50% Partner: EP-Immo Beteiligungsgesellschaft m.b.H. 25% SN Beteiligungen Holding AG (+25% stille Beteiligung) 100% Montibus Kreuzberg GmbH MONTIBUS Projektentwicklungs GmbH",
                    "chart_unresolved_percentage:ACP Beteiligungsgesellschaft mbH 100% Deutschland AG Frankfurt, HRB 116801",
                    "chart_builder:local_partial_timeout_avoidance",
                    "graph:partial_survivor_only",
                    "target_entity:ambiguous",
                ],
                ambiguous_edges=["Projekt: Palais am Parlament | 50% Farro Construction GmbH"],
                unresolved_percentages=[
                    "50% Partner: EP-Immo Beteiligungsgesellschaft m.b.H. 25% SN Beteiligungen Holding AG (+25% stille Beteiligung) 100% Montibus Kreuzberg GmbH MONTIBUS Projektentwicklungs GmbH",
                    "ACP Beteiligungsgesellschaft mbH 100% Deutschland AG Frankfurt, HRB 116801",
                ],
            ),
        )

        payload = build_response_payload(result)

        detail_messages = [detail["message"] for detail in payload["ubo_analysis"]["ambiguity_details"]]
        self.assertTrue(any("MONTIBUS Projektentwicklungs GmbH" in message for message in detail_messages))
        self.assertFalse(any("ACP Beteiligungsgesellschaft" in message for message in detail_messages))

    def test_fast_chart_partial_filters_merged_legal_form_labels_and_timeline_noise(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(
                    entity_id="company-2",
                    name="Central Park CP GmbH Virtus Siebenundzwanzig Beteiligungs GmbH",
                ),
                sample_entity(entity_id="company-3", name="12.11.2021 NFa Privatstiftung 1"),
                sample_entity(entity_id="company-4", name="DP AG Projekte in deutschen Projektgesellschaften:"),
                sample_entity(entity_id="company-5", name="Privatstiftung", entity_type="foundation"),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual([entity.name for entity in filtered.entities], ["IMFARR Beteiligungs GmbH"])

    def test_fast_chart_partial_drops_structural_edges_to_filtered_chart_blobs(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(
                    entity_id="company-2",
                    name="Montibus Kreuzberg GmbH MONTIBUS Projektentwicklungs GmbH",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="Montibus Kreuzberg GmbH MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=50.0,
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual(len(filtered.entities), 1)
        self.assertFalse(filtered.relationships)

    def test_fast_chart_partial_keeps_target_ambiguous_for_noisy_single_edge_graph(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="MONTIBUS Projektentwicklungs GmbH"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(
            result,
            [
                "chart_builder:local_partial_timeout_avoidance",
                "chart_weak_evidence:MONTIBUS Projektentwicklungs GmbH Rathausstr. 20/1 Wien FN 450364a 74,5% IMFARR 25,5% ALARA",
                "chart_unresolved_direction:MONTIBUS Projektentwicklungs GmbH Rathausstr. 20/1 Wien FN 450364a 74,5% IMFARR 25,5% ALARA",
                "chart_unresolved_percentage:74,5% IMFARR / 25,5% ALARA Consulting GmbH SRB Projektentwicklung GmbH",
            ],
        )
        payload = build_response_payload(filtered)

        self.assertIsNone(filtered.ubo_analysis.target_entity)
        self.assertIsNone(payload["graph"]["target_entity_id"])
        self.assertEqual(payload["graph"]["target_resolution_status"], "ambiguous")

    def test_fast_chart_partial_filters_role_prefixed_and_truncated_labels(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="MONTIBUS Projektentwicklungs GmbH"),
                sample_entity(entity_id="company-2", name="Komplementär: RSTR Immobilien GmbH (selbst)"),
                sample_entity(entity_id="company-3", name="TRAIRESIDENZ Projektentwicklung GmbH Komple"),
                sample_entity(entity_id="company-4", name="Zweitstifterin & Vermögensverwaltung KG"),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual([entity.name for entity in filtered.entities], ["MONTIBUS Projektentwicklungs GmbH"])

    def test_fast_chart_partial_suppresses_merged_sarl_variant_entities(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="Montibus Holding S.à r.l."),
                sample_entity(entity_id="company-2", name="Airgate One Beteiligung S.à r.l. Hugos Wohngärten GmbH,"),
                sample_entity(
                    entity_id="company-3",
                    name="4Pro Projektmanagement- und KommunikationsgmbH IMFARR HDG Beteiligungs GmbH",
                ),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual([entity.name for entity in filtered.entities], ["Montibus Holding S.à r.l."])

    def test_fast_chart_partial_collapses_duplicate_registration_number_survivors(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="company-1",
                    name="MONTIBUS Projektentwicklungs GmbH",
                    registration_number="FN 450364a",
                ),
                sample_entity(
                    entity_id="company-2",
                    name="SRB Projektentwicklung GmbH",
                    registration_number="FN450364A",
                ),
                sample_entity(
                    entity_id="company-3",
                    name="IMFARR Beteiligungs GmbH",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="SRB Projektentwicklung GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual(
            sorted(entity.name for entity in filtered.entities),
            ["IMFARR Beteiligungs GmbH", "MONTIBUS Projektentwicklungs GmbH"],
        )
        self.assertEqual(filtered.relationships[0].to_entity_name, "MONTIBUS Projektentwicklungs GmbH")

    def test_fast_chart_partial_drops_standalone_former_name_parenthetical_entities(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMSA Beteiligungen Holding S.a r.l."),
                sample_entity(
                    entity_id="company-2",
                    name="(vormals Silberturm Beteiligungen 1 S.A.R.L.)",
                    registration_number="RCS B12345",
                ),
                sample_entity(
                    entity_id="company-3",
                    name="(ehemals Alpha Beteiligungen GmbH)",
                    registration_number="FN 12345a",
                ),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual([entity.name for entity in filtered.entities], ["IMSA Beteiligungen Holding S.a r.l."])

    def test_build_response_payload_caps_oversized_ambiguity_payloads(self):
        long_snippets = [
            f"chart_weak_evidence:Corrupted OCR strip {index} " + ("A" * 400)
            for index in range(14)
        ]
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Acme GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=long_snippets,
                weak_evidence_flags=[snippet.split(":", 1)[1] for snippet in long_snippets],
            ),
        )

        payload = build_response_payload(result)
        weak_evidence = payload["ubo_analysis"]["weak_evidence_flags"]
        ambiguity_details = payload["ubo_analysis"]["ambiguity_details"]

        self.assertLessEqual(len(weak_evidence), 13)
        self.assertTrue(weak_evidence[-1].endswith("omitted from public output."))
        self.assertTrue(all(len(item) <= 241 for item in weak_evidence[:-1]))
        self.assertLessEqual(len(ambiguity_details), 13)
        self.assertEqual(ambiguity_details[-1]["code"], "summary:omitted")
        self.assertTrue(all(len(item["message"]) <= 241 for item in ambiguity_details[:-1]))

    def test_build_response_payload_drops_low_signal_ocr_garbage_ambiguities(self):
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Acme GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[
                    "chart_weak_evidence:100% 100% 100% 100% 100% 100%",
                    "chart_weak_evidence:A B C D E F G H I J",
                    "chart_unresolved_percentage:10,1% 89,9% 10,1%",
                    "chart_ambiguous_edge:Readable survivor example Montibus Holding S.à r.l. 50% Partner SN Beteiligungen Holding AG",
                ],
                weak_evidence_flags=[
                    "100% 100% 100% 100% 100% 100%",
                    "A B C D E F G H I J",
                ],
                unresolved_percentages=["10,1% 89,9% 10,1%"],
                ambiguous_edges=["Readable survivor example Montibus Holding S.à r.l. 50% Partner SN Beteiligungen Holding AG"],
            ),
        )

        payload = build_response_payload(result)

        self.assertFalse(payload["ubo_analysis"]["weak_evidence_flags"])
        self.assertFalse(payload["ubo_analysis"]["unresolved_percentages"])
        self.assertEqual(
            payload["ubo_analysis"]["ambiguous_edges"],
            ["Readable survivor example Montibus Holding S.à r.l. 50% Partner SN Beteiligungen Holding AG"],
        )
        detail_messages = [item["message"] for item in payload["ubo_analysis"]["ambiguity_details"]]
        self.assertTrue(any("Readable survivor example" in message for message in detail_messages))
        self.assertFalse(any("100% 100% 100%" in message for message in detail_messages))

    def test_build_response_payload_drops_lp_mlp_gp_percentage_spam(self):
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Acme GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[
                    "chart_unresolved_percentage:44,94% LP 44,94% LP 100% 10,1% LP 0,01% MLP",
                    "chart_unresolved_percentage:10,1% LP 0,01% MLP Kastenbauer 0,01% GP",
                    "chart_weak_evidence:Readable ambiguity example with named parties and ownership context",
                ],
                unresolved_percentages=[
                    "44,94% LP 44,94% LP 100% 10,1% LP 0,01% MLP",
                    "10,1% LP 0,01% MLP Kastenbauer 0,01% GP",
                ],
                weak_evidence_flags=["Readable ambiguity example with named parties and ownership context"],
            ),
        )

        payload = build_response_payload(result)

        self.assertFalse(payload["ubo_analysis"]["unresolved_percentages"])
        self.assertEqual(
            payload["ubo_analysis"]["weak_evidence_flags"],
            ["Readable ambiguity example with named parties and ownership context"],
        )

    def test_build_response_payload_drops_percentage_register_hybrid_ambiguities(self):
        result = FinalUBOResult(
            entities=[sample_entity(entity_id="company-1", name="Acme GmbH")],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[
                    "chart_unresolved_percentage:+ Detlef Koch 100% Airgate One Beteiligung S.à r.l. Hugos Wohngärten GmbH,",
                    "chart_unresolved_percentage:10,1% LP 0,01% MLP Kastenbauer 0,01% GP Kastenbauer Straße Straße SCS Verwaltungs S.à r.l.",
                    "chart_weak_evidence:100% Volksgartenstraße 5/6, 1010 Wien | Firmenbuch: FN 479303h 100% Rathausstr. 20/1, 1010 Wien | Firmenbuch: FN 551337s GF: Dipl.-Ing. Nematollah Farrokhnia GF: Adrian-Florin Ivanovici 90% Virtus Dreiundzwanzig Beteiligungs GmbH",
                    "chart_weak_evidence:Readable ambiguity example with named parties and ownership context",
                ],
                unresolved_percentages=[
                    "+ Detlef Koch 100% Airgate One Beteiligung S.à r.l. Hugos Wohngärten GmbH,",
                    "10,1% LP 0,01% MLP Kastenbauer 0,01% GP Kastenbauer Straße Straße SCS Verwaltungs S.à r.l.",
                ],
                weak_evidence_flags=[
                    "100% Volksgartenstraße 5/6, 1010 Wien | Firmenbuch: FN 479303h 100% Rathausstr. 20/1, 1010 Wien | Firmenbuch: FN 551337s GF: Dipl.-Ing. Nematollah Farrokhnia GF: Adrian-Florin Ivanovici 90% Virtus Dreiundzwanzig Beteiligungs GmbH",
                    "Readable ambiguity example with named parties and ownership context",
                ],
            ),
        )

        payload = build_response_payload(result)

        self.assertFalse(payload["ubo_analysis"]["unresolved_percentages"])
        self.assertEqual(
            payload["ubo_analysis"]["weak_evidence_flags"],
            ["Readable ambiguity example with named parties and ownership context"],
        )
        detail_messages = [item["message"] for item in payload["ubo_analysis"]["ambiguity_details"]]
        self.assertFalse(any("Airgate One Beteiligung" in message for message in detail_messages))
        self.assertFalse(any("Volksgartenstraße 5/6" in message for message in detail_messages))
        self.assertTrue(any("Readable ambiguity example" in message for message in detail_messages))

    def test_build_response_payload_downgrades_lone_surviving_structural_edge_in_noisy_chart_partial(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="MONTIBUS Projektentwicklungs GmbH"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=["Fast chart partial finalization used to avoid worker timeout."],
                unresolved_ambiguities=[
                    "chart_builder:local_partial_timeout_avoidance",
                    "chart:weak_evidence",
                    "chart:unresolved_direction",
                ],
                weak_evidence_flags=["Readable but weak chart survivor example"],
                unresolved_directions=["Readable but weak direction survivor example"],
            ),
        )

        payload = build_response_payload(result)
        relationship_payload = payload["relationships"][0]

        self.assertEqual(payload["graph"]["target_resolution_status"], "ambiguous")
        self.assertEqual(relationship_payload["resolution_status"], "ambiguous")
        self.assertEqual(relationship_payload["resolution_confidence"], "low")
        self.assertEqual(relationship_payload["provenance"], "partial_noisy_chart_survivor")
        self.assertIn("chart:noisy_partial_survivor", relationship_payload["ambiguity_flags"])

    def test_fast_chart_partial_keeps_only_connected_survivor_component_for_noisy_partial(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="MONTIBUS Projektentwicklungs GmbH"),
                sample_entity(entity_id="company-3", name="ACF Privatstiftung"),
                sample_entity(entity_id="company-4", name="RF & IR Immo Invest GmbH"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(
            result,
            [
                "chart_builder:local_partial_timeout_avoidance",
                "chart:weak_evidence",
                "chart:unresolved_direction",
                "chart:unresolved_percentage",
            ],
        )

        self.assertEqual(
            sorted(entity.name for entity in filtered.entities),
            ["IMFARR Beteiligungs GmbH", "MONTIBUS Projektentwicklungs GmbH"],
        )
        self.assertEqual(len(filtered.relationships), 1)
        self.assertIn("graph:partial_survivor_only", filtered.ubo_analysis.unresolved_ambiguities)

    def test_build_response_payload_preserves_clean_single_edge_target_resolution(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="MONTIBUS Projektentwicklungs GmbH"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity="MONTIBUS Projektentwicklungs GmbH",
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=["Fast chart partial finalization used to avoid worker timeout."],
                unresolved_ambiguities=[],
            ),
        )

        payload = build_response_payload(result)

        self.assertEqual(payload["graph"]["target_resolution_status"], "resolved")
        target_entity_id = next(
            entity["id"]
            for entity in payload["entities"]
            if entity["name"] == "MONTIBUS Projektentwicklungs GmbH"
        )
        self.assertEqual(payload["ubo_analysis"]["target_entity_id"], target_entity_id)
        self.assertEqual(payload["relationships"][0]["resolution_status"], "resolved")
        self.assertEqual(payload["relationships"][0]["provenance"], "inferred")
        self.assertNotEqual(payload["relationships"][0]["provenance"], "partial_noisy_chart_survivor")

    def test_survivor_only_public_ambiguities_prioritize_local_context(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(
                    entity_id="company-2",
                    name="MONTIBUS Projektentwicklungs GmbH",
                    registration_number="FN 450364a",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=["Fast chart partial finalization used to avoid worker timeout."],
                unresolved_ambiguities=[
                    "chart:ambiguous_edge",
                    "chart:unresolved_direction",
                    "chart:unresolved_percentage",
                    "chart:weak_evidence",
                    "chart_builder:local_partial_timeout_avoidance",
                    "graph:partial_survivor_only",
                    "target_entity:ambiguous",
                    (
                        "chart_unresolved_percentage:50% Partner: EP-Immo Beteiligungsgesellschaft m.b.H. "
                        "25% SN Beteiligungen Holding AG (+25% stille Beteiligung) 100% Montibus Kreuzberg GmbH "
                        "MONTIBUS Projektentwicklungs GmbH"
                    ),
                    (
                        "chart_unresolved_percentage:50% GF: Adrian-Florin Ivanovici, Susanne Schnopfhagen-Metzger "
                        "Berlin, Mediaspree, Helen-Ernst-Str. (verkauft) 50% GF: Christian Strauss, Detlef Koch "
                        "Projekt: Leer | 50% EP-Immo Beteiligungsgesellschaft m.b.H."
                    ),
                    (
                        "chart_ambiguous_edge:MONTIBUS Projektentwicklungs GmbH Rathausstr. 20/1, Wien | FN 450364a "
                        "| 74,50% IMFARR / 25,5% ALARA Consulting GmbH"
                    ),
                ],
                unresolved_percentages=[
                    (
                        "50% Partner: EP-Immo Beteiligungsgesellschaft m.b.H. 25% SN Beteiligungen Holding AG "
                        "(+25% stille Beteiligung) 100% Montibus Kreuzberg GmbH MONTIBUS Projektentwicklungs GmbH"
                    ),
                    (
                        "50% GF: Adrian-Florin Ivanovici, Susanne Schnopfhagen-Metzger Berlin, Mediaspree, "
                        "Helen-Ernst-Str. (verkauft) 50% GF: Christian Strauss, Detlef Koch Projekt: Leer | "
                        "50% EP-Immo Beteiligungsgesellschaft m.b.H."
                    ),
                ],
                weak_evidence_flags=[
                    "MONTIBUS Projektentwicklungs GmbH FN 450364a 74,50% IMFARR / 25,5% ALARA Consulting GmbH",
                    "Berlin Tower (RIU) 50% GF Christian Strauss, Detlef Koch 50% EP-Immo Beteiligungsgesellschaft",
                ],
                unresolved_directions=[
                    "MONTIBUS Projektentwicklungs GmbH FN 450364a 74,50% IMFARR / 25,5% ALARA Consulting GmbH",
                    "Projekt: Palais am Parlament | 50% Farro Construction GmbH 50% SN Beteiligungen Holding AG",
                ],
            ),
        )

        payload = build_response_payload(result)

        unresolved_percentages = payload["ubo_analysis"]["unresolved_percentages"]
        self.assertTrue(any("montibus" in item.lower() for item in unresolved_percentages))
        self.assertFalse(any("helen-ernst-str" in item.lower() for item in unresolved_percentages))
        ambiguity_detail_messages = [detail["message"] for detail in payload["ubo_analysis"]["ambiguity_details"]]
        self.assertTrue(any("montibus" in message.lower() for message in ambiguity_detail_messages))
        self.assertFalse(any("palais am parlament" in message.lower() for message in ambiguity_detail_messages))

    def test_fast_chart_partial_preserves_clean_alias_entity_with_distinct_registration_numbers(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="company-1",
                    name="Montibus Holding S.à r.l.",
                    registration_number="RCS B260328",
                ),
                sample_entity(
                    entity_id="company-2",
                    name="IMSA Beteiligungen Holding S.a r.l.",
                    registration_number="RCS B260331",
                ),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual(
            sorted(entity.name for entity in filtered.entities),
            ["IMSA Beteiligungen Holding S.a r.l.", "Montibus Holding S.à r.l."],
        )

    def test_fast_chart_partial_coerces_obvious_privatstiftung_entities_to_foundation(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="ACF Privatstiftung"),
                sample_entity(entity_id="company-2", name="IMFARR Beteiligungs GmbH"),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])
        entity_types = {entity.name: entity.entity_type for entity in filtered.entities}

        self.assertEqual(entity_types["ACF Privatstiftung"], "foundation")
        self.assertEqual(entity_types["IMFARR Beteiligungs GmbH"], "company")

    def test_fast_chart_partial_does_not_guess_suspicious_name_normalization_without_strong_evidence(self):
        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="Virtus Vierzehn Beteilig GmbH"),
                sample_entity(entity_id="company-2", name="KIE Kritzendorf Immobilenentwicklung GmbH"),
            ],
            relationships=[],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=[],
                unresolved_ambiguities=[],
            ),
        )

        filtered = build_fast_chart_partial_output(result, [])

        self.assertEqual(
            sorted(entity.name for entity in filtered.entities),
            ["KIE Kritzendorf Immobilenentwicklung GmbH", "Virtus Vierzehn Beteilig GmbH"],
        )
