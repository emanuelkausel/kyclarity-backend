"""Synthetic regressions for conservative ownership and capital handling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import unittest

from domain.deduplication import deduplicate_relationships, merge_relationships
from domain.entity_utils import derive_share_capital_from_contributions
from parsers.share_capital import (
    compute_share_percentage_decisions,
    extract_shareholder_contributions_details,
)
from schemas import Entity, Relationship
from services.relationship_service import (
    _complete_evidence_reference,
    apply_share_capital_relationship_updates,
    filter_irrelevant_relationships,
    normalize_ownership_graph,
    reweight_relationship_confidence,
)


@dataclass(frozen=True)
class SyntheticSegment:
    source_file: str | None
    page: int | None
    text: str


def synthetic_relationship(**overrides) -> Relationship:
    payload = {
        "relationship_id": "rel-1",
        "from_entity_name": "Sample Owner GmbH",
        "to_entity_name": "Sample Target GmbH",
        "relationship_type": "owns",
        "ownership_percent": None,
        "ownership_basis": "direct",
        "amount": None,
        "paid_amount": None,
        "currency": None,
        "amount_kind": None,
        "source_file": "synthetic-register.txt",
        "source_document_id": "doc-synthetic-1",
        "page": 1,
        "evidence_text": "Sample Owner GmbH is a shareholder.",
        "confidence": "medium",
    }
    payload.update(overrides)
    return Relationship.model_validate(payload)


def synthetic_company(entity_id: str, name: str) -> Entity:
    return Entity(
        entity_id=entity_id,
        entity_type="company",
        name=name,
        canonical_name=name.casefold(),
        source_file="synthetic-register.txt",
        page=1,
        evidence_text=name,
        confidence="high",
    )


class OwnershipEdgeCanonicalizationTests(unittest.TestCase):
    def test_role_reclassification_rebuilds_the_complete_economic_tuple(self):
        target = synthetic_company("target-kg", "Sample Target GmbH & Co KG")
        source = synthetic_company("source", "Sample Verwaltungs GmbH")
        base_economics = {
            "from_entity_name": source.name,
            "to_entity_name": target.name,
            "ownership_percent": 75.0,
            "amount": 35000.0,
            "paid_amount": 10000.0,
            "currency": "EUR",
            "amount_kind": "subscribed_capital",
        }
        gp = synthetic_relationship(
            relationship_id="gp",
            evidence_text="Sample Verwaltungs GmbH ist Komplementärin der Sample Target GmbH & Co KG.",
            **base_economics,
        )
        lp = synthetic_relationship(
            relationship_id="lp",
            evidence_text=(
                "Kommanditistin Sample Verwaltungs GmbH; Haftsumme EUR 80,00 "
                "bei Sample Target GmbH & Co KG, FN 12345."
            ),
            **base_economics,
        )

        filtered = filter_irrelevant_relationships([gp, lp], [source, target])
        by_type = {relationship.relationship_type: relationship for relationship in filtered}

        general_partner = by_type["general_partner_of"]
        self.assertIsNone(general_partner.ownership_percent)
        self.assertEqual(general_partner.ownership_basis, "unknown")
        self.assertTrue(
            all(
                getattr(general_partner, field) is None
                for field in ("amount", "paid_amount", "currency", "amount_kind")
            )
        )

        limited_partner = by_type["limited_partner_of"]
        self.assertIsNone(limited_partner.ownership_percent)
        self.assertEqual(limited_partner.ownership_basis, "unknown")
        self.assertEqual(limited_partner.amount, 80.0)
        self.assertIsNone(limited_partner.paid_amount)
        self.assertEqual(limited_partner.currency, "EUR")
        self.assertEqual(limited_partner.amount_kind, "liability_amount")

    def test_limited_partner_without_explicit_liability_drops_capital_fields(self):
        target = synthetic_company("target-kg", "Sample Target GmbH & Co KG")
        source = synthetic_company("source", "Sample Verwaltungs GmbH")
        candidate = synthetic_relationship(
            relationship_id="lp-without-liability",
            from_entity_name=source.name,
            to_entity_name=target.name,
            ownership_percent=25.0,
            amount=35000.0,
            paid_amount=10000.0,
            currency="EUR",
            amount_kind="subscribed_capital",
            evidence_text="Sample Verwaltungs GmbH ist Kommanditistin.",
        )

        filtered = filter_irrelevant_relationships([candidate], [source, target])

        self.assertEqual(len(filtered), 1)
        limited_partner = filtered[0]
        self.assertEqual(limited_partner.relationship_type, "limited_partner_of")
        self.assertIsNone(limited_partner.ownership_percent)
        self.assertTrue(
            all(
                getattr(limited_partner, field) is None
                for field in ("amount", "paid_amount", "currency", "amount_kind")
            )
        )

    def test_shareholder_and_owns_variants_do_not_hybridize_distinct_assertions(self):
        role_edge = synthetic_relationship(
            relationship_id="role-edge",
            relationship_type="shareholder_of",
            amount=35000.0,
            currency="eur",
            amount_kind="capital_contribution",
            confidence="high",
        )
        percent_edge = synthetic_relationship(
            relationship_id="percent-edge",
            relationship_type="owns",
            ownership_percent=100.0,
            paid_amount=35000.0,
            evidence_text="Sample Owner GmbH owns 100% of Sample Target GmbH.",
        )

        deduped = deduplicate_relationships([role_edge, percent_edge])

        self.assertEqual(len(deduped), 1)
        merged = deduped[0]
        self.assertEqual(merged.relationship_type, "owns")
        self.assertEqual(merged.ownership_percent, 100.0)
        self.assertIsNone(merged.amount)
        self.assertEqual(merged.paid_amount, 35000.0)
        self.assertIsNone(merged.currency)
        self.assertIsNone(merged.amount_kind)
        self.assertIn("100%", merged.evidence_text)

    def test_complementary_fields_from_the_same_assertion_can_merge(self):
        common_assertion = {
            "source_document_id": "doc-synthetic-1",
            "source_file": "synthetic-register.txt",
            "page": 1,
            "evidence_text": (
                "Sample Owner GmbH owns 100% of Sample Target GmbH; "
                "subscribed capital EUR 35000, paid EUR 35000."
            ),
            "extraction_method": "deterministic_parser",
        }
        capital_edge = synthetic_relationship(
            relationship_id="capital-edge",
            amount=35000.0,
            currency="EUR",
            amount_kind="subscribed_capital",
            **common_assertion,
        )
        percent_edge = synthetic_relationship(
            relationship_id="percent-edge",
            ownership_percent=100.0,
            paid_amount=35000.0,
            **common_assertion,
        )

        merged = deduplicate_relationships([capital_edge, percent_edge])[0]

        self.assertEqual(merged.ownership_percent, 100.0)
        self.assertEqual(merged.amount, 35000.0)
        self.assertEqual(merged.paid_amount, 35000.0)
        self.assertEqual(merged.currency, "EUR")
        self.assertEqual(merged.amount_kind, "subscribed_capital")

    def test_exact_merge_path_also_canonicalizes_null_and_known_percent(self):
        merged = merge_relationships(
            [
                synthetic_relationship(relationship_id="role-edge", relationship_type="shareholder_of"),
                synthetic_relationship(relationship_id="percent-edge", ownership_percent=100.0),
            ]
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].relationship_type, "owns")
        self.assertEqual(merged[0].ownership_percent, 100.0)

    def test_source_bound_sole_shareholder_clause_preserves_role_beside_economics(self):
        assertion = {
            "source_document_id": "document-synthetic-1",
            "source_file": "synthetic-formation-deed.txt",
            "page": 3,
            "evidence_text": (
                "Die alleinige Gesellschafterin Morgan Example übernimmt die gesamte "
                "Stammeinlage der Gesellschaft."
            ),
            "extraction_method": "deterministic_parser",
        }
        relationship = synthetic_relationship(
            relationship_id="sole-shareholder-role",
            from_entity_name="Morgan Example",
            to_entity_name="Sample Target GmbH",
            relationship_type="shareholder_of",
            ownership_percent=100.0,
            ownership_basis="direct",
            evidence_references=[
                {
                    **assertion,
                    "provenance_type": "formation_deed_sole_holder",
                }
            ],
            **assertion,
        )

        deduped = deduplicate_relationships([relationship])
        merged = merge_relationships(deduped)

        self.assertEqual(
            {item.relationship_type for item in merged},
            {"owns", "shareholder_of"},
        )
        economic = next(item for item in merged if item.relationship_type == "owns")
        role = next(item for item in merged if item.relationship_type == "shareholder_of")
        self.assertEqual(economic.ownership_percent, 100.0)
        self.assertTrue(
            all(
                getattr(role, field) is None
                for field in ("ownership_percent", "amount", "paid_amount", "currency", "amount_kind")
            )
        )
        self.assertEqual(role.ownership_basis, "unknown")
        self.assertEqual(len(role.evidence_references), 1)
        role_reference = role.evidence_references[0]
        self.assertEqual(role_reference.provenance_type, "explicit_shareholder_role")
        for field, value in assertion.items():
            self.assertEqual(getattr(role_reference, field), value)

    def test_foreign_company_shareholder_marker_does_not_create_target_role(self):
        evidence = "Other Example GmbH: Gesellschafterin Morgan Example; 100%."
        assertion = {
            "source_document_id": "document-synthetic-1",
            "source_file": "synthetic-register.txt",
            "page": 1,
            "evidence_text": evidence,
            "extraction_method": "llm_text",
        }
        relationship = synthetic_relationship(
            relationship_id="foreign-company-marker",
            from_entity_name="Morgan Example",
            to_entity_name="Sample Target GmbH",
            relationship_type="shareholder_of",
            ownership_percent=100.0,
            evidence_references=[
                {
                    **assertion,
                    "provenance_type": "source",
                }
            ],
            **assertion,
        )

        deduped = deduplicate_relationships([relationship])

        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].relationship_type, "owns")

    def test_zero_percent_is_not_treated_as_missing(self):
        deduped = deduplicate_relationships(
            [
                synthetic_relationship(relationship_id="unknown-edge", relationship_type="shareholder_of"),
                synthetic_relationship(relationship_id="zero-edge", ownership_percent=0.0),
            ]
        )

        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].ownership_percent, 0.0)

    def test_conflicting_non_null_economic_values_remain_separate(self):
        deduped = deduplicate_relationships(
            [
                synthetic_relationship(relationship_id="amount-a", amount=35000.0, currency="EUR"),
                synthetic_relationship(relationship_id="amount-b", amount=30000.0, currency="EUR"),
            ]
        )

        self.assertEqual(len(deduped), 2)

    def test_relationships_from_different_documents_keep_their_boundary(self):
        deduped = deduplicate_relationships(
            [
                synthetic_relationship(relationship_id="doc-a", source_document_id="doc-a"),
                synthetic_relationship(relationship_id="doc-b", source_document_id="doc-b"),
            ]
        )

        self.assertEqual(len(deduped), 2)

    def test_graph_merge_keeps_sources_without_hybridizing_economics(self):
        entities = [
            synthetic_company("owner", "Sample Owner GmbH"),
            synthetic_company("target", "Sample Target GmbH"),
        ]
        edges = [
            synthetic_relationship(
                relationship_id="doc-a",
                source_document_id="doc-a",
                amount=35000.0,
                currency="EUR",
                amount_kind="subscribed_capital",
            ),
            synthetic_relationship(
                relationship_id="doc-b",
                source_document_id="doc-b",
                ownership_percent=100.0,
                paid_amount=35000.0,
                evidence_text="Sample Owner GmbH owns 100% of Sample Target GmbH.",
            ),
        ]

        normalized, notes = normalize_ownership_graph(
            entities,
            edges,
            share_capital=35000.0,
            contributions=[],
        )

        self.assertEqual(notes, [])
        self.assertEqual(len(normalized), 1)
        merged = normalized[0]
        self.assertEqual(merged.ownership_percent, 100.0)
        self.assertIsNone(merged.amount)
        self.assertEqual(merged.paid_amount, 35000.0)
        self.assertIsNone(merged.currency)
        self.assertIsNone(merged.amount_kind)
        self.assertEqual(
            {reference.source_document_id for reference in merged.evidence_references},
            {"doc-a", "doc-b"},
        )

    def test_conflicting_cross_document_percentages_fail_closed(self):
        entities = [
            synthetic_company("owner", "Sample Owner GmbH"),
            synthetic_company("target", "Sample Target GmbH"),
        ]
        edges = [
            synthetic_relationship(
                relationship_id="doc-a",
                source_document_id="doc-a",
                ownership_percent=60.0,
                evidence_text="Sample Owner GmbH owns 60% of Sample Target GmbH.",
                confidence="high",
            ),
            synthetic_relationship(
                relationship_id="doc-b",
                source_document_id="doc-b",
                ownership_percent=40.0,
                evidence_text="Sample Owner GmbH owns 40% of Sample Target GmbH.",
                confidence="high",
            ),
        ]

        normalized, notes = normalize_ownership_graph(
            entities,
            edges,
            share_capital=None,
            contributions=[],
        )

        self.assertEqual(len(normalized), 1)
        self.assertIsNone(normalized[0].ownership_percent)
        self.assertEqual(normalized[0].confidence, "low")
        self.assertEqual(
            {reference.source_document_id for reference in normalized[0].evidence_references},
            {"doc-a", "doc-b"},
        )
        self.assertTrue(any("conflicting percentages" in note for note in notes))

    def test_equal_ranked_over_one_hundred_set_fails_closed_independent_of_order(self):
        entities = [
            synthetic_company("owner-a", "Sample Owner A GmbH"),
            synthetic_company("owner-b", "Sample Owner B GmbH"),
            synthetic_company("target", "Sample Target GmbH"),
        ]
        edges = [
            synthetic_relationship(
                relationship_id="owner-a",
                from_entity_name="Sample Owner A GmbH",
                ownership_percent=60.0,
                evidence_text="Sample Owner A GmbH owns 60%.",
                confidence="high",
            ),
            synthetic_relationship(
                relationship_id="owner-b",
                from_entity_name="Sample Owner B GmbH",
                ownership_percent=60.0,
                evidence_text="Sample Owner B GmbH owns 60%.",
                confidence="high",
            ),
        ]

        normalized_forward, notes_forward = normalize_ownership_graph(
            entities,
            edges,
            share_capital=None,
            contributions=[],
        )
        normalized_reverse, notes_reverse = normalize_ownership_graph(
            entities,
            list(reversed(edges)),
            share_capital=None,
            contributions=[],
        )

        def public_state(relationships: list[Relationship]) -> list[tuple[str, float | None, str]]:
            return [
                (relationship.from_entity_name, relationship.ownership_percent, relationship.confidence)
                for relationship in relationships
                if relationship.relationship_type == "owns"
            ]

        self.assertEqual(public_state(normalized_forward), public_state(normalized_reverse))
        self.assertEqual(
            public_state(normalized_forward),
            [
                ("Sample Owner A GmbH", None, "low"),
                ("Sample Owner B GmbH", None, "low"),
            ],
        )
        self.assertEqual(notes_forward, notes_reverse)
        self.assertTrue(any("equal-ranked" in note for note in notes_forward))

    def test_explicit_percentage_never_upgrades_low_source_confidence(self):
        relationship = synthetic_relationship(
            ownership_percent=94.0,
            evidence_text="Sample Owner GmbH owns 94% of Sample Target GmbH.",
            confidence="low",
        )

        reweighted = reweight_relationship_confidence(
            relationship,
            explicit_percent=True,
        )

        self.assertEqual(reweighted.confidence, "low")


class ShareCapitalReconciliationTests(unittest.TestCase):
    def test_evidence_completion_rejects_disjoint_partial_source_identities(self):
        reference = {
            "source_document_id": "doc-a",
            "source_file": None,
            "page": None,
            "evidence_text": "Source-A evidence.",
            "extraction_method": None,
        }

        completed = _complete_evidence_reference(
            reference,
            {
                "source_document_id": None,
                "source_file": "source-b.pdf",
                "page": 9,
                "evidence_text": "Source-B evidence.",
                "extraction_method": "parser_b",
            },
        )

        self.assertEqual(completed["source_document_id"], "doc-a")
        self.assertIsNone(completed["source_file"])
        self.assertIsNone(completed["page"])
        self.assertIsNone(completed["extraction_method"])
        self.assertEqual(completed["evidence_text"], "Source-A evidence.")

        same_document = _complete_evidence_reference(
            reference,
            {
                "source_document_id": "doc-a",
                "source_file": "source-a.pdf",
                "page": 7,
                "evidence_text": "A different assertion from source A.",
                "extraction_method": "parser_a_other_fact",
            },
        )
        self.assertEqual(same_document["source_file"], "source-a.pdf")
        self.assertIsNone(same_document["page"])
        self.assertIsNone(same_document["extraction_method"])
        self.assertEqual(same_document["evidence_text"], "Source-A evidence.")

        conflicting_document_ids = _complete_evidence_reference(
            {
                "source_document_id": None,
                "source_file": "shared-name.pdf",
                "evidence_text": "Source evidence.",
            },
            {"source_document_id": "doc-a", "source_file": "shared-name.pdf"},
            {"source_document_id": "doc-b", "source_file": "shared-name.pdf"},
        )
        self.assertIsNone(conflicting_document_ids["source_document_id"])

    def test_computed_percentage_requires_and_cites_complete_capital_denominator(self):
        relationship = synthetic_relationship(
            source_document_id="doc-one",
            source_file="one.pdf",
            extraction_method="deterministic_parser",
        )
        entities = [
            synthetic_company("owner", "Sample Owner GmbH"),
            synthetic_company("target", "Sample Target GmbH"),
        ]
        contribution = {
            "name": "Sample Owner GmbH",
            "amount": 5000.0,
            "currency": "EUR",
            "source_document_id": "doc-one",
            "source_file": "one.pdf",
            "page": 2,
            "evidence_text": "Sample Owner GmbH subscribed EUR 5,000.",
            "extraction_method": "deterministic_parser",
            "source_kind": "document_explicit",
        }

        blocked = apply_share_capital_relationship_updates(
            [relationship],
            entities,
            10000.0,
            [contribution],
            capital_currency="EUR",
            require_capital_provenance=True,
        )
        self.assertIsNone(blocked[0].ownership_percent)

        updated = apply_share_capital_relationship_updates(
            [relationship],
            entities,
            10000.0,
            [contribution],
            capital_currency="EUR",
            capital_reference={
                "source_document_id": "doc-one",
                "source_file": "one.pdf",
                "page": 1,
                "evidence_text": "Stammkapital EUR 10,000.",
                "extraction_method": "deterministic_parser",
            },
            require_capital_provenance=True,
        )

        self.assertEqual(updated[0].ownership_percent, 50.0)
        denominator_refs = [
            reference
            for reference in updated[0].evidence_references
            if reference.provenance_type == "share_capital_denominator"
        ]
        self.assertEqual(len(denominator_refs), 1)
        self.assertEqual(denominator_refs[0].page, 1)

    def test_cross_document_contribution_does_not_modify_relationship(self):
        original_evidence = "Sample Owner GmbH holds an explicit 50% interest."
        relationship = synthetic_relationship(
            ownership_percent=50.0,
            source_document_id="doc-a",
            source_file=None,
            page=1,
            extraction_method="parser_a",
            evidence_text=original_evidence,
        )
        entities = [
            synthetic_company("owner", "Sample Owner GmbH"),
            synthetic_company("target", "Sample Target GmbH"),
        ]
        contributions = [
            {
                "name": "Sample Owner GmbH",
                "amount": 5000.0,
                "paid_amount": 5000.0,
                "currency": "EUR",
                "source_document_id": "doc-b",
                "source_file": "capital-register.txt",
                "page": 2,
                "extraction_method": "parser_b",
                "evidence_text": "Sample Owner GmbH subscribed and paid EUR 5,000.",
                "source_kind": "document_explicit",
            }
        ]

        updated = apply_share_capital_relationship_updates(
            [relationship],
            entities,
            10000.0,
            contributions,
            capital_currency="EUR",
        )

        self.assertEqual(len(updated), 2)
        merged = next(item for item in updated if item.source_document_id == "doc-a")
        self.assertEqual(
            (
                merged.source_document_id,
                merged.source_file,
                merged.page,
                merged.extraction_method,
                merged.evidence_text,
            ),
            ("doc-a", None, 1, "parser_a", original_evidence),
        )
        self.assertIsNone(merged.amount)
        self.assertIsNone(merged.paid_amount)
        self.assertEqual(merged.evidence_references, [])
        recovered = next(item for item in updated if item.source_document_id == "doc-b")
        self.assertEqual(recovered.amount, 5000.0)
        self.assertEqual(recovered.ownership_percent, 50.0)

    def test_same_named_holder_contributions_remain_document_scoped(self):
        relationships = [
            synthetic_relationship(
                relationship_id="doc-one-edge",
                source_document_id="doc-one",
                source_file="one.pdf",
            ),
            synthetic_relationship(
                relationship_id="doc-two-edge",
                source_document_id="doc-two",
                source_file="two.pdf",
            ),
        ]
        entities = [
            synthetic_company("owner", "Sample Owner GmbH"),
            synthetic_company("target", "Sample Target GmbH"),
        ]
        contributions = [
            {
                "name": "Sample Owner GmbH",
                "amount": 1000.0,
                "currency": "EUR",
                "source_document_id": "doc-one",
                "source_file": "one.pdf",
                "page": 1,
                "evidence_text": "Sample Owner GmbH subscribed EUR 1,000.",
                "source_kind": "document_explicit",
            },
            {
                "name": "Sample Owner GmbH",
                "amount": 2000.0,
                "currency": "EUR",
                "source_document_id": "doc-two",
                "source_file": "two.pdf",
                "page": 2,
                "evidence_text": "Sample Owner GmbH subscribed EUR 2,000.",
                "source_kind": "document_explicit",
            },
        ]

        updated = apply_share_capital_relationship_updates(
            relationships,
            entities,
            10000.0,
            contributions,
            capital_currency="EUR",
            share_capital_by_scope={
                ("document", "doc-one"): (10000.0, "EUR"),
                ("document", "doc-two"): (20000.0, "EUR"),
            },
        )

        self.assertEqual(len(updated), 2)
        by_document = {relationship.source_document_id: relationship for relationship in updated}
        self.assertEqual((by_document["doc-one"].amount, by_document["doc-one"].ownership_percent), (1000.0, 10.0))
        self.assertEqual((by_document["doc-two"].amount, by_document["doc-two"].ownership_percent), (2000.0, 10.0))
        self.assertEqual(by_document["doc-one"].source_file, "one.pdf")
        self.assertEqual(by_document["doc-two"].source_file, "two.pdf")

    def test_decimal_reconciliation_derives_equal_thirds(self):
        decisions = compute_share_percentage_decisions(
            Decimal("36000.00"),
            [
                {"name": "Sample Owner A GmbH", "amount": Decimal("12000.00"), "currency": "EUR"},
                {"name": "Sample Owner B GmbH", "amount": Decimal("12000.00"), "currency": "EUR"},
                {"name": "Sample Owner C", "amount": Decimal("12000.00"), "currency": "EUR"},
            ],
        )

        self.assertEqual({decision.percent for decision in decisions.values()}, {Decimal("33.3333")})

    def test_conflicting_duplicate_holder_amounts_fail_closed(self):
        decisions = compute_share_percentage_decisions(
            Decimal("35000.00"),
            [
                {"name": "Sample Owner GmbH", "amount": Decimal("35000.00"), "currency": "EUR"},
                {"name": "Sample Owner GmbH", "amount": Decimal("3500.00"), "currency": "EUR"},
            ],
        )

        self.assertEqual(decisions, {})

    def test_over_capitalized_contribution_set_fails_closed(self):
        decisions = compute_share_percentage_decisions(
            Decimal("35000.00"),
            [
                {"name": "Sample Owner A", "amount": Decimal("25000.00"), "currency": "EUR"},
                {"name": "Sample Owner B", "amount": Decimal("20000.00"), "currency": "EUR"},
            ],
        )

        self.assertEqual(decisions, {})

    def test_mismatched_single_line_ocr_grid_does_not_create_ten_percent(self):
        segments = [
            SyntheticSegment(
                source_file="synthetic-liechtenstein-register.txt",
                page=1,
                text=(
                    "Handelsregister-Auszug Stammkapital Stammeinlage Gesellschafter | "
                    "CHF 10000.00 | 1 CHF 1000.00 | Sample Holdings GmbH | c/o Sample Representative AG"
                ),
            )
        ]
        contributions = extract_shareholder_contributions_details(segments)

        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0].source_kind, "ocr_grid_candidate")
        decisions = compute_share_percentage_decisions(Decimal("10000.00"), contributions)
        self.assertEqual(decisions, {})

    def test_reconciled_single_line_grid_can_create_one_hundred_percent(self):
        segments = [
            SyntheticSegment(
                source_file="synthetic-liechtenstein-register.txt",
                page=1,
                text=(
                    "Handelsregister-Auszug Stammkapital Stammeinlage Gesellschafter | "
                    "CHF 10000.00 | 1 CHF 10000.00 | Sample Holdings GmbH | c/o Sample Representative AG"
                ),
            )
        ]
        contributions = extract_shareholder_contributions_details(segments)
        decisions = compute_share_percentage_decisions(Decimal("10000.00"), contributions)

        self.assertEqual(decisions["sample holdings gmbh"].percent, Decimal("100.0000"))

    def test_capital_and_contribution_currency_mismatch_fails_closed(self):
        decisions = compute_share_percentage_decisions(
            Decimal("10000.00"),
            [
                {
                    "name": "Sample Holdings GmbH",
                    "amount": Decimal("10000.00"),
                    "currency": "CHF",
                }
            ],
            capital_currency="EUR",
        )

        self.assertEqual(decisions, {})

    def test_low_trust_rows_cannot_derive_their_own_capital(self):
        capital, evidence = derive_share_capital_from_contributions(
            [
                {
                    "name": "Sample Owner A",
                    "amount": Decimal("1000.00"),
                    "currency": "EUR",
                    "source_kind": "ocr_grid_candidate",
                },
                {
                    "name": "Sample Owner B",
                    "amount": Decimal("1000.00"),
                    "currency": "EUR",
                    "source_kind": "ocr_grid_candidate",
                },
            ]
        )

        self.assertIsNone(capital)
        self.assertIsNone(evidence)

    def test_generic_equal_note_rejects_unbound_or_heterogeneous_entries(self):
        base_entry = {
            "currency": "EUR",
            "source_kind": "llm_evidence_fallback",
            "decision_trace": ["matched_generic_equal_contribution_note"],
            "evidence_text": "Shareholders have EUR 1.000 each.",
            "source_file": "synthetic-register.txt",
            "page": 1,
        }
        cases = {
            "heterogeneous_amounts": [
                {**base_entry, "name": "Sample Owner A", "amount": Decimal("1000.00")},
                {**base_entry, "name": "Sample Owner B", "amount": Decimal("2000.00")},
            ],
            "unbound_evidence": [
                {
                    **base_entry,
                    "name": "Sample Owner A",
                    "amount": Decimal("1000.00"),
                    "evidence_text": "Shareholders have EUR 1.000.",
                },
                {
                    **base_entry,
                    "name": "Sample Owner B",
                    "amount": Decimal("1000.00"),
                    "evidence_text": "Shareholders have EUR 1.000.",
                },
            ],
            "mixed_currencies": [
                {**base_entry, "name": "Sample Owner A", "amount": Decimal("1000.00")},
                {
                    **base_entry,
                    "name": "Sample Owner B",
                    "amount": Decimal("1000.00"),
                    "currency": "CHF",
                },
            ],
            "mixed_source_kinds": [
                {**base_entry, "name": "Sample Owner A", "amount": Decimal("1000.00")},
                {
                    **base_entry,
                    "name": "Sample Owner B",
                    "amount": Decimal("1000.00"),
                    "source_kind": "document_explicit",
                },
            ],
        }

        for case_name, contributions in cases.items():
            with self.subTest(case=case_name):
                capital, evidence = derive_share_capital_from_contributions(contributions)
                self.assertIsNone(capital)
                self.assertIsNone(evidence)


if __name__ == "__main__":
    unittest.main()
