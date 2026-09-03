"""Synthetic regressions for Phase-2 role endpoint and provenance rules."""

from __future__ import annotations

import unittest

from domain.deduplication import merge_semantic_entity_pair
from domain.entity_utils import ensure_address_entities
from schemas import Entity, Relationship
from services.postprocess_service import (
    _materialize_missing_relationship_entities,
    relationship_endpoint_type_preferences as response_endpoint_type_preferences,
)
from services.relationship_service import (
    apply_share_capital_relationship_updates,
    merge_ownership_relationship_pair,
    relationship_endpoint_type_preferences as graph_endpoint_type_preferences,
    validate_relationship_graph,
)


def synthetic_entity(entity_id: str, entity_type: str, name: str) -> Entity:
    return Entity.model_validate(
        {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "name": name,
            "canonical_name": name.casefold(),
            "address": name if entity_type == "address" else None,
            "source_document_id": "document_synthetic_1",
            "source_file": "synthetic-register.txt",
            "page": 1,
            "evidence_text": f"Synthetic evidence for {name}.",
            "extraction_method": "synthetic_fixture",
            "confidence": "high",
        }
    )


def synthetic_relationship(
    relationship_id: str,
    from_name: str,
    to_name: str,
    relationship_type: str,
) -> Relationship:
    evidence = f"Synthetic {relationship_type} evidence."
    return Relationship.model_validate(
        {
            "relationship_id": relationship_id,
            "from_entity_name": from_name,
            "to_entity_name": to_name,
            "relationship_type": relationship_type,
            "ownership_basis": "unknown",
            "source_document_id": "document_synthetic_1",
            "source_file": "synthetic-register.txt",
            "page": 2,
            "evidence_text": evidence,
            "extraction_method": "native_text_parser",
            "evidence_references": [
                {
                    "source_document_id": "document_synthetic_1",
                    "source_file": "synthetic-register.txt",
                    "page": 2,
                    "evidence_text": evidence,
                    "extraction_method": "native_text_parser",
                    "provenance_type": "synthetic_role_section",
                }
            ],
            "confidence": "high",
        }
    )


class RoleEndpointValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = synthetic_entity("target", "company", "Synthetic Target GmbH")
        self.actor = synthetic_entity("actor", "person", "Alex Example")
        self.auditor = synthetic_entity("auditor", "company", "Synthetic Audit GmbH")
        self.address = synthetic_entity("address", "address", "Example Street 7, 1000 Example City")

    def test_response_and_graph_layers_share_one_endpoint_contract(self):
        for relationship_type in (
            "registered_at",
            "registered_address",
            "registered_seat",
            "insolvency_administrator_of",
            "deputy_insolvency_administrator_of",
            "auditor_of",
            "authorized_representative_of",
        ):
            with self.subTest(relationship_type=relationship_type):
                self.assertEqual(
                    response_endpoint_type_preferences(relationship_type),
                    graph_endpoint_type_preferences(relationship_type),
                )

    def test_resolved_wrong_endpoint_types_are_suppressed(self):
        valid = [
            synthetic_relationship("valid-address", self.target.name, self.address.name, "registered_address"),
            synthetic_relationship("valid-seat", self.target.name, self.address.name, "registered_seat"),
            synthetic_relationship(
                "valid-administrator",
                self.actor.name,
                self.target.name,
                "insolvency_administrator_of",
            ),
            synthetic_relationship("valid-auditor", self.auditor.name, self.target.name, "auditor_of"),
        ]
        invalid = [
            synthetic_relationship("bad-address-target", self.target.name, self.actor.name, "registered_address"),
            synthetic_relationship("bad-seat-source", self.actor.name, self.address.name, "registered_seat"),
            synthetic_relationship(
                "bad-administrator-source",
                self.address.name,
                self.target.name,
                "insolvency_administrator_of",
            ),
            synthetic_relationship(
                "bad-deputy-target",
                self.actor.name,
                self.actor.name,
                "deputy_insolvency_administrator_of",
            ),
            synthetic_relationship("bad-auditor-source", self.address.name, self.target.name, "auditor_of"),
            synthetic_relationship(
                "bad-authorization-target",
                self.actor.name,
                self.actor.name,
                "authorized_representative_of",
            ),
        ]

        validated, notes = validate_relationship_graph(
            [self.target, self.actor, self.auditor, self.address],
            [*valid, *invalid],
        )

        self.assertEqual({relationship.relationship_id for relationship in validated}, {item.relationship_id for item in valid})
        self.assertEqual(len(notes), len(invalid))
        self.assertTrue(all("Suppressed" in note for note in notes))

    def test_materialized_role_and_address_entities_inherit_provenance(self):
        auditor_edge = synthetic_relationship(
            "missing-auditor",
            "Synthetic Review GmbH",
            self.target.name,
            "auditor_of",
        )
        address_edge = synthetic_relationship(
            "missing-address",
            self.target.name,
            "Sample Lane 4, 1000 Example City",
            "registered_address",
        )

        validated, validation_notes = validate_relationship_graph(
            [self.target],
            [auditor_edge, address_edge],
        )
        materialized, materialization_notes = _materialize_missing_relationship_entities(
            [self.target],
            validated,
        )

        self.assertEqual(validation_notes, [])
        self.assertEqual(materialization_notes, [])
        by_name = {entity.name: entity for entity in materialized}
        for name in ("Synthetic Review GmbH", "Sample Lane 4, 1000 Example City"):
            with self.subTest(name=name):
                entity = by_name[name]
                self.assertEqual(entity.source_document_id, "document_synthetic_1")
                self.assertEqual(entity.source_file, "synthetic-register.txt")
                self.assertEqual(entity.page, 2)
                self.assertEqual(entity.extraction_method, "native_text_parser")
                self.assertEqual(len(entity.evidence_references), 1)
                self.assertEqual(entity.evidence_references[0].source_document_id, "document_synthetic_1")
                self.assertEqual(entity.evidence_references[0].provenance_type, "synthetic_role_section")

        self.assertEqual(by_name["Synthetic Review GmbH"].entity_type, "company")
        self.assertEqual(by_name["Sample Lane 4, 1000 Example City"].entity_type, "address")


class CapitalReferenceProvenanceTests(unittest.TestCase):
    def test_capital_reference_completes_identity_without_borrowing_assertion_method(self):
        owner = synthetic_entity("owner", "company", "Synthetic Owner GmbH")
        target = synthetic_entity("target", "company", "Synthetic Target GmbH")
        ownership = synthetic_relationship("owns", owner.name, target.name, "owns")

        updated = apply_share_capital_relationship_updates(
            [ownership],
            [owner, target],
            10000.0,
            [
                {
                    "name": owner.name,
                    "amount": 10000.0,
                    "paid_amount": 5000.0,
                    "currency": "EUR",
                    "evidence_text": "Synthetic subscribed EUR 10,000; paid EUR 5,000.",
                    "source_file": ownership.source_file,
                    "page": 3,
                    "source_kind": "document_explicit",
                }
            ],
            capital_currency="EUR",
        )

        capital_reference = next(
            reference
            for reference in updated[0].evidence_references
            if reference.provenance_type == "share_capital_section"
        )
        self.assertEqual(capital_reference.source_document_id, ownership.source_document_id)
        self.assertEqual(capital_reference.source_file, ownership.source_file)
        self.assertEqual(capital_reference.page, 3)
        self.assertEqual(capital_reference.extraction_method, "deterministic_parser")
        self.assertTrue(capital_reference.evidence_text)

    def test_ownership_merge_completes_each_reference_from_its_own_document(self):
        current_payload = synthetic_relationship(
            "current",
            "Synthetic Owner GmbH",
            "Synthetic Target GmbH",
            "owns",
        ).model_dump(mode="json")
        current_payload.update(
            {
                "source_document_id": "document_a",
                "source_file": "synthetic-a.txt",
                "evidence_text": "Synthetic source A.",
                "evidence_references": [
                    {
                        "source_file": "synthetic-a.txt",
                        "page": 1,
                        "evidence_text": "Synthetic reference A.",
                        "provenance_type": "share_capital_section",
                    }
                ],
            }
        )
        candidate_payload = synthetic_relationship(
            "candidate",
            "Synthetic Owner GmbH",
            "Synthetic Target GmbH",
            "owns",
        ).model_dump(mode="json")
        candidate_payload.update(
            {
                "source_document_id": "document_b",
                "source_file": "synthetic-b.txt",
                "evidence_text": "Synthetic source B.",
                "evidence_references": [
                    {
                        "source_file": "synthetic-b.txt",
                        "page": 1,
                        "evidence_text": "Synthetic reference B.",
                        "provenance_type": "share_capital_section",
                    }
                ],
            }
        )

        merged, _repaired = merge_ownership_relationship_pair(
            Relationship.model_validate(current_payload),
            Relationship.model_validate(candidate_payload),
        )

        capital_references = {
            reference.evidence_text: reference
            for reference in merged.evidence_references
            if reference.provenance_type == "share_capital_section"
        }
        self.assertEqual(capital_references["Synthetic reference A."].source_document_id, "document_a")
        self.assertEqual(capital_references["Synthetic reference B."].source_document_id, "document_b")
        self.assertTrue(all(reference.source_file for reference in capital_references.values()))
        self.assertTrue(all(reference.page for reference in capital_references.values()))
        self.assertTrue(all(reference.extraction_method is None for reference in capital_references.values()))


class DerivedAddressProvenanceTests(unittest.TestCase):
    def test_address_entity_inherits_complete_source_provenance(self):
        source = Entity.model_validate(
            {
                "entity_id": "source-company",
                "entity_type": "company",
                "name": "Synthetic Address Holder GmbH",
                "canonical_name": "synthetic address holder gmbh",
                "address": "Sample Street 8, 1000 Example City",
                "source_document_id": "document_address_1",
                "source_file": "synthetic-address-register.txt",
                "page": 4,
                "evidence_text": "Synthetic Address Holder GmbH, Sample Street 8, 1000 Example City.",
                "extraction_method": "native_text_parser",
                "evidence_references": [
                    {
                        "source_file": "synthetic-address-register.txt",
                        "page": 4,
                        "evidence_text": "Sample Street 8, 1000 Example City",
                        "provenance_type": "registered_address_section",
                    }
                ],
                "confidence": "high",
            }
        )

        expanded = ensure_address_entities([source])

        address = next(entity for entity in expanded if entity.entity_type == "address")
        self.assertEqual(address.source_document_id, source.source_document_id)
        self.assertEqual(address.source_file, source.source_file)
        self.assertEqual(address.page, source.page)
        self.assertEqual(address.extraction_method, source.extraction_method)
        self.assertEqual(len(address.evidence_references), 1)
        reference = address.evidence_references[0]
        self.assertEqual(reference.source_document_id, source.source_document_id)
        self.assertEqual(reference.source_file, source.source_file)
        self.assertEqual(reference.page, source.page)
        self.assertEqual(reference.extraction_method, source.extraction_method)
        self.assertTrue(reference.evidence_text)
        self.assertEqual(reference.provenance_type, "registered_address_section")

    def test_address_entity_filters_foreign_and_non_address_references(self):
        address_text = "Safe Lane 9, 1000 Example City"
        source = Entity.model_validate(
            {
                "entity_id": "source-company",
                "entity_type": "company",
                "name": "Synthetic Address Holder GmbH",
                "canonical_name": "synthetic address holder gmbh",
                "address": address_text,
                "source_document_id": "document_a",
                "source_file": "document-a.txt",
                "page": 2,
                "evidence_text": f"Company evidence from document A: {address_text}.",
                "extraction_method": "native_text_parser",
                "evidence_references": [
                    {
                        "source_document_id": "document_b",
                        "source_file": "document-b.txt",
                        "page": 7,
                        "evidence_text": None,
                        "provenance_type": "source",
                    },
                    {
                        "source_document_id": "document_b",
                        "source_file": "document-b.txt",
                        "page": 7,
                        "evidence_text": f"Foreign address evidence: {address_text}.",
                        "provenance_type": "registered_address_section",
                    },
                    {
                        "source_document_id": "document_a",
                        "source_file": "document-a.txt",
                        "page": 2,
                        "evidence_text": "Synthetic Owner holds 100 percent of the company.",
                        "provenance_type": "ownership_section",
                    },
                ],
                "confidence": "high",
            }
        )

        address = next(
            entity
            for entity in ensure_address_entities([source])
            if entity.entity_type == "address"
        )

        self.assertEqual(len(address.evidence_references), 1)
        reference = address.evidence_references[0]
        self.assertEqual(reference.source_document_id, "document_a")
        self.assertEqual(reference.source_file, "document-a.txt")
        self.assertEqual(reference.page, 2)
        self.assertEqual(reference.extraction_method, "native_text_parser")
        self.assertEqual(reference.evidence_text, address_text)
        self.assertEqual(reference.provenance_type, "derived_address")

    def test_merged_address_uses_the_address_source_tuple_not_preferred_name_source(self):
        address_text = "Safe Lane 9, 1000 Example City"
        preferred = Entity.model_validate(
            {
                "entity_id": "preferred-company",
                "entity_type": "company",
                "name": "Atomic Address GmbH",
                "canonical_name": "atomic address gmbh",
                "jurisdiction": "AT",
                "registration_number": "FN 123456 a",
                "source_document_id": "document_a",
                "source_file": "document-a.txt",
                "page": 1,
                "evidence_text": (
                    "Stronger company-name and registration evidence from document A "
                    "that intentionally outranks the separate address assertion."
                ),
                "extraction_method": "parser_a",
                "confidence": "high",
            }
        )
        address_source = Entity.model_validate(
            {
                "entity_id": "address-company",
                "entity_type": "company",
                "name": "Atomic Address GmbH",
                "canonical_name": "atomic address gmbh",
                "jurisdiction": "AT",
                "registration_number": "FN 123456 a",
                "registered_address": address_text,
                "source_document_id": "document_b",
                "source_file": "document-b.txt",
                "page": 7,
                "evidence_text": f"Registered address: {address_text}.",
                "extraction_method": "parser_b",
                "evidence_references": [
                    {
                        "source_document_id": "document_b",
                        "source_file": "document-b.txt",
                        "page": 7,
                        "evidence_text": f"Registered address: {address_text}.",
                        "extraction_method": "parser_b",
                        "provenance_type": "registered_address_section",
                    }
                ],
                "confidence": "medium",
            }
        )

        merged = merge_semantic_entity_pair(preferred, address_source)
        address = next(
            entity
            for entity in ensure_address_entities([merged])
            if entity.entity_type == "address"
        )

        # The selected address and the compatibility provenance tuple are one
        # assertion; the stronger name-only source remains in references.
        self.assertEqual(merged.source_document_id, "document_b")
        self.assertEqual(address.source_document_id, "document_b")
        self.assertEqual(address.source_file, "document-b.txt")
        self.assertEqual(address.page, 7)
        self.assertEqual(address.extraction_method, "parser_b")
        self.assertTrue(address.evidence_references)
        self.assertTrue(
            all(reference.source_document_id == "document_b" for reference in address.evidence_references)
        )


if __name__ == "__main__":
    unittest.main()
