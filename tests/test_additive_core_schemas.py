"""Focused compatibility tests for additive provenance and corporate schemas."""

from __future__ import annotations

import copy
import unittest

from pydantic import ValidationError

from api.response_schemas import (
    CorporateExtractionResultContract,
    ExtractionResultContract,
    JobStatusResponse,
)
from config.runtime import DocumentChunk, DocumentSegment, FileIngestionPlan, VisualDocumentPage
from domain.deduplication import merge_entities
from schemas import (
    ENTITY_TYPES,
    RELATIONSHIP_TYPES,
    CompanyStatusDetails,
    Entity,
    EvidenceReference,
    Relationship,
)
from services.registry.schemas import ExtractedCompanyData, RegistryCheckRequest
from services.extraction_service import build_json_schema


def _complete_public_provenance(
    *,
    document_id: str = "document-1",
    evidence_text: str = "Synthetic source assertion",
) -> dict:
    return {
        "source_document_id": document_id,
        "source_file": "synthetic.txt",
        "page": 1,
        "evidence_text": evidence_text,
        "extraction_method": "deterministic_parser",
    }


def _public_entity(
    *,
    entity_id: str = "company-1",
    name: str = "Synthetic GmbH",
) -> dict:
    provenance = _complete_public_provenance(evidence_text=f"{name} source assertion")
    return {
        "id": entity_id,
        "type": "company",
        "name": name,
        **provenance,
        "evidence_references": [dict(provenance)],
    }


class AdditiveCoreSchemaTests(unittest.TestCase):
    def test_single_target_contract_binds_scope_candidate_graph_and_ubo_identity(self):
        base = {
            "entities": [
                {
                    "id": "document-1::company-1",
                    "type": "company",
                    "name": "Synthetic GmbH",
                    "registration_number": "FN 111111 a",
                }
            ],
            "relationships": [],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "document-1::company-1",
                    "source_document_ids": ["document-1"],
                    "entities": [
                        {
                            "id": "company-1",
                            "type": "company",
                            "name": "Synthetic GmbH",
                            "registration_number": "FN 111111 a",
                        }
                    ],
                    "relationships": [],
                    "graph": {"target_entity_id": "company-1"},
                    "ubo_analysis": {
                        "target_entity": "Synthetic GmbH",
                        "target_entity_id": "company-1",
                    },
                }
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["document-1::company-1"],
                }
            ],
            "dossier": {
                "source_document_ids": ["document-1"],
                "target_entity_ids": ["company-1"],
                "target_scope_ids": ["document-1::company-1"],
                "target_count": 1,
                "entity_count": 1,
                "relationship_count": 0,
            },
            "graph": {
                "target_entity_id": "company-1",
                "target_candidates": [
                    {
                        "entity_id": "document-1::company-1",
                        "target_entity_id": "company-1",
                        "target_scope_id": "document-1::company-1",
                        "source_document_ids": ["document-1"],
                        "name": "Synthetic GmbH",
                        "registration_number": "FN 111111 a",
                    }
                ],
            },
            "ubo_analysis": {
                "target_entity": "Synthetic GmbH",
                "target_entity_id": "company-1",
            },
        }
        CorporateExtractionResultContract.model_validate(base)

        mutations = {
            "dossier register identity": lambda value: value["entities"][0].update(
                registration_number="FN 222222 b"
            ),
            "candidate register identity": lambda value: value["graph"]["target_candidates"][0].update(
                registration_number="FN 222222 b"
            ),
            "global graph target": lambda value: value["graph"].update(
                target_entity_id="bogus"
            ),
            "global UBO basis": lambda value: value["ubo_analysis"].update(
                target_entity="Bogus GmbH"
            ),
        }
        for name, mutate in mutations.items():
            invalid = copy.deepcopy(base)
            mutate(invalid)
            with self.subTest(name=name), self.assertRaises(ValidationError):
                CorporateExtractionResultContract.model_validate(invalid)

        both_wrong = copy.deepcopy(base)
        both_wrong["targets"][0]["ubo_analysis"]["target_entity"] = "Bogus GmbH"
        both_wrong["ubo_analysis"]["target_entity"] = "Bogus GmbH"
        with self.assertRaisesRegex(ValidationError, "referenced entity or alias"):
            CorporateExtractionResultContract.model_validate(both_wrong)

    def test_root_ubo_uses_only_the_matching_target_scope_and_its_aliases(self):
        dossier_entity = _public_entity(entity_id="document-1::company-1")
        target_entity = _public_entity()
        corporate = {
            "entities": [dossier_entity],
            "relationships": [],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "document-1::company-1",
                    "source_document_ids": ["document-1"],
                    "aliases": [
                        {
                            "name": "Synthetic Former Name GmbH",
                            "source_document_id": "document-1",
                        }
                    ],
                    "entities": [target_entity],
                    "relationships": [],
                    "graph": {"target_entity_id": "company-1"},
                    "ubo_analysis": {
                        "target_entity_id": "company-1",
                        "target_entity": "Synthetic Former Name GmbH",
                    },
                }
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["document-1::company-1"],
                }
            ],
            "dossier": {
                "source_document_ids": ["document-1"],
                "target_entity_ids": ["company-1"],
                "target_scope_ids": ["document-1::company-1"],
                "target_count": 1,
                "entity_count": 1,
                "relationship_count": 0,
            },
            "graph": {
                "target_entity_id": "company-1",
                "target_candidates": [
                    {
                        "entity_id": "document-1::company-1",
                        "target_entity_id": "company-1",
                        "target_scope_id": "document-1::company-1",
                        "source_document_ids": ["document-1"],
                        "name": "Synthetic GmbH",
                    }
                ],
            },
            "ubo_analysis": {
                "target_entity_id": "company-1",
                "target_entity": "Synthetic Former Name GmbH",
            },
        }
        payload = {
            "document_result_type": "corporate",
            "corporate_result": corporate,
            "entities": copy.deepcopy(corporate["entities"]),
            "graph": copy.deepcopy(corporate["graph"]),
            "ubo_analysis": copy.deepcopy(corporate["ubo_analysis"]),
        }

        ExtractionResultContract.model_validate(payload)

        invalid = copy.deepcopy(payload)
        invalid["ubo_analysis"]["target_entity"] = "Different Synthetic GmbH"
        with self.assertRaises(ValidationError):
            ExtractionResultContract.model_validate(invalid)

    def test_job_contract_rejects_contradictory_states(self):
        base = {
            "job_id": "job-1",
            "request_id": "request-1",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "files": ["synthetic.txt"],
            "retry_count": 0,
        }
        result = {
            "document_result_type": "identity",
            "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
        }
        for payload, expected_error in (
            ({**base, "status": "completed"}, "completed jobs require"),
            ({**base, "status": "processing", "result": result}, "active jobs cannot"),
            ({**base, "status": "failed"}, "failed jobs require"),
        ):
            with self.subTest(status=payload["status"]), self.assertRaisesRegex(
                ValidationError, expected_error
            ):
                JobStatusResponse.model_validate(payload)

    def test_corporate_contract_rejects_dangling_target_and_wrong_count(self):
        with self.assertRaises(ValidationError):
            CorporateExtractionResultContract.model_validate(
                {
                    "targets": [
                        {
                            "target_entity_id": "missing-entity",
                            "target_scope_id": "document-1::missing-entity",
                            "source_document_ids": ["document-1"],
                            "entities": [],
                            "graph": {"target_entity_id": "missing-entity"},
                        }
                    ],
                    "documents": [{"source_document_id": "document-1"}],
                    "dossier": {
                        "source_document_ids": ["document-1"],
                        "target_entity_ids": ["missing-entity"],
                        "target_scope_ids": ["document-1::missing-entity"],
                        "target_count": 2,
                    },
                }
            )

    def test_corporate_contract_rejects_global_conclusion_for_multiple_targets(self):
        targets = []
        documents = []
        for index in (1, 2):
            document_id = f"document-{index}"
            entity_id = f"company-{index}"
            scope_id = f"{document_id}::{entity_id}"
            documents.append(
                {
                    "source_document_id": document_id,
                    "target_entity_ids": [entity_id],
                    "target_scope_ids": [scope_id],
                }
            )
            targets.append(
                {
                    "target_entity_id": entity_id,
                    "target_scope_id": scope_id,
                    "source_document_ids": [document_id],
                    "entities": [{"id": entity_id}],
                    "graph": {"target_entity_id": entity_id},
                }
            )

        with self.assertRaises(ValidationError):
            CorporateExtractionResultContract.model_validate(
                {
                    "targets": targets,
                    "documents": documents,
                    "dossier": {
                        "source_document_ids": ["document-1", "document-2"],
                        "target_entity_ids": ["company-1", "company-2"],
                        "target_scope_ids": [
                            "document-1::company-1",
                            "document-2::company-2",
                        ],
                        "target_count": 2,
                    },
                    "graph": {"target_entity_id": "company-1"},
                    "ubo_analysis": {"target_entity": "Synthetic Company", "ubo_list": []},
                }
            )

    def test_extraction_contract_rejects_root_conclusions_that_disagree_with_nested_dossier(self):
        nested = {
            "entities": [
                {"id": "document-1::company-1", "name": "First Synthetic GmbH"},
                {"id": "document-2::company-2", "name": "Second Synthetic GmbH"},
            ],
            "relationships": [],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "document-1::company-1",
                    "source_document_ids": ["document-1"],
                    "entities": [{"id": "company-1", "name": "First Synthetic GmbH"}],
                    "graph": {"target_entity_id": "company-1"},
                },
                {
                    "target_entity_id": "company-2",
                    "target_scope_id": "document-2::company-2",
                    "source_document_ids": ["document-2"],
                    "entities": [{"id": "company-2", "name": "Second Synthetic GmbH"}],
                    "graph": {"target_entity_id": "company-2"},
                },
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["document-1::company-1"],
                },
                {
                    "source_document_id": "document-2",
                    "target_entity_ids": ["company-2"],
                    "target_scope_ids": ["document-2::company-2"],
                },
            ],
            "dossier": {
                "source_document_ids": ["document-1", "document-2"],
                "target_entity_ids": ["company-1", "company-2"],
                "target_scope_ids": ["document-1::company-1", "document-2::company-2"],
                "target_count": 2,
                "entity_count": 2,
                "relationship_count": 0,
            },
            "graph": {
                "target_entity_id": None,
                "target_candidates": [
                    {
                        "entity_id": "document-1::company-1",
                        "target_entity_id": "company-1",
                        "target_scope_id": "document-1::company-1",
                        "source_document_ids": ["document-1"],
                        "name": "First Synthetic GmbH",
                    },
                    {
                        "entity_id": "document-2::company-2",
                        "target_entity_id": "company-2",
                        "target_scope_id": "document-2::company-2",
                        "source_document_ids": ["document-2"],
                        "name": "Second Synthetic GmbH",
                    },
                ],
            },
            "ubo_analysis": {
                "target_entity": None,
                "target_entity_id": None,
                "ubo_list": [],
                "ownership_ubos": [],
                "foundation_ubos": [],
                "control_ubos": [],
                "fallback_ubos": [],
                "chains": [],
            },
        }
        for result_type, expected_error in (
            ("corporate", "root graph"),
            ("mixed", "global target"),
        ):
            with self.subTest(result_type=result_type), self.assertRaisesRegex(
                ValidationError, expected_error
            ):
                ExtractionResultContract.model_validate(
                    {
                        "document_result_type": result_type,
                        "corporate_result": nested,
                        **(
                            {"identity_result": {"holders": [{"name": "Synthetic Holder"}]}}
                            if result_type == "mixed"
                            else {}
                        ),
                        "graph": {"target_entity_id": "company-1"},
                        "ubo_analysis": {
                            "target_entity": "First Synthetic GmbH",
                            "ownership_ubos": [{"person_name": "Invented Owner"}],
                        },
                    }
                )

    def test_multi_target_contract_rejects_every_global_ubo_conclusion_list(self):
        base = {
            "entities": [],
            "relationships": [],
            "targets": [],
            "documents": [{"source_document_id": "document-1"}],
            "dossier": {
                "source_document_ids": ["document-1"],
                "target_entity_ids": [],
                "target_scope_ids": [],
                "unresolved_source_document_ids": ["document-1"],
                "target_count": 0,
                "entity_count": 0,
                "relationship_count": 0,
            },
            "graph": {"target_entity_id": None},
        }
        for field in (
            "ubo_list",
            "ownership_ubos",
            "foundation_ubos",
            "control_ubos",
            "fallback_ubos",
            "chains",
        ):
            with self.subTest(field=field), self.assertRaisesRegex(
                ValidationError, "global UBO conclusion"
            ):
                CorporateExtractionResultContract.model_validate(
                    {**base, "ubo_analysis": {field: [{"synthetic": True}]}}
                )

        with self.assertRaisesRegex(ValidationError, "global UBO conclusion"):
            ExtractionResultContract.model_validate(
                {
                    "document_result_type": "mixed",
                    "corporate_result": {
                        **base,
                        "ubo_analysis": {"control_ubos": [{"person_name": "Invented Controller"}]},
                    },
                    "identity_result": {"holders": []},
                }
            )

    def test_corporate_contract_rejects_dangling_target_relationship_endpoint(self):
        with self.assertRaisesRegex(ValidationError, "from_entity_id"):
            CorporateExtractionResultContract.model_validate(
                {
                    "entities": [{"id": "company-1"}],
                    "relationships": [],
                    "targets": [
                        {
                            "target_entity_id": "company-1",
                            "target_scope_id": "company-1",
                            "source_document_ids": ["document-1"],
                            "entities": [{"id": "company-1"}],
                            "relationships": [
                                {
                                    "from_entity_id": "missing-owner",
                                    "to_entity_id": "company-1",
                                }
                            ],
                            "graph": {"target_entity_id": "company-1"},
                        }
                    ],
                    "documents": [
                        {
                            "source_document_id": "document-1",
                            "target_entity_ids": ["company-1"],
                            "target_scope_ids": ["company-1"],
                        }
                    ],
                    "dossier": {
                        "source_document_ids": ["document-1"],
                        "target_entity_ids": ["company-1"],
                        "target_scope_ids": ["company-1"],
                        "target_count": 1,
                        "entity_count": 1,
                        "relationship_count": 0,
                    },
                }
            )

    def test_corporate_contract_rejects_dangling_dossier_relationship_endpoint(self):
        with self.assertRaisesRegex(ValidationError, "dossier relationship from_entity_id"):
            CorporateExtractionResultContract.model_validate(
                {
                    "entities": [{"id": "document-1::company-1"}],
                    "relationships": [
                        {
                            "id": "document-1::relationship-1",
                            "from_entity_id": "missing-owner",
                            "to_entity_id": "document-1::company-1",
                        }
                    ],
                    "targets": [
                        {
                            "target_entity_id": "company-1",
                            "target_scope_id": "document-1::company-1",
                            "source_document_ids": ["document-1"],
                            "entities": [{"id": "company-1"}],
                            "relationships": [],
                            "graph": {"target_entity_id": "company-1"},
                        }
                    ],
                    "documents": [
                        {
                            "source_document_id": "document-1",
                            "target_entity_ids": ["company-1"],
                            "target_scope_ids": ["document-1::company-1"],
                        }
                    ],
                    "dossier": {
                        "source_document_ids": ["document-1"],
                        "target_entity_ids": ["company-1"],
                        "target_scope_ids": ["document-1::company-1"],
                        "target_count": 1,
                        "entity_count": 1,
                        "relationship_count": 1,
                    },
                }
            )

    def test_resolved_endpoints_target_ubo_and_document_provenance_fail_closed(self):
        base = {
            "entities": [
                {"id": "document-1::owner-1", "name": "Synthetic Owner"},
                {"id": "document-1::company-1", "name": "Synthetic GmbH"},
            ],
            "relationships": [
                {
                    "id": "document-1::relationship-1",
                    "from_entity_id": "document-1::owner-1",
                    "to_entity_id": "document-1::company-1",
                    "resolution_status": "resolved",
                }
            ],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "document-1::company-1",
                    "source_document_ids": ["document-1"],
                    "entities": [
                        {"id": "owner-1", "name": "Synthetic Owner"},
                        {"id": "company-1", "name": "Synthetic GmbH"},
                    ],
                    "relationships": [
                        {
                            "id": "relationship-1",
                            "from_entity_id": "owner-1",
                            "to_entity_id": "company-1",
                            "resolution_status": "resolved",
                        }
                    ],
                    "graph": {"target_entity_id": "company-1"},
                }
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["document-1::company-1"],
                }
            ],
            "dossier": {
                "source_document_ids": ["document-1"],
                "target_entity_ids": ["company-1"],
                "target_scope_ids": ["document-1::company-1"],
                "target_count": 1,
                "entity_count": 2,
                "relationship_count": 1,
            },
        }

        for relationship_container, expected_error in (
            ("relationships", "resolved dossier relationships"),
            ("target", "resolved target relationships"),
        ):
            for endpoint_field in ("from_entity_id", "to_entity_id"):
                with self.subTest(
                    relationship_container=relationship_container,
                    endpoint_field=endpoint_field,
                ), self.assertRaisesRegex(ValidationError, expected_error):
                    invalid = copy.deepcopy(base)
                    if relationship_container == "relationships":
                        relationship = invalid["relationships"][0]
                    else:
                        relationship = invalid["targets"][0]["relationships"][0]
                    relationship[endpoint_field] = None
                    CorporateExtractionResultContract.model_validate(invalid)

        missing_ubo_target = copy.deepcopy(base)
        missing_ubo_target["targets"][0]["ubo_analysis"] = {
            "target_entity": "Synthetic GmbH",
            "ownership_ubos": [{"person_name": "Synthetic Owner"}],
        }
        with self.assertRaisesRegex(ValidationError, "UBO conclusions require target_entity_id"):
            CorporateExtractionResultContract.model_validate(missing_ubo_target)

        wrong_ubo_target = copy.deepcopy(missing_ubo_target)
        wrong_ubo_target["targets"][0]["ubo_analysis"]["target_entity_id"] = "owner-1"
        with self.assertRaisesRegex(ValidationError, "declared target_entity_id"):
            CorporateExtractionResultContract.model_validate(wrong_ubo_target)

        valid = copy.deepcopy(missing_ubo_target)
        valid["targets"][0]["ubo_analysis"]["target_entity_id"] = "company-1"
        CorporateExtractionResultContract.model_validate(valid)

        provenance_base = copy.deepcopy(base)
        provenance_base["entities"][0]["source_document_id"] = "document-1"
        provenance_base["entities"][0]["status_details"] = {
            "events": [{"source_document_id": "document-1"}]
        }
        provenance_base["relationships"][0]["evidence_references"] = [
            _complete_public_provenance()
        ]
        provenance_base["targets"][0]["entities"][0]["evidence_references"] = [
            _complete_public_provenance()
        ]
        provenance_base["targets"][0]["entities"][0]["status_details"] = {
            "events": [{"source_document_id": "document-1"}]
        }
        provenance_base["targets"][0]["aliases"] = [
            {"name": "Synthetic GmbH", "source_document_id": "document-1"}
        ]
        provenance_base["targets"][0]["relationships"][0][
            "source_document_id"
        ] = "document-1"
        CorporateExtractionResultContract.model_validate(provenance_base)

        provenance_mutations = {
            "dossier entity source": lambda payload: payload["entities"][0].update(
                source_document_id="foreign-document"
            ),
            "dossier relationship evidence": lambda payload: payload["relationships"][0][
                "evidence_references"
            ][0].update(source_document_id="foreign-document"),
            "target entity evidence": lambda payload: payload["targets"][0]["entities"][0][
                "evidence_references"
            ][0].update(source_document_id="foreign-document"),
            "target relationship source": lambda payload: payload["targets"][0][
                "relationships"
            ][0].update(source_document_id="foreign-document"),
            "dossier status event source": lambda payload: payload["entities"][0][
                "status_details"
            ]["events"][0].update(source_document_id="foreign-document"),
            "target status event source": lambda payload: payload["targets"][0]["entities"][0][
                "status_details"
            ]["events"][0].update(source_document_id="foreign-document"),
            "target alias source": lambda payload: payload["targets"][0]["aliases"][0].update(
                source_document_id="foreign-document"
            ),
        }
        for label, mutate in provenance_mutations.items():
            with self.subTest(label=label), self.assertRaisesRegex(
                ValidationError, "source_document_id"
            ):
                invalid = copy.deepcopy(provenance_base)
                mutate(invalid)
                CorporateExtractionResultContract.model_validate(invalid)

        idless_dossier_entity = copy.deepcopy(base)
        idless_dossier_entity["entities"][0].pop("id")
        with self.assertRaisesRegex(ValidationError, "require non-null id"):
            CorporateExtractionResultContract.model_validate(idless_dossier_entity)

    def test_corporate_contract_rejects_nonreciprocal_scope_references(self):
        base = {
            "entities": [{"id": "document-1::company-1", "name": "Synthetic GmbH"}],
            "relationships": [],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "document-1::company-1",
                    "source_document_ids": ["document-1"],
                    "entities": [{"id": "company-1", "name": "Synthetic GmbH"}],
                    "relationships": [],
                    "graph": {"target_entity_id": "company-1"},
                }
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["document-1::company-1"],
                }
            ],
            "dossier": {
                "source_document_ids": ["document-1"],
                "target_entity_ids": ["company-1"],
                "target_scope_ids": ["document-1::company-1"],
                "target_count": 1,
                "entity_count": 1,
                "relationship_count": 0,
            },
            "graph": {
                "target_entity_id": "company-1",
                "target_candidates": [
                    {
                        "entity_id": "document-1::company-1",
                        "target_entity_id": "company-1",
                        "target_scope_id": "document-1::company-1",
                        "source_document_ids": ["document-1"],
                        "name": "Synthetic GmbH",
                    }
                ],
            },
            "ubo_analysis": {"target_entity": "Synthetic GmbH", "ubo_list": []},
        }

        mutations = {
            "candidate entity": lambda payload: payload["graph"]["target_candidates"][0].update(
                entity_id="missing"
            ),
            "candidate identity": lambda payload: payload["graph"]["target_candidates"][0].update(
                name="Different GmbH"
            ),
            "document scope": lambda payload: payload["documents"][0].update(
                target_scope_ids=["missing-scope"]
            ),
            "resolved and unresolved": lambda payload: payload["dossier"].update(
                unresolved_source_document_ids=["document-1"]
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), self.assertRaises(ValidationError):
                invalid = copy.deepcopy(base)
                mutate(invalid)
                CorporateExtractionResultContract.model_validate(invalid)

    def test_multi_target_candidates_require_complete_reciprocal_references(self):
        base = {
            "entities": [
                {"id": "document-1::company-1", "name": "First Synthetic GmbH"},
                {"id": "document-2::company-2", "name": "Second Synthetic GmbH"},
            ],
            "relationships": [],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "document-1::company-1",
                    "source_document_ids": ["document-1"],
                    "entities": [{"id": "company-1", "name": "First Synthetic GmbH"}],
                    "graph": {"target_entity_id": "company-1"},
                },
                {
                    "target_entity_id": "company-2",
                    "target_scope_id": "document-2::company-2",
                    "source_document_ids": ["document-2"],
                    "entities": [{"id": "company-2", "name": "Second Synthetic GmbH"}],
                    "graph": {"target_entity_id": "company-2"},
                },
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["document-1::company-1"],
                },
                {
                    "source_document_id": "document-2",
                    "target_entity_ids": ["company-2"],
                    "target_scope_ids": ["document-2::company-2"],
                },
            ],
            "dossier": {
                "source_document_ids": ["document-1", "document-2"],
                "target_entity_ids": ["company-1", "company-2"],
                "target_scope_ids": ["document-1::company-1", "document-2::company-2"],
                "target_count": 2,
                "entity_count": 2,
                "relationship_count": 0,
            },
            "graph": {
                "target_entity_id": None,
                "target_candidates": [
                    {
                        "entity_id": "document-1::company-1",
                        "target_entity_id": "company-1",
                        "target_scope_id": "document-1::company-1",
                        "source_document_ids": ["document-1"],
                        "name": "First Synthetic GmbH",
                    },
                    {
                        "entity_id": "document-2::company-2",
                        "target_entity_id": "company-2",
                        "target_scope_id": "document-2::company-2",
                        "source_document_ids": ["document-2"],
                        "name": "Second Synthetic GmbH",
                    },
                ],
            },
            "ubo_analysis": {"target_entity": None, "target_entity_id": None, "ubo_list": []},
        }

        mutations = {
            "missing candidate target id": lambda payload: payload["graph"]["target_candidates"][0].pop(
                "target_entity_id"
            ),
            "missing candidate scope": lambda payload: payload["graph"]["target_candidates"][0].pop(
                "target_scope_id"
            ),
            "missing candidate sources": lambda payload: payload["graph"]["target_candidates"][0].pop(
                "source_document_ids"
            ),
            "wrong candidate scope entity": lambda payload: payload["graph"]["target_candidates"][0].update(
                entity_id="document-2::company-2"
            ),
            "missing candidate": lambda payload: payload["graph"].update(
                target_candidates=payload["graph"]["target_candidates"][:1]
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), self.assertRaises(ValidationError):
                invalid = copy.deepcopy(base)
                mutate(invalid)
                CorporateExtractionResultContract.model_validate(invalid)

        CorporateExtractionResultContract.model_validate(base)

    def test_targets_or_documents_without_dossier_fail_closed(self):
        target = {
            "target_entity_id": "company-1",
            "target_scope_id": "document-1::company-1",
            "source_document_ids": ["document-1"],
            "entities": [{"id": "company-1"}],
            "graph": {"target_entity_id": "company-1"},
        }
        document = {
            "source_document_id": "document-1",
            "target_entity_ids": ["company-1"],
            "target_scope_ids": ["document-1::company-1"],
        }
        for payload in ({"targets": [target]}, {"documents": [document]}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValidationError, "dossier"):
                CorporateExtractionResultContract.model_validate(payload)

    def test_corporate_contract_rejects_incorrect_dossier_union_counts(self):
        base_payload = {
            "entities": [{"id": "company-1"}],
            "relationships": [{"id": "document-1::relationship-1"}],
            "targets": [
                {
                    "target_entity_id": "company-1",
                    "target_scope_id": "company-1",
                    "source_document_ids": ["document-1"],
                    "entities": [{"id": "company-1"}],
                    "relationships": [],
                    "graph": {"target_entity_id": "company-1"},
                }
            ],
            "documents": [
                {
                    "source_document_id": "document-1",
                    "target_entity_ids": ["company-1"],
                    "target_scope_ids": ["company-1"],
                }
            ],
            "dossier": {
                "source_document_ids": ["document-1"],
                "target_entity_ids": ["company-1"],
                "target_scope_ids": ["company-1"],
                "target_count": 1,
                "entity_count": 1,
                "relationship_count": 1,
            },
        }

        for field in ("entity_count", "relationship_count"):
            with self.subTest(field=field), self.assertRaisesRegex(ValidationError, field):
                invalid_payload = {
                    **base_payload,
                    "dossier": {**base_payload["dossier"], field: 99},
                }
                CorporateExtractionResultContract.model_validate(invalid_payload)

    def test_extraction_contract_requires_corporate_variant_payload(self):
        with self.assertRaises(ValidationError):
            ExtractionResultContract.model_validate({"document_result_type": "corporate"})

    def test_extraction_contract_requires_real_variant_components(self):
        for result_type in ("identity", "other"):
            with self.subTest(result_type=result_type), self.assertRaisesRegex(
                ValidationError, f"{result_type}_result"
            ):
                ExtractionResultContract.model_validate(
                    {"document_result_type": result_type}
                )

        for one_component in (
            {"identity_result": {"holders": [{"name": "Synthetic Holder"}]}},
            {"other_result": {"entities": [{"name": "Synthetic Fact"}]}},
            {
                "identity_result": {"holders": []},
                "other_result": {"entities": []},
            },
        ):
            with self.subTest(one_component=one_component), self.assertRaisesRegex(
                ValidationError, "at least two actual components"
            ):
                ExtractionResultContract.model_validate(
                    {"document_result_type": "mixed", **one_component}
                )

        validated = ExtractionResultContract.model_validate(
            {
                "document_result_type": "mixed",
                "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                "other_result": {"entities": [_public_entity(name="Synthetic Fact GmbH")]},
            }
        )
        self.assertEqual(validated.document_result_type, "mixed")
        schema_properties = ExtractionResultContract.model_json_schema()["properties"]
        self.assertIn("identity_result", schema_properties)
        self.assertIn("other_result", schema_properties)

        identity_with_empty_other = ExtractionResultContract.model_validate(
            {
                "document_result_type": "identity",
                "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                "other_result": {},
            }
        )
        self.assertEqual(identity_with_empty_other.document_result_type, "identity")

        with self.assertRaisesRegex(ValidationError, "substantive corporate"):
            ExtractionResultContract.model_validate(
                {
                    "document_result_type": "identity",
                    "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                    "corporate_result": {"entities": [_public_entity()]},
                }
            )

        partial_envelope = {
            "partial": True,
            "processing_errors": [
                {
                    "code": "processing_error",
                    "stage": "entity_extraction",
                    "type": "content_insufficiency",
                    "failure_category": "content_failure",
                    "source_document_id": "document-2",
                    "retryable": False,
                }
            ],
            "routing": {
                "pipelines_executed": ["identity", "other"],
                "pages_by_class": {"corporate": 0, "identity": 1, "other": 1},
            },
        }
        for invalid_partial in (
            {
                "document_result_type": "mixed",
                "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                **partial_envelope,
            },
            {"document_result_type": "mixed", **partial_envelope},
        ):
            with self.subTest(invalid_partial=invalid_partial), self.assertRaisesRegex(
                ValidationError, "at least two actual components"
            ):
                ExtractionResultContract.model_validate(invalid_partial)

        one_class_partial = copy.deepcopy(partial_envelope)
        one_class_partial["routing"] = {
            "pipelines_executed": ["identity"],
            "pages_by_class": {"corporate": 0, "identity": 1, "other": 0},
        }
        with self.assertRaisesRegex(ValidationError, "at least two actual components"):
            ExtractionResultContract.model_validate(
                {
                    "document_result_type": "mixed",
                    "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                    **one_class_partial,
                }
            )

        for incomplete_envelope in (
            {**partial_envelope, "processing_errors": []},
            {**partial_envelope, "routing": {}},
            {
                **partial_envelope,
                "processing_errors": [
                    {
                        **partial_envelope["processing_errors"][0],
                        "source_document_id": None,
                    }
                ],
            },
        ):
            with self.subTest(incomplete_envelope=incomplete_envelope), self.assertRaisesRegex(
                ValidationError, "at least two actual components"
            ):
                ExtractionResultContract.model_validate(
                    {
                        "document_result_type": "mixed",
                        "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                        **incomplete_envelope,
                    }
                )

    def test_public_provenance_is_complete_unique_and_deduplicated(self):
        valid_entity = _public_entity()
        valid_payload = {
            "document_result_type": "other",
            "other_result": {"entities": [valid_entity]},
        }

        missing_top_level_field = copy.deepcopy(valid_payload)
        missing_top_level_field["other_result"]["entities"][0].pop("extraction_method")
        with self.assertRaisesRegex(ValidationError, "complete top-level provenance tuple"):
            ExtractionResultContract.model_validate(missing_top_level_field)

        incomplete_reference = copy.deepcopy(valid_payload)
        incomplete_reference["other_result"]["entities"][0]["evidence_references"][0].pop(
            "source_file"
        )
        with self.assertRaises(ValidationError):
            ExtractionResultContract.model_validate(incomplete_reference)

        duplicated = copy.deepcopy(valid_payload)
        duplicated_reference = copy.deepcopy(
            duplicated["other_result"]["entities"][0]["evidence_references"][0]
        )
        duplicated["other_result"]["entities"][0]["evidence_references"].append(
            duplicated_reference
        )
        validated = ExtractionResultContract.model_validate(duplicated)
        self.assertEqual(
            len(validated.other_result.entities[0].evidence_references),
            1,
        )

        conflicting = copy.deepcopy(valid_payload)
        conflicting["other_result"]["entities"][0]["evidence_references"] = [
            {
                **_complete_public_provenance(evidence_text="First conflicting assertion"),
                "provenance_type": "source",
            },
            {
                **_complete_public_provenance(evidence_text="Second conflicting assertion"),
                "provenance_type": "source",
            },
        ]
        with self.assertRaisesRegex(ValidationError, "exactly one evidence reference"):
            ExtractionResultContract.model_validate(conflicting)

    def test_material_status_event_requires_its_own_complete_reference(self):
        entity = _public_entity()
        event_provenance = _complete_public_provenance(
            evidence_text="Synthetic GmbH is active."
        )
        entity["status"] = "active"
        entity["status_details"] = {
            "events": [
                {
                    "status_type": "company_lifecycle",
                    "status": "active",
                    **event_provenance,
                    "evidence_references": [dict(event_provenance)],
                }
            ],
            "observed_statuses": ["active"],
        }
        payload = {
            "document_result_type": "other",
            "other_result": {"entities": [entity]},
        }
        ExtractionResultContract.model_validate(payload)

        incomplete = copy.deepcopy(payload)
        incomplete["other_result"]["entities"][0]["status_details"]["events"][0].pop(
            "extraction_method"
        )
        with self.assertRaisesRegex(ValidationError, "complete top-level provenance tuple"):
            ExtractionResultContract.model_validate(incomplete)

    def test_extraction_contract_rejects_populated_untyped_result_but_keeps_empty_legacy(self):
        with self.assertRaisesRegex(ValidationError, "require document_result_type"):
            ExtractionResultContract.model_validate(
                {
                    "entities": [
                        {"id": "company-1", "type": "company", "name": "Synthetic GmbH"}
                    ],
                    "relationships": [],
                }
            )

        empty_legacy = ExtractionResultContract.model_validate(
            {"entities": [], "relationships": [], "graph": {}}
        )
        self.assertIsNone(empty_legacy.document_result_type)

    def test_evidence_reference_is_strict_and_allows_migration_gaps(self):
        empty_reference = EvidenceReference()
        self.assertIsNone(empty_reference.evidence_text)

        reference = EvidenceReference(
            source_document_id="document-1",
            source_file="synthetic-register.pdf",
            page=2,
            evidence_text="Synthetic shareholder evidence.",
            extraction_method="deterministic_parser",
            provenance_type="source",
        )
        self.assertEqual(reference.source_document_id, "document-1")
        self.assertEqual(reference.page, 2)

        with self.assertRaises(ValidationError):
            EvidenceReference(unexpected="value")

    def test_entity_accepts_additive_provenance_and_status_fields(self):
        legacy = Entity(
            entity_id="company-1",
            entity_type="company",
            name="Synthetic Company GmbH",
            canonical_name="synthetic company gmbh",
            evidence_text="Synthetic evidence.",
            confidence="high",
        )
        self.assertIsNone(legacy.source_document_id)
        self.assertEqual(legacy.evidence_references, [])

        enriched = legacy.model_copy(
            update={
                "registered_seat": "Synthetic City",
                "registered_address": "Example Street 1, 0000 Synthetic City",
                "status": "dissolved",
                "status_details": CompanyStatusDetails(
                    observed_statuses=["dissolved"],
                    status_resolution="single_explicit_status",
                ),
                "source_document_id": "document-1",
                "extraction_method": "deterministic_parser",
                "evidence_references": [EvidenceReference(source_document_id="document-1", page=1)],
            }
        )
        self.assertEqual(enriched.registered_seat, "Synthetic City")
        self.assertEqual(enriched.status_details.observed_statuses, ["dissolved"])
        self.assertEqual(enriched.evidence_references[0].source_document_id, "document-1")
        self.assertIn("company", ENTITY_TYPES)

    def test_relationship_accepts_new_roles_financials_and_provenance(self):
        new_types = {
            "registered_address",
            "registered_seat",
            "insolvency_administrator_of",
            "deputy_insolvency_administrator_of",
            "auditor_of",
            "authorized_representative_of",
        }
        self.assertTrue(new_types.issubset(RELATIONSHIP_TYPES))

        for relationship_type in sorted(new_types):
            with self.subTest(relationship_type=relationship_type):
                relationship = Relationship(
                    relationship_id=f"relationship-{relationship_type}",
                    from_entity_name="Synthetic Actor",
                    to_entity_name="Synthetic Company GmbH",
                    relationship_type=relationship_type,
                    ownership_basis="unknown",
                    source_document_id="document-1",
                    extraction_method="deterministic_parser",
                    evidence_references=[EvidenceReference(source_document_id="document-1", page=2)],
                    evidence_text="Synthetic role evidence.",
                    confidence="high",
                )
                self.assertIsNone(relationship.amount)
                self.assertEqual(relationship.relationship_type, relationship_type)

        ownership = Relationship(
            relationship_id="relationship-ownership",
            from_entity_name="Synthetic Owner",
            to_entity_name="Synthetic Company GmbH",
            relationship_type="owns",
            ownership_basis="direct",
            amount=12000.0,
            paid_amount=12000.0,
            currency="EUR",
            amount_kind="subscribed_capital",
            evidence_text="Synthetic ownership evidence.",
            confidence="high",
        )
        paid_only_ownership = Relationship(
            relationship_id="relationship-paid-only-ownership",
            from_entity_name="Synthetic Owner",
            to_entity_name="Synthetic Company GmbH",
            relationship_type="owns",
            ownership_basis="direct",
            paid_amount=6000.0,
            currency="EUR",
            amount_kind="subscribed_capital",
            evidence_text="A complementary source states only the paid-in capital.",
            confidence="high",
        )
        liability = Relationship(
            relationship_id="relationship-liability",
            from_entity_name="Synthetic Limited Partner",
            to_entity_name="Synthetic KG",
            relationship_type="limited_partner_of",
            ownership_basis="unknown",
            amount=80.0,
            currency="EUR",
            amount_kind="liability_amount",
            evidence_text="Synthetic liability evidence.",
            confidence="high",
        )
        self.assertEqual(ownership.paid_amount, 12000.0)
        self.assertIsNone(paid_only_ownership.amount)
        self.assertEqual(paid_only_ownership.paid_amount, 6000.0)
        self.assertEqual(liability.amount, 80.0)

        for relationship_type in sorted(new_types):
            with self.subTest(invalid_financial_role=relationship_type), self.assertRaisesRegex(
                ValidationError, "only valid"
            ):
                Relationship(
                    relationship_id=f"invalid-{relationship_type}",
                    from_entity_name="Synthetic Actor",
                    to_entity_name="Synthetic Company GmbH",
                    relationship_type=relationship_type,
                    ownership_basis="unknown",
                    amount=12000.0,
                    currency="EUR",
                    evidence_text="Synthetic invalid economic evidence.",
                    confidence="high",
                )

        with self.assertRaisesRegex(ValidationError, "ownership amounts"):
            Relationship(
                relationship_id="invalid-ownership-liability",
                from_entity_name="Synthetic Owner",
                to_entity_name="Synthetic Company GmbH",
                relationship_type="owns",
                ownership_basis="direct",
                amount=80.0,
                currency="EUR",
                amount_kind="liability_amount",
                evidence_text="Synthetic invalid liability evidence.",
                confidence="high",
            )

        with self.assertRaisesRegex(ValidationError, "limited-partner amounts"):
            Relationship(
                relationship_id="invalid-limited-partner-capital",
                from_entity_name="Synthetic Limited Partner",
                to_entity_name="Synthetic KG",
                relationship_type="limited_partner_of",
                ownership_basis="unknown",
                amount=80.0,
                currency="EUR",
                amount_kind="subscribed_capital",
                evidence_text="Synthetic invalid capital evidence.",
                confidence="high",
            )

    def test_runtime_dataclasses_preserve_old_positional_arguments(self):
        segment = DocumentSegment("synthetic.txt", 1, "Synthetic text")
        chunk = DocumentChunk("synthetic.txt", 1, "Synthetic text")
        visual_page = VisualDocumentPage("synthetic.png", 1, "image/png", "data:image/png;base64,AA==")
        plan = FileIngestionPlan(
            "native_text",
            [segment],
            [visual_page],
            [segment],
            "parser_first",
            "company_register",
            ["synthetic decision"],
        )

        self.assertEqual(segment.text, "Synthetic text")
        self.assertEqual(chunk.text, "Synthetic text")
        self.assertEqual(visual_page.mime_type, "image/png")
        self.assertEqual(plan.decision_trace, ["synthetic decision"])
        for value in (segment, chunk, visual_page, plan):
            self.assertIsNone(value.source_document_id)
        for value in (segment, chunk, plan):
            self.assertIsNone(value.extraction_method)

        enriched_segment = DocumentSegment(
            "synthetic.txt",
            1,
            "Synthetic text",
            source_document_id="document-1",
            extraction_method="native_text",
        )
        self.assertEqual(enriched_segment.source_document_id, "document-1")

    def test_registry_request_can_bind_lookup_to_selected_target(self):
        company = ExtractedCompanyData(
            company_name="Synthetic Company GmbH",
            registration_number="FN 123456 a",
        )
        legacy = RegistryCheckRequest(company=company)
        self.assertIsNone(legacy.target_entity_id)
        self.assertIsNone(legacy.source_document_id)

        scoped = RegistryCheckRequest(
            company=company,
            target_entity_id="company-1",
            source_document_id="document-1",
        )
        self.assertEqual(scoped.target_entity_id, "company-1")
        self.assertEqual(scoped.source_document_id, "document-1")

    def test_strict_upstream_schema_closes_status_objects(self):
        schema = build_json_schema(Entity, "phase2_entity")

        def assert_objects_closed(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertFalse(node.get("additionalProperties", True))
                for value in node.values():
                    assert_objects_closed(value)
            elif isinstance(node, list):
                for value in node:
                    assert_objects_closed(value)

        assert_objects_closed(schema["schema"])

    def test_entity_merge_unions_status_events_across_documents(self):
        common = {
            "entity_type": "company",
            "name": "Synthetic Lifecycle GmbH",
            "canonical_name": "synthetic lifecycle gmbh",
            "evidence_text": "Synthetic lifecycle evidence.",
            "confidence": "high",
        }
        opened = Entity.model_validate(
            {
                **common,
                "entity_id": "opened",
                "source_document_id": "document-1",
                "status": "restructuring_without_self_administration",
                "status_details": {
                    "events": [
                        {
                            "status_type": "insolvency",
                            "status": "restructuring_without_self_administration",
                            "event_date": "01.02.2026",
                            "source_document_id": "document-1",
                            "evidence_text": "Synthetic opening event.",
                            "confidence": "high",
                        }
                    ]
                },
            }
        )
        converted = Entity.model_validate(
            {
                **common,
                "entity_id": "converted",
                "source_document_id": "document-2",
                "status": "bankruptcy",
                "status_details": {
                    "events": [
                        {
                            "status_type": "insolvency",
                            "status": "bankruptcy",
                            "event_date": "02.03.2026",
                            "source_document_id": "document-2",
                            "evidence_text": "Synthetic conversion event.",
                            "confidence": "high",
                        }
                    ]
                },
            }
        )

        merged = merge_entities([opened, converted])[0]

        self.assertEqual(merged.status, "bankruptcy")
        self.assertEqual(len(merged.status_details.events), 2)
        self.assertEqual(
            {event.source_document_id for event in merged.status_details.events},
            {"document-1", "document-2"},
        )
        self.assertEqual(merged.status_details.status_resolution, "explicit_precedence")


if __name__ == "__main__":
    unittest.main()
