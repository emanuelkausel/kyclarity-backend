"""Integrated Phase-2 dossier regression using synthetic text fixtures only."""

from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, Mock, patch

from api.response_schemas import ExtractionResultContract
from config.runtime import UploadedFilePayload
from services.extraction_service import extract_payload_from_uploads


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "phase2_golden"

FIXTURES = (
    ("at_partnership_register.txt", "Alpen Handel Synthetic GmbH & Co KG"),
    ("at_equal_three_owners_fn_confusion.txt", "Nordlicht Werkstatt Synthetic GmbH"),
    ("at_94_6_register.txt", "Bergsee Technik Synthetic GmbH"),
    ("at_insolvency_roles_register.txt", "Sonnenfeld Beteiligung Synthetic GmbH"),
    ("at_sole_owner_deed.txt", "Sternklar Beratung Synthetic GmbH"),
    ("li_multicolumn_register.txt", "Talblick Energie Synthetic GmbH"),
)

EXPECTED_OWNERS = {
    "Alpen Handel Synthetic GmbH & Co KG": {},
    "Nordlicht Werkstatt Synthetic GmbH": {
        "Aurora Marketing Synthetic GmbH": (33.3333, 12000.0, 12000.0, "EUR"),
        "Mara Beispiel": (33.3333, 12000.0, 12000.0, "EUR"),
        "Prisma Film Synthetic GesmbH": (33.3333, 12000.0, 12000.0, "EUR"),
    },
    "Bergsee Technik Synthetic GmbH": {
        "Alex Muster": (94.6, 11678.37, 11678.37, "EUR"),
        "Gesa Beispiel": (5.4, 666.63, 666.63, "EUR"),
    },
    "Sonnenfeld Beteiligung Synthetic GmbH": {
        "Gamma Beteiligung Synthetic GmbH": (6.0714, 2125.0, 2125.0, "EUR"),
        "Sonnenfeld Holding Synthetic GmbH": (93.9286, 32875.0, 32875.0, "EUR"),
    },
    "Sternklar Beratung Synthetic GmbH": {
        "Jona Beispiel": (100.0, 35000.0, 10000.0, "EUR"),
    },
    "Talblick Energie Synthetic GmbH": {
        "Talblick Management Synthetic GmbH": (100.0, 10000.0, None, "CHF"),
    },
}

EXPECTED_MANAGERS = {
    "Alpen Handel Synthetic GmbH & Co KG": set(),
    "Nordlicht Werkstatt Synthetic GmbH": {"Mara Beispiel"},
    "Bergsee Technik Synthetic GmbH": {"Alex Muster"},
    "Sonnenfeld Beteiligung Synthetic GmbH": {"Nika Beispiel"},
    "Sternklar Beratung Synthetic GmbH": set(),
    "Talblick Energie Synthetic GmbH": {"Helmut Beispiel"},
}

EXPECTED_PEOPLE = {
    "Alpen Handel Synthetic GmbH & Co KG": {"Kim Platzhalter", "Pia Beispiel", "Robin Muster"},
    "Nordlicht Werkstatt Synthetic GmbH": {"Mara Beispiel"},
    "Bergsee Technik Synthetic GmbH": {"Alex Muster", "Gesa Beispiel"},
    "Sonnenfeld Beteiligung Synthetic GmbH": {"Katja Platzhalter", "Nika Beispiel", "Stefan Muster"},
    "Sternklar Beratung Synthetic GmbH": {"Jona Beispiel"},
    "Talblick Energie Synthetic GmbH": {"Helmut Beispiel"},
}

EXPECTED_UBOS = {
    "Alpen Handel Synthetic GmbH & Co KG": [],
    "Nordlicht Werkstatt Synthetic GmbH": [("Mara Beispiel", 33.3333, False)],
    "Bergsee Technik Synthetic GmbH": [("Alex Muster", 94.6, False)],
    "Sonnenfeld Beteiligung Synthetic GmbH": [],
    "Sternklar Beratung Synthetic GmbH": [("Jona Beispiel", 100.0, False)],
    "Talblick Energie Synthetic GmbH": [],
}

EXPECTED_FALLBACK_CANDIDATES = {
    "Alpen Handel Synthetic GmbH & Co KG": [],
    "Nordlicht Werkstatt Synthetic GmbH": [],
    "Bergsee Technik Synthetic GmbH": [],
    "Sonnenfeld Beteiligung Synthetic GmbH": ["Nika Beispiel"],
    "Sternklar Beratung Synthetic GmbH": [],
    "Talblick Energie Synthetic GmbH": ["Helmut Beispiel"],
}

EXPECTED_UBO_STATE = {
    "Alpen Handel Synthetic GmbH & Co KG": ("not_applicable", False, False),
    "Nordlicht Werkstatt Synthetic GmbH": ("partial", True, False),
    "Bergsee Technik Synthetic GmbH": ("determined", True, True),
    "Sonnenfeld Beteiligung Synthetic GmbH": ("fallback_candidate", True, False),
    "Sternklar Beratung Synthetic GmbH": ("historical_only", True, True),
    "Talblick Energie Synthetic GmbH": ("fallback_candidate", True, False),
}

EXPECTED_RESULT_STATUS = {
    "Alpen Handel Synthetic GmbH & Co KG": "review",
    "Nordlicht Werkstatt Synthetic GmbH": "partial",
    "Bergsee Technik Synthetic GmbH": "complete",
    "Sonnenfeld Beteiligung Synthetic GmbH": "partial",
    "Sternklar Beratung Synthetic GmbH": "review",
    "Talblick Energie Synthetic GmbH": "partial",
}

EXPECTED_DOCUMENT_METADATA = {
    "at_partnership_register.txt": (
        "partnership_register_excerpt",
        None,
        "2022-11-07",
        None,
        False,
        "stale",
    ),
    "at_equal_three_owners_fn_confusion.txt": (
        "commercial_register_excerpt",
        None,
        "2024-01-18",
        None,
        False,
        "stale",
    ),
    "at_94_6_register.txt": (
        "commercial_register_excerpt",
        None,
        "2025-12-17",
        None,
        False,
        "stale",
    ),
    "at_insolvency_roles_register.txt": (
        "commercial_register_excerpt",
        None,
        "2025-12-25",
        None,
        False,
        "stale",
    ),
    "at_sole_owner_deed.txt": (
        "formation_deed",
        "2020-01-13",
        "2020-01-13",
        None,
        True,
        "historical",
    ),
    "li_multicolumn_register.txt": (
        "commercial_register_excerpt",
        "2025-08-19",
        "2025-08-19",
        "2025-08-18",
        False,
        "stale",
    ),
}

EXPECTED_SUBJECT_DETAILS = {
    "Alpen Handel Synthetic GmbH & Co KG": (
        "FN 510001 a",
        "Musterstadt",
        "Beispielweg 1, 1000 Musterstadt",
    ),
    "Nordlicht Werkstatt Synthetic GmbH": ("FN 610002 z", "Musterstadt", None),
    "Bergsee Technik Synthetic GmbH": ("FN 610003 b", "Beispielstadt", None),
    "Sonnenfeld Beteiligung Synthetic GmbH": ("FN 610004 c", "Musterstadt", None),
    "Sternklar Beratung Synthetic GmbH": (None, "Musterstadt", None),
    "Talblick Energie Synthetic GmbH": ("FL-0002.700.001-1", "Beispielgemeinde", None),
}

EXPECTED_RELATED_REGISTRATIONS = {
    "Alpen Handel Synthetic GmbH & Co KG": {
        "Kompass Verwaltung Synthetic GmbH": "FN 710001 k",
    },
    "Nordlicht Werkstatt Synthetic GmbH": {
        "Aurora Marketing Synthetic GmbH": "FN 710002 a",
        "Prisma Film Synthetic GesmbH": "FN 710003 b",
    },
    "Bergsee Technik Synthetic GmbH": {},
    "Sonnenfeld Beteiligung Synthetic GmbH": {
        "Sonnenfeld Holding Synthetic GmbH": "FN 710004 c",
        "Gamma Beteiligung Synthetic GmbH": "FN 710005 d",
    },
    "Sternklar Beratung Synthetic GmbH": {},
    "Talblick Energie Synthetic GmbH": {},
}


def _target_name(target: dict) -> str:
    target_entity = next(
        entity for entity in target["entities"] if entity["id"] == target["target_entity_id"]
    )
    return target_entity["name"]


class Phase2GoldenDossierTests(unittest.IsolatedAsyncioTestCase):
    def assert_file_bound_provenance(
        self,
        facts: list[dict],
        *,
        source_document_id: str,
        source_file: str,
    ) -> None:
        for fact in facts:
            self.assertEqual(fact["source_document_id"], source_document_id)
            self.assertEqual(fact["source_file"], source_file)
            self.assertEqual(fact["page"], 1)
            self.assertTrue(fact["evidence_text"])
            self.assertLessEqual(len(fact["evidence_text"]), 800)
            self.assertTrue(fact["extraction_method"])
            self.assertTrue(fact["evidence_references"])
            for reference in fact["evidence_references"]:
                self.assertEqual(reference["source_document_id"], source_document_id)
                self.assertEqual(reference["source_file"], source_file)
                self.assertEqual(reference["page"], 1)
                self.assertTrue(reference["evidence_text"])
                self.assertLessEqual(len(reference["evidence_text"]), 800)
                self.assertTrue(reference["extraction_method"])

    async def test_combined_six_document_upload_stays_target_local_and_provider_free(self) -> None:
        uploads = [
            UploadedFilePayload(
                filename=filename,
                content_type="text/plain",
                raw=(FIXTURE_DIR / filename).read_bytes(),
            )
            for filename, _target in FIXTURES
        ]

        # Patch every upstream boundary, not just the expected branch. A future
        # routing regression therefore fails before any sensitive text can leave
        # the process or any registry quota can be spent.
        single_call = AsyncMock(side_effect=AssertionError("single-call LLM path must stay offline"))
        chunked_call = AsyncMock(side_effect=AssertionError("chunked LLM path must stay offline"))
        execute_call = AsyncMock(side_effect=AssertionError("structured LLM path must stay offline"))
        chunk_call = AsyncMock(side_effect=AssertionError("chunk LLM path must stay offline"))
        retry_call = AsyncMock(side_effect=AssertionError("OpenAI retry path must stay offline"))
        provider_call = Mock(side_effect=AssertionError("OpenAI provider must stay offline"))
        readiness_call = Mock(side_effect=AssertionError("upstream readiness path must stay offline"))
        registry_call = AsyncMock(side_effect=AssertionError("automatic registry lookup is forbidden"))
        austrian_registry_call = AsyncMock(side_effect=AssertionError("Austrian registry path is forbidden"))
        firmenakte_call = AsyncMock(side_effect=AssertionError("automatic Firmenakte path is forbidden"))

        with (
            patch("services.extraction_service.process_single_document_call", new=single_call),
            patch("services.extraction_service.process_chunked_document_call", new=chunked_call),
            patch("services.extraction_service.execute_structured_extraction_call", new=execute_call),
            patch("services.extraction_service.llm_process_chunk", new=chunk_call),
            patch("services.extraction_service.retry_openai_call", new=retry_call),
            patch("services.extraction_service.call_openai_structured", new=provider_call),
            patch("services.extraction_service.ensure_upstream_ready", new=readiness_call),
            patch("services.extraction_service.maybe_attach_registry_check", new=registry_call),
            patch("services.registry.reconciliation.run_austrian_registry_check", new=austrian_registry_call),
            patch(
                "services.registry.reconciliation.run_automatic_firmenakte_verification",
                new=firmenakte_call,
            ),
        ):
            payload = await extract_payload_from_uploads(uploads)

        # Validate the serialized wire representation, not only the in-memory
        # dictionaries, so nested additive target/document contracts and JSON
        # compatibility are exercised together.
        wire_payload = json.dumps(payload, ensure_ascii=False)
        validated_payload = ExtractionResultContract.model_validate_json(wire_payload)
        self.assertEqual(len(validated_payload.corporate_result.targets), 6)

        for call in (single_call, chunked_call, execute_call, chunk_call, retry_call):
            call.assert_not_awaited()
        provider_call.assert_not_called()
        readiness_call.assert_not_called()
        registry_call.assert_not_awaited()
        austrian_registry_call.assert_not_awaited()
        firmenakte_call.assert_not_awaited()

        self.assertEqual(payload["document_result_type"], "corporate")
        self.assertNotIn("partial", payload)
        corporate = payload["corporate_result"]
        self.assertNotIn("registry_check", corporate)
        self.assertEqual(corporate["graph"]["target_resolution_status"], "multiple_targets")
        self.assertIsNone(corporate["graph"]["target_entity_id"])
        self.assertIsNone(corporate["ubo_analysis"]["target_entity"])
        self.assertEqual(corporate["ubo_analysis"]["ubo_list"], [])
        self.assertEqual(corporate["ubo_analysis"]["fallback_candidates"], [])
        self.assertEqual(corporate["ubo_analysis"]["ubo_resolution_status"], "unresolved")
        self.assertFalse(corporate["ubo_analysis"]["direct_ownership_layer_complete"])
        self.assertFalse(corporate["ubo_analysis"]["ultimate_ownership_chain_complete"])
        self.assertEqual(corporate["ubo_analysis"]["chains"], [])

        expected_target_names = {target_name for _filename, target_name in FIXTURES}
        self.assertEqual(len(corporate["documents"]), 6)
        self.assertEqual(len(corporate["targets"]), 6)
        self.assertEqual(len({target["target_entity_id"] for target in corporate["targets"]}), 6)
        self.assertEqual(corporate["dossier"]["target_count"], 6)
        self.assertEqual(corporate["dossier"]["result_scope_count"], 6)
        self.assertEqual(corporate["dossier"]["result_status"], "mixed")
        self.assertEqual(
            corporate["dossier"]["result_counts"],
            {"complete": 1, "partial": 3, "review": 2, "failed": 0},
        )
        self.assertEqual(corporate["dossier"]["unresolved_source_document_ids"], [])
        self.assertEqual(
            {candidate["name"] for candidate in corporate["graph"]["target_candidates"]},
            expected_target_names,
        )
        self.assertTrue(all(candidate["entity_id"] for candidate in corporate["graph"]["target_candidates"]))

        document_id_by_file = {
            document["source_file"]: document["source_document_id"]
            for document in corporate["documents"]
        }
        self.assertEqual(set(document_id_by_file), {filename for filename, _target in FIXTURES})
        self.assertTrue(all(len(document["target_entity_ids"]) == 1 for document in corporate["documents"]))
        for document in corporate["documents"]:
            (
                document_kind,
                issued_at,
                as_of_date,
                registration_date,
                is_historical,
                freshness_status,
            ) = EXPECTED_DOCUMENT_METADATA[document["source_file"]]
            self.assertEqual(document["document_kind"], document_kind)
            self.assertEqual(document["issued_at"], issued_at)
            self.assertEqual(document["as_of_date"], as_of_date)
            self.assertEqual(document["registration_date"], registration_date)
            self.assertEqual(document["is_historical"], is_historical)
            self.assertEqual(document["freshness_status"], freshness_status)
            self.assertIsInstance(document["freshness_age_days"], int)
            self.assertGreater(document["freshness_age_days"], 90)
        targets = {_target_name(target): target for target in corporate["targets"]}
        self.assertEqual(set(targets), expected_target_names)
        self.assertEqual(
            {target_name: target["result_status"] for target_name, target in targets.items()},
            EXPECTED_RESULT_STATUS,
        )

        filename_by_target = {target_name: filename for filename, target_name in FIXTURES}
        all_ownership_keys: list[tuple[str, str, str]] = []
        for target_name, target in targets.items():
            expected_filename = filename_by_target[target_name]
            expected_document_id = document_id_by_file[expected_filename]
            self.assertEqual(target["source_document_ids"], [expected_document_id])
            self.assertEqual(target["graph"]["target_resolution_status"], "resolved")
            self.assertEqual(target["graph"]["target_entity_id"], target["target_entity_id"])
            self.assertEqual(target["ubo_analysis"]["target_entity"], target_name)
            self.assertEqual(target["ubo_analysis"]["target_entity_id"], target["target_entity_id"])
            self.assertIn("quality", target)
            self.assertIn("registry_subject", target)

            target_entity = next(
                entity for entity in target["entities"] if entity["id"] == target["target_entity_id"]
            )
            registration_number, registered_seat, registered_address = EXPECTED_SUBJECT_DETAILS[target_name]
            self.assertEqual(target_entity["registration_number"], registration_number)
            self.assertEqual(target_entity["registered_seat"], registered_seat)
            self.assertEqual(target_entity["registered_address"], registered_address)

            related_registrations = {
                entity["name"]: entity["registration_number"]
                for entity in target["entities"]
                if entity["name"] in EXPECTED_RELATED_REGISTRATIONS[target_name]
            }
            self.assertEqual(
                related_registrations,
                EXPECTED_RELATED_REGISTRATIONS[target_name],
            )

            facts = [*target["entities"], *target["relationships"]]
            self.assert_file_bound_provenance(
                facts,
                source_document_id=expected_document_id,
                source_file=expected_filename,
            )

            people = {entity["name"] for entity in target["entities"] if entity["type"] == "person"}
            self.assertEqual(people, EXPECTED_PEOPLE[target_name])
            self.assertFalse(
                any(
                    {"interesse", "gesellschaft", "erachtet"}
                    <= set(name.casefold().split())
                    for name in people
                )
            )
            self.assertFalse(any(name.startswith(("Mag. ", "Dr. ")) for name in people))

            managers = {
                relationship["from"]
                for relationship in target["relationships"]
                if relationship["type"] == "managing_director_of"
            }
            self.assertEqual(managers, EXPECTED_MANAGERS[target_name])

            ownerships = [
                relationship
                for relationship in target["relationships"]
                if relationship["type"] == "owns"
            ]
            owner_by_name = {relationship["from"]: relationship for relationship in ownerships}
            self.assertEqual(set(owner_by_name), set(EXPECTED_OWNERS[target_name]))
            self.assertEqual(len(owner_by_name), len(ownerships))
            for owner_name, (percent, amount, paid_amount, currency) in EXPECTED_OWNERS[target_name].items():
                ownership = owner_by_name[owner_name]
                self.assertAlmostEqual(ownership["ownership_percent"], percent, places=4)
                self.assertEqual(ownership["amount"], amount)
                self.assertEqual(ownership["paid_amount"], paid_amount)
                self.assertEqual(ownership["currency"], currency)
                all_ownership_keys.append((owner_name, ownership["to"], ownership["type"]))

            actual_ubos = target["ubo_analysis"]["ubo_list"]
            self.assertEqual(len(actual_ubos), len(EXPECTED_UBOS[target_name]))
            for actual, (person_name, percent, is_fallback) in zip(
                actual_ubos,
                EXPECTED_UBOS[target_name],
                strict=True,
            ):
                self.assertEqual(actual["person_name"], person_name)
                self.assertEqual(actual["is_fallback_ubo"], is_fallback)
                if percent is None:
                    self.assertIsNone(actual["total_effective_ownership_percent"])
                else:
                    self.assertAlmostEqual(actual["total_effective_ownership_percent"], percent, places=4)
                self.assertIn(person_name, people)
                self.assertTrue(all(chain.endswith(target_name) for chain in actual["chains"]))

            fallback_candidates = target["ubo_analysis"]["fallback_candidates"]
            self.assertEqual(
                [candidate["person_name"] for candidate in fallback_candidates],
                EXPECTED_FALLBACK_CANDIDATES[target_name],
            )
            self.assertTrue(
                all(not candidate["is_fallback_ubo"] for candidate in fallback_candidates)
            )
            resolution_status, direct_complete, ultimate_complete = EXPECTED_UBO_STATE[target_name]
            self.assertEqual(target["ubo_analysis"]["ubo_resolution_status"], resolution_status)
            self.assertEqual(
                target["ubo_analysis"]["direct_ownership_layer_complete"],
                direct_complete,
            )
            self.assertEqual(
                target["ubo_analysis"]["ultimate_ownership_chain_complete"],
                ultimate_complete,
            )

        # The partnership keeps its legal roles and liability amounts without
        # suppressing the nine ownership edges from the five capital companies.
        partnership = targets["Alpen Handel Synthetic GmbH & Co KG"]
        self.assertEqual(
            {
                (relationship["type"], relationship["from"])
                for relationship in partnership["relationships"]
                if relationship["type"] in {"general_partner_of", "limited_partner_of"}
            },
            {
                ("general_partner_of", "Kompass Verwaltung Synthetic GmbH"),
                ("limited_partner_of", "Kim Platzhalter"),
                ("limited_partner_of", "Pia Beispiel"),
                ("limited_partner_of", "Robin Muster"),
            },
        )
        for relationship in partnership["relationships"]:
            if relationship["type"] == "limited_partner_of":
                self.assertIsNone(relationship["ownership_percent"])
                self.assertEqual(relationship["amount"], 80.0)
                self.assertEqual(relationship["currency"], "EUR")

        insolvency = targets["Sonnenfeld Beteiligung Synthetic GmbH"]
        self.assertEqual(
            {
                (relationship["type"], relationship["from"])
                for relationship in insolvency["relationships"]
                if "insolvency_administrator" in relationship["type"]
            },
            {
                ("insolvency_administrator_of", "Stefan Muster"),
                ("deputy_insolvency_administrator_of", "Katja Platzhalter"),
            },
        )
        deed = targets["Sternklar Beratung Synthetic GmbH"]
        self.assertEqual(
            [
                relationship["from"]
                for relationship in deed["relationships"]
                if relationship["type"] == "authorized_representative_of"
            ],
            [],
        )
        liechtenstein = targets["Talblick Energie Synthetic GmbH"]
        self.assertEqual(
            {
                (relationship["type"], relationship["from"])
                for relationship in liechtenstein["relationships"]
                if relationship["type"] in {"auditor_of", "authorized_representative_of"}
            },
            {
                ("auditor_of", "Audit Trust Synthetic Establishment"),
            },
        )

        insolvency_target = next(
            entity
            for entity in insolvency["entities"]
            if entity["id"] == insolvency["target_entity_id"]
        )
        self.assertEqual(insolvency_target["status"], "bankruptcy")
        self.assertEqual(
            set(insolvency_target["status_details"]["observed_statuses"]),
            {"bankruptcy", "dissolved", "restructuring_without_self_administration"},
        )
        insolvency_document_id = document_id_by_file[
            filename_by_target["Sonnenfeld Beteiligung Synthetic GmbH"]
        ]
        target_status_events = insolvency_target["status_details"]["events"]
        dossier_insolvency_target = next(
            entity
            for entity in corporate["entities"]
            if entity["name"] == "Sonnenfeld Beteiligung Synthetic GmbH"
            and entity["source_document_id"] == insolvency_document_id
        )
        dossier_status_events = dossier_insolvency_target["status_details"]["events"]
        self.assertEqual(len(target_status_events), 3)
        self.assertEqual(target_status_events, dossier_status_events)
        for event in target_status_events:
            self.assertEqual(event["source_document_id"], insolvency_document_id)
            self.assertEqual(
                event["source_file"],
                filename_by_target["Sonnenfeld Beteiligung Synthetic GmbH"],
            )
            self.assertEqual(event["page"], 1)
            self.assertTrue(event["evidence_text"])
            self.assertLessEqual(len(event["evidence_text"]), 800)

        dossier_ownerships = [
            relationship for relationship in corporate["relationships"] if relationship["type"] == "owns"
        ]
        self.assertEqual(len(dossier_ownerships), 9)
        self.assertEqual(len(all_ownership_keys), 9)
        self.assertEqual(len(set(all_ownership_keys)), 9)
        self.assertEqual(
            len(
                {
                    (relationship["from_entity_id"], relationship["to_entity_id"], relationship["type"])
                    for relationship in dossier_ownerships
                }
            ),
            9,
        )

        filename_by_document_id = {
            document_id: filename for filename, document_id in document_id_by_file.items()
        }
        for fact in [*corporate["entities"], *corporate["relationships"]]:
            self.assertEqual(fact["scope"], "document")
            source_document_id = fact["source_document_id"]
            self.assertIn(source_document_id, filename_by_document_id)
            self.assert_file_bound_provenance(
                [fact],
                source_document_id=source_document_id,
                source_file=filename_by_document_id[source_document_id],
            )


if __name__ == "__main__":
    unittest.main()
