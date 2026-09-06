"""Synthetic tests for subscribed versus paid-up share-capital amounts."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import unittest

from parsers.share_capital import (
    _coalesce_contribution_entries,
    coerce_contribution_entries,
    compute_share_percentage_decisions,
    contribution_to_public_dict,
    extract_shareholder_contributions_details,
    is_plausible_shareholder_name,
    parse_contribution_line_amount,
    parse_contribution_line_amounts,
)


@dataclass(frozen=True)
class SyntheticSegment:
    source_file: str | None
    page: int | None
    text: str
    source_document_id: str | None = None
    extraction_method: str | None = None


class PaidShareCapitalTests(unittest.TestCase):
    def test_ocr_leader_fragments_are_not_shareholder_names(self):
        self.assertFalse(is_plausible_shareholder_name("Dee ee ce eee eee eee eee eee"))
        self.assertFalse(
            is_plausible_shareholder_name(
                "Lc ccc ce ec cree eee rere rere erect r eet a rea nteeeeene"
            )
        )
        self.assertTrue(is_plausible_shareholder_name("Synthetic Example Person"))

    def test_ordered_table_row_preserves_subscribed_and_paid_amounts(self):
        segments = [
            SyntheticSegment(
                source_file="synthetic-paid-capital.txt",
                page=2,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Sample Owner GmbH EUR 35.000,00 EUR 17.500,00\n"
                    "STAMMKAPITAL EUR 35.000,00"
                ),
            )
        ]

        entries = extract_shareholder_contributions_details(segments)

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].amount, Decimal("35000.00"))
        self.assertEqual(entries[0].paid_amount, Decimal("17500.00"))
        self.assertEqual(entries[0].currency, "EUR")

    def test_register_history_cannot_reopen_current_contribution_table(self):
        segments = [
            SyntheticSegment(
                source_file="synthetic-register-a.txt",
                source_document_id="document_current_a",
                page=1,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Current Owner Synthetic GmbH EUR 10.000,00 EUR 10.000,00\n"
                    "SUMMEN EUR 10.000,00 EUR 10.000,00\n"
                    "VOLLZUGSÜBERSICHT\n"
                    "HISTORIE\n"
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "B Former Owner Synthetic GmbH EUR 10.000,00 EUR 10.000,00"
                ),
            ),
            SyntheticSegment(
                source_file="synthetic-register-a.txt",
                source_document_id="document_current_a",
                page=2,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "C Another Former Synthetic GmbH EUR 10.000,00 EUR 10.000,00"
                ),
            ),
            SyntheticSegment(
                source_file="synthetic-register-b.txt",
                source_document_id="document_current_b",
                page=1,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Independent Current Synthetic GmbH EUR 20.000,00 EUR 20.000,00\n"
                    "SUMMEN EUR 20.000,00 EUR 20.000,00"
                ),
            ),
        ]

        entries = extract_shareholder_contributions_details(segments)

        self.assertEqual(
            [(entry.name, entry.source_document_id) for entry in entries],
            [
                ("Current Owner Synthetic GmbH", "document_current_a"),
                ("Independent Current Synthetic GmbH", "document_current_b"),
            ],
        )

    def test_labeled_amounts_override_terminal_paid_value(self):
        row = (
            "A Sample Owner GmbH übernimmt eine Stammeinlage von EUR 35.000,00; "
            "hierauf geleistet EUR 10.000,00."
        )

        parsed = parse_contribution_line_amounts(row)
        subscribed = parse_contribution_line_amount(row)

        self.assertEqual(parsed.subscribed_amount.amount, Decimal("35000.00"))
        self.assertEqual(parsed.paid_amount.amount, Decimal("10000.00"))
        self.assertEqual(subscribed.amount, Decimal("35000.00"))

    def test_formation_clause_parses_inverted_paid_label_word_order(self):
        parsed = parse_contribution_line_amounts(
            "Morgan Example übernimmt eine Stammeinlage von EUR 35.000,00 und "
            "leistet hierauf eine bare Einzahlung von EUR 10.000,00."
        )

        self.assertEqual(parsed.subscribed_amount.amount, Decimal("35000.00"))
        self.assertEqual(parsed.paid_amount.amount, Decimal("10000.00"))

    def test_consecutive_ordered_money_lines_complete_one_holder_row(self):
        segments = [
            SyntheticSegment(
                source_file="synthetic-multiline-paid-capital.txt",
                page=3,
                text=(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Sample Owner GmbH\n"
                    "EUR 35.000,00\n"
                    "EUR 10.000,00\n"
                    "STAMMKAPITAL EUR 35.000,00"
                ),
            )
        ]

        entries = extract_shareholder_contributions_details(segments)

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].amount, Decimal("35000.00"))
        self.assertEqual(entries[0].paid_amount, Decimal("10000.00"))

    def test_dotted_leader_money_lines_complete_ordered_paid_cells(self):
        entries = extract_shareholder_contributions_details(
            [
                SyntheticSegment(
                    source_file="synthetic-scanned-table.txt",
                    page=2,
                    text=(
                        "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                        "A Northwind Synthetic GmbH\n"
                        "1 ........................ EUR 12.000,00\n"
                        "1 ........................ EUR 12.000,00\n"
                        "STAMMKAPITAL EUR 12.000,00"
                    ),
                )
            ]
        )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].amount, Decimal("12000.00"))
        self.assertEqual(entries[0].paid_amount, Decimal("12000.00"))

    def test_unmarked_shareholder_row_is_not_consumed_as_prior_paid_cell(self):
        entries = extract_shareholder_contributions_details(
            [
                SyntheticSegment(
                    source_file="synthetic-consecutive-shareholders.txt",
                    page=2,
                    text=(
                        "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                        "Northwind Synthetic GmbH EUR 7.000,00\n"
                        "Contoso Synthetic GmbH EUR 3.000,00\n"
                        "STAMMKAPITAL EUR 10.000,00"
                    ),
                )
            ]
        )

        self.assertEqual(len(entries), 2)
        self.assertEqual(
            [(entry.name, entry.amount, entry.paid_amount) for entry in entries],
            [
                ("Northwind Synthetic GmbH", Decimal("7000.00"), None),
                ("Contoso Synthetic GmbH", Decimal("3000.00"), None),
            ],
        )

    def test_paid_amount_does_not_reduce_ownership_percentage(self):
        decisions = compute_share_percentage_decisions(
            Decimal("35000.00"),
            [
                {
                    "name": "Sample Owner GmbH",
                    "amount": Decimal("35000.00"),
                    "paid_amount": Decimal("10000.00"),
                    "currency": "EUR",
                }
            ],
        )

        self.assertEqual(decisions["sample owner gmbh"].percent, Decimal("100.0000"))

    def test_paid_amount_survives_coercion_and_public_serialization(self):
        entries = coerce_contribution_entries(
            [
                {
                    "name": "Sample Owner GmbH",
                    "amount": "35.000,00",
                    "paid_amount": "17.500,00",
                    "currency": "EUR",
                    "evidence_text": "synthetic structured row",
                }
            ]
        )

        payload = contribution_to_public_dict(entries[0])

        self.assertEqual(payload["amount"], 35000.0)
        self.assertEqual(payload["paid_amount"], 17500.0)

    def test_external_overpaid_value_is_rejected_during_coercion(self):
        entries = coerce_contribution_entries(
            [
                {
                    "name": "Sample Owner GmbH",
                    "amount": "10.000,00",
                    "paid_amount": "12.000,00",
                    "currency": "EUR",
                    "evidence_text": "Synthetic structured row",
                }
            ]
        )

        self.assertEqual(entries[0].amount, Decimal("10000.00"))
        self.assertIsNone(entries[0].paid_amount)
        self.assertIn("rejected_incompatible_paid_amount", entries[0].decision_trace)

    def test_duplicate_rows_coalesce_complementary_paid_amount(self):
        coalesced = _coalesce_contribution_entries(
            [
                {
                    "name": "Sample Owner GmbH",
                    "amount": Decimal("35000.00"),
                    "paid_amount": None,
                    "currency": "EUR",
                },
                {
                    "name": "Sample Owner GmbH",
                    "amount": Decimal("35000.00"),
                    "paid_amount": Decimal("17500.00"),
                    "currency": "EUR",
                },
            ]
        )

        self.assertEqual(len(coalesced), 1)
        self.assertEqual(coalesced[0].paid_amount, Decimal("17500.00"))

    def test_unlabeled_two_amount_row_is_not_guessed(self):
        parsed = parse_contribution_line_amounts(
            "A Sample Owner GmbH EUR 35.000,00 EUR 17.500,00"
        )

        self.assertIsNone(parsed.subscribed_amount)
        self.assertIsNone(parsed.paid_amount)
        self.assertIn("ambiguous_unlabeled_money_cells", parsed.decision_trace)

    def test_paid_amount_above_subscription_is_rejected_without_changing_subscription(self):
        parsed = parse_contribution_line_amounts(
            "A Sample Owner GmbH Stammeinlage EUR 10.000,00; "
            "hierauf geleistet EUR 12.000,00"
        )

        self.assertEqual(parsed.subscribed_amount.amount, Decimal("10000.00"))
        self.assertIsNone(parsed.paid_amount)
        self.assertIn("rejected_incompatible_paid_amount", parsed.decision_trace)

    def test_stateful_rows_never_join_two_source_documents(self):
        entries = extract_shareholder_contributions_details(
            [
                SyntheticSegment(
                    source_file="synthetic-a.txt",
                    source_document_id="document-a",
                    page=1,
                    text=(
                        "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                        "A Alice Example"
                    ),
                ),
                SyntheticSegment(
                    source_file="synthetic-b.txt",
                    source_document_id="document-b",
                    page=1,
                    text="EUR 35.000,00",
                ),
            ]
        )

        self.assertEqual(entries, [])


if __name__ == "__main__":
    unittest.main()
