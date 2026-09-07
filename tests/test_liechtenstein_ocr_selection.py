from __future__ import annotations

import unittest
from unittest.mock import patch

from parsers.corporate_sections import parse_liechtenstein_ownerships
from services.ingestion_service import (
    _select_structurally_complete_liechtenstein_ocr_candidate,
    extract_text_with_ocr,
    normalize_layout_text,
)


SYNTHETIC_VALID_DEFAULT = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz |
| 1 Aurora Labor Synthetic GmbH | Musterort |
Stammkapital | Stammeinlage | Gesellschafter/in
CHF 10.000 | CHF 10.000 | Northstar Holding Synthetic GmbH
DEFAULT_CANDIDATE_SENTINEL
"""

SYNTHETIC_VALID_PSM6 = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz |
| 1 Aurora Labor Synthetic GmbH | Musterort |
Stammkapital | Stammeinlage | Gesellschafter/in
CHF 10.000 | CHF 10.000 | Northstar Holding Synthetic GmbH
PSM6_CANDIDATE_SENTINEL
"""

SYNTHETIC_MISSING_OWNER_HEADER = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz |
| 1 Aurora Labor Synthetic GmbH | Musterort |
Stammkapital | Stammeinlage | Repräsentanz
CHF 10.000 | CHF 10.000 | Northstar Holding Synthetic GmbH
MALFORMED_CANDIDATE_SENTINEL
"""

SYNTHETIC_HEADER_WITHOUT_ROW = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz |
| 1 Aurora Labor Synthetic GmbH | Musterort |
Stammkapital | Stammeinlage | Gesellschafter/in
"""

SYNTHETIC_LOW_RESOLUTION = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz |
| 1 Aurora Labor Synthetic GmbH | Musterort |
Stammkapital CHF 10.000
LOW_RESOLUTION_ONLY_SENTINEL
"""

SYNTHETIC_COMPANY_ONLY_IN_FOREIGN_COLUMN = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz | Revisionsstelle |
| unlesbar | Musterort | Polaris Synthetic AG |
Stammkapital | Stammeinlage | Gesellschafter/in
CHF 10.000 | CHF 10.000 | Northstar Holding Synthetic GmbH
"""

SYNTHETIC_LOW_RES_WITH_ROLE = """
SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT
Amt für Justiz Liechtenstein
FL-0002.333.444-5
| 1 Firma | Sitz |
| 1 Aurora Labor Synthetic GmbH | Musterort |
GESCHÄFTSFÜHRER
D Avery Synthetic
1 vertritt seit 02.02.2020 selbständig
"""


class _SyntheticImage:
    def convert(self, _mode: str):
        return self


class LiechtensteinOcrCandidateSelectionTests(unittest.TestCase):
    def test_selects_a_whole_structurally_complete_candidate(self) -> None:
        selected = _select_structurally_complete_liechtenstein_ocr_candidate(
            [SYNTHETIC_MISSING_OWNER_HEADER, SYNTHETIC_VALID_PSM6],
            filename="synthetic-li-register.pdf",
            page_number=1,
        )

        self.assertEqual(selected, normalize_layout_text(SYNTHETIC_VALID_PSM6))
        self.assertIn("PSM6_CANDIDATE_SENTINEL", selected)
        self.assertNotIn("MALFORMED_CANDIDATE_SENTINEL", selected)

    def test_rejects_headers_without_coherent_parser_facts(self) -> None:
        selected = _select_structurally_complete_liechtenstein_ocr_candidate(
            [SYNTHETIC_HEADER_WITHOUT_ROW],
            filename="synthetic-li-register.pdf",
            page_number=1,
        )

        self.assertIsNone(selected)

    def test_returns_none_when_every_candidate_lacks_a_required_header(self) -> None:
        selected = _select_structurally_complete_liechtenstein_ocr_candidate(
            [SYNTHETIC_MISSING_OWNER_HEADER],
            filename="synthetic-li-register.pdf",
            page_number=1,
        )

        self.assertIsNone(selected)

    def test_rejects_company_from_a_non_firma_grid_column(self) -> None:
        selected = _select_structurally_complete_liechtenstein_ocr_candidate(
            [SYNTHETIC_COMPANY_ONLY_IN_FOREIGN_COLUMN],
            filename="synthetic-li-register.pdf",
            page_number=1,
        )

        self.assertIsNone(selected)

    def test_scoped_grid_enrichment_preserves_a_parseable_register_role(self) -> None:
        selected = _select_structurally_complete_liechtenstein_ocr_candidate(
            [SYNTHETIC_VALID_PSM6],
            filename="synthetic-li-register.pdf",
            page_number=1,
            original_text=SYNTHETIC_LOW_RES_WITH_ROLE,
        )

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertIn("GESCHÄFTSFÜHRER", selected)
        self.assertIn("Northstar Holding Synthetic GmbH", selected)
        ambiguities: list[str] = []
        ownerships = parse_liechtenstein_ownerships(
            [
                type(
                    "SyntheticSegment",
                    (),
                    {"text": selected, "page": 1, "source_file": "synthetic-li-register.pdf"},
                )()
            ],
            ambiguities=ambiguities,
        )
        self.assertEqual(len(ownerships), 1)
        self.assertEqual(ambiguities, [])

    def test_ocr_retry_does_not_unconditionally_replace_valid_default_with_psm4(self) -> None:
        image = _SyntheticImage()
        with patch(
            "services.ingestion_service.convert_from_bytes",
            return_value=[image],
        ) as render, patch(
            "services.ingestion_service._extract_image_ocr_text",
            return_value=SYNTHETIC_LOW_RESOLUTION,
        ), patch(
            "services.ingestion_service.pytesseract.image_to_string",
            side_effect=[
                SYNTHETIC_VALID_DEFAULT,
                SYNTHETIC_MISSING_OWNER_HEADER,
                SYNTHETIC_VALID_PSM6,
            ],
        ) as tesseract:
            segments = extract_text_with_ocr(
                b"synthetic-pdf-bytes",
                "synthetic-li-register.pdf",
                pages=[1],
            )

        self.assertEqual(render.call_count, 2)
        self.assertEqual(tesseract.call_count, 1)
        self.assertEqual(len(segments), 1)
        self.assertEqual(
            segments[0].text,
            normalize_layout_text(SYNTHETIC_VALID_DEFAULT),
        )
        self.assertIn("DEFAULT_CANDIDATE_SENTINEL", segments[0].text)
        self.assertNotIn("MALFORMED_CANDIDATE_SENTINEL", segments[0].text)
        self.assertNotIn("LOW_RESOLUTION_ONLY_SENTINEL", segments[0].text)
        ambiguities: list[str] = []
        ownerships = parse_liechtenstein_ownerships(
            segments,
            ambiguities=ambiguities,
        )
        self.assertEqual(len(ownerships), 1)
        self.assertEqual(float(ownerships[0].ownership_percent or 0), 100.0)
        self.assertEqual(ambiguities, [])

    def test_ocr_retry_keeps_original_text_when_no_candidate_is_complete(self) -> None:
        image = _SyntheticImage()
        with patch(
            "services.ingestion_service.convert_from_bytes",
            return_value=[image],
        ), patch(
            "services.ingestion_service._extract_image_ocr_text",
            return_value=SYNTHETIC_LOW_RESOLUTION,
        ), patch(
            "services.ingestion_service.pytesseract.image_to_string",
            side_effect=[
                SYNTHETIC_MISSING_OWNER_HEADER,
                SYNTHETIC_HEADER_WITHOUT_ROW,
                SYNTHETIC_MISSING_OWNER_HEADER,
            ],
        ):
            segments = extract_text_with_ocr(
                b"synthetic-pdf-bytes",
                "synthetic-li-register.pdf",
                pages=[1],
            )

        self.assertEqual(len(segments), 1)
        self.assertEqual(
            segments[0].text,
            normalize_layout_text(SYNTHETIC_LOW_RESOLUTION),
        )
        ambiguities: list[str] = []
        self.assertEqual(
            parse_liechtenstein_ownerships(
                segments,
                ambiguities=ambiguities,
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
