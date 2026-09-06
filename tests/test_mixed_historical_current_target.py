"""Synthetic regression for current/historical facts grouped to one target."""

from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from api.response_schemas import ExtractionResultContract
from config.runtime import UploadedFilePayload
from services.extraction_service import extract_payload_from_uploads


FORMATION_TEXT = """ERRICHTUNGSERKLÄRUNG
FN 800001 x
Die Firma der Gesellschaft lautet Synthetic Merge Target GmbH.
SITZ
Musterstadt
Das Stammkapital beträgt EUR 10.000,00.
Alleingesellschafterin ist Historic Synthetic Person und übernimmt die gesamte Stammeinlage von EUR 10.000,00.
"""

CURRENT_REGISTER_TEXT = """FIRMENBUCH
FN 800001 x
FIRMA
Synthetic Merge Target GmbH
RECHTSFORM
Gesellschaft mit beschränkter Haftung
KAPITAL
EUR 10.000,00
GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET
A Current Synthetic Person EUR 10.000,00 EUR 10.000,00
STICHTAG
01.09.2026
"""


class MixedHistoricalCurrentTargetTests(unittest.IsolatedAsyncioTestCase):
    async def test_historical_ownership_stays_in_graph_but_not_current_ubo(self) -> None:
        uploads = [
            UploadedFilePayload(
                filename="synthetic-deed.txt",
                content_type="text/plain",
                raw=FORMATION_TEXT.encode("utf-8"),
            ),
            UploadedFilePayload(
                filename="synthetic-register.txt",
                content_type="text/plain",
                raw=CURRENT_REGISTER_TEXT.encode("utf-8"),
            ),
        ]
        denied_async = AsyncMock(side_effect=AssertionError("external provider must stay offline"))
        denied_sync = Mock(side_effect=AssertionError("external provider must stay offline"))
        registry_gate = AsyncMock(side_effect=lambda payload: payload)

        with (
            patch("services.extraction_service.process_single_document_call", new=denied_async),
            patch("services.extraction_service.process_chunked_document_call", new=denied_async),
            patch("services.extraction_service.execute_structured_extraction_call", new=denied_async),
            patch("services.extraction_service.llm_process_chunk", new=denied_async),
            patch("services.extraction_service.retry_openai_call", new=denied_async),
            patch("services.extraction_service.call_openai_structured", new=denied_sync),
            patch("services.extraction_service.ensure_upstream_ready", new=denied_sync),
            patch("services.extraction_service.maybe_attach_registry_check", new=registry_gate),
            patch("services.registry.reconciliation.run_austrian_registry_check", new=denied_async),
            patch(
                "services.registry.reconciliation.run_automatic_firmenakte_verification",
                new=denied_async,
            ),
        ):
            payload = await extract_payload_from_uploads(uploads)

        ExtractionResultContract.model_validate_json(json.dumps(payload))
        target = payload["corporate_result"]["targets"][0]
        analysis = target["ubo_analysis"]
        self.assertEqual(len(target["source_document_ids"]), 2)
        self.assertNotEqual(analysis["ubo_resolution_status"], "historical_only")
        self.assertEqual(
            [item["person_name"] for item in analysis["ubo_list"]],
            ["Current Synthetic Person"],
        )
        self.assertEqual(analysis["resolved_direct_ownership_percent"], 100.0)
        self.assertEqual(analysis["resolved_ultimate_ownership_percent"], 100.0)

        ownership_by_source = {
            relationship["source_file"]: relationship["from"]
            for relationship in target["relationships"]
            if relationship["type"] == "owns"
        }
        self.assertEqual(
            ownership_by_source,
            {
                "synthetic-deed.txt": "Historic Synthetic Person",
                "synthetic-register.txt": "Current Synthetic Person",
            },
        )
        registry_gate.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
