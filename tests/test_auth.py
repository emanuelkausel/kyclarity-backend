import io
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import main


async def fake_llm_process_chunk(_chunk_text):
    return {"entities": [], "relationships": []}


async def fake_llm_final_ubo(_entities, _relationships):
    return {"entities": [], "relationships": [], "ubo_analysis": {}}


class ExtractAuthTests(unittest.TestCase):
    def setUp(self):
        os.environ["KYCLARITY_API_KEY"] = "test-secret"
        self.client = TestClient(main.app)
        self.patches = [
            patch.object(main, "extract_text_from_generic_bytes", lambda *_: "hello world"),
            patch.object(main, "llm_process_chunk", fake_llm_process_chunk),
            patch.object(main, "llm_final_ubo", fake_llm_final_ubo),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        os.environ.pop("KYCLARITY_API_KEY", None)

    def _upload(self, headers=None):
        return self.client.post(
            "/extract",
            headers=headers or {},
            files={"files": ("test.txt", io.BytesIO(b"abc"), "text/plain")},
        )

    def test_extract_missing_header_returns_401(self):
        response = self._upload()
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Invalid or missing API key")

    def test_extract_wrong_key_returns_401(self):
        response = self._upload(headers={"X-API-Key": "wrong-secret"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Invalid or missing API key")

    def test_extract_accepts_x_api_key(self):
        response = self._upload(headers={"X-API-Key": "test-secret"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("json", response.json())

    def test_extract_accepts_bearer_auth(self):
        response = self._upload(headers={"Authorization": "Bearer test-secret"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("json", response.json())


if __name__ == "__main__":
    unittest.main()
