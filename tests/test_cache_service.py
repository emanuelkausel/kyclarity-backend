import unittest
from unittest.mock import patch

from services import cache_service


class ExtractionCacheVersionTests(unittest.TestCase):
    def test_cache_key_changes_at_every_runtime_compatibility_boundary(self):
        payload = {"synthetic": ["stable", 1]}
        version_fields = (
            "CURRENT_RESULT_VERSION",
            "CURRENT_EXTRACTOR_VERSION",
            "CURRENT_RESPONSE_SCHEMA_VERSION",
            "CURRENT_PIPELINE_VERSION",
            "CURRENT_POSTPROCESS_VERSION",
        )
        with patch.multiple(
            cache_service,
            **{field: "synthetic-version-a" for field in version_fields},
        ):
            baseline = cache_service.build_extraction_cache_key(
                cache_scope="synthetic-scope",
                schema_name="SyntheticSchema",
                input_payload=payload,
            )

        for changed_field in version_fields:
            versions = {field: "synthetic-version-a" for field in version_fields}
            versions[changed_field] = "synthetic-version-b"
            with self.subTest(changed_field=changed_field), patch.multiple(
                cache_service,
                **versions,
            ):
                changed = cache_service.build_extraction_cache_key(
                    cache_scope="synthetic-scope",
                    schema_name="SyntheticSchema",
                    input_payload=payload,
                )
                self.assertNotEqual(changed, baseline)


if __name__ == "__main__":
    unittest.main()
