# Private Real-Document Smoke Suite

Use the public gold eval harness for CI and synthetic regression coverage.
Use the private smoke suite for real or internally approved documents that must
never live in git.

## Purpose

The private smoke suite covers the gap between:

- synthetic repo fixtures that are safe for CI
- real OCR/layout/document failures that only show up on actual files

It is a release and change-validation tool, not a replacement for the public
eval corpus.

## Storage Rules

- Keep private datasets under ignored local paths such as `private_test_data/`.
- Never commit:
  - raw private documents
  - full extracted JSON payloads
  - OCR dumps
  - debug artifacts
  - prompt/model traces
- If a real failure matters long-term, add a synthetic regression case to the
  public eval suite after analysis.

## Dataset Format

Recommended path:

```text
private_test_data/smoke_cases.json
```

Example:

```json
{
  "version": "private_smoke_v1",
  "cases": [
    {
      "case_id": "fmw_register_scan",
      "description": "Scanned Austrian register excerpt",
      "fixtures": [
        {
          "path": "documents/Firmenbuchauszug FMW.pdf",
          "content_type": "application/pdf"
        }
      ],
      "expectations": {
        "target_entity": "Find My Werkstatt GmbH",
        "entities": [
          { "type": "company", "name": "Find My Werkstatt GmbH" },
          { "type": "company", "name": "W1 Omnichannel Marketing GmbH" },
          { "type": "company", "name": "pubbles FilmGesmbH" },
          { "type": "person", "name": "Matthäus Offner" }
        ],
        "relationships": [
          {
            "type": "owns",
            "from": "W1 Omnichannel Marketing GmbH",
            "to": "Find My Werkstatt GmbH"
          }
        ],
        "ubos": [
          { "person_name": "Matthäus Offner", "is_fallback_ubo": false }
        ],
        "forbidden_entities": [
          { "type": "person", "name": "W1 Omnichannel Marketing GmbH" }
        ]
      }
    }
  ]
}
```

Paths may be absolute or relative to the dataset file location.

Optional case fields:

- `requires_upstream: true`
  Mark cases that only produce meaningful results with a configured
  `OPENAI_API_KEY`. These cases are skipped by default in local baseline runs.

## Running

Run the default private dataset:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py
```

This default run includes only locally stable baseline cases.

Include cases that require upstream extraction:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py --include-upstream-required
```

Run one case:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py --case fmw_register_scan
```

Write a local machine-readable summary:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py \
  --write-summary private_smoke_results/latest.json
```

## Output and Privacy

The runner intentionally prints only:

- case IDs
- pass/fail
- failure categories
- aggregate counts

It does not print raw document text, full extracted payloads, or per-entity
diffs. Keep any written summaries in ignored local directories.

## Recommended Workflow

1. Run the public synthetic eval harness for every code change.
2. Run the private smoke suite default baseline for parser-first and deterministic regressions.
3. Run `--include-upstream-required` only when a valid `OPENAI_API_KEY` is configured and you want product-near coverage for harder scan/structure cases.
4. If a real private case fails:
   - fix the issue
   - add a synthetic regression case to the public eval suite
   - keep the private case as a smoke test outside git
