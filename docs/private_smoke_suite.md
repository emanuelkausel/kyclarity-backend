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

## Case Taxonomy

Every private case should define a small, stable metadata block:

- `case_id`
- `category`
- `tier`
  - `baseline`: release-blocking if the case regresses
  - `stretch`: informational or known-hard, visible but not release-blocking by default
- `requires_upstream`
  - `true` only when the case needs a configured `OPENAI_API_KEY` to be meaningful
- `description`
- `why`
  - one sentence describing the real failure mode or production risk the case covers

Use categories that reflect real production failure clusters, not ad hoc filenames.
Examples:

- `clean_register_scan`
- `noisy_register_scan`
- `mixed_corporate_identity`
- `identity_document`
- `ownership_role_register`
- `target_entity_ambiguity`
- `organigram_structure`
- `residency_or_personal_status`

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
      "case_id": "synthetic_register_scan",
      "category": "noisy_register_scan",
      "tier": "baseline",
      "why": "Catches OCR-driven company/person confusion and broken ownership endpoint resolution.",
      "description": "Scanned Austrian register excerpt",
      "fixtures": [
        {
          "path": "documents/synthetic_register_scan.pdf",
          "content_type": "application/pdf"
        }
      ],
      "expectations": {
        "document_result_type": "corporate",
        "target_entity": "Synthetic Workshop Operations GmbH",
        "entities": [
          { "type": "company", "name": "Synthetic Workshop Operations GmbH" },
          { "type": "company", "name": "Synthetic Alpha Holdings GmbH" },
          { "type": "company", "name": "Synthetic Film Holdings GmbH" },
          { "type": "person", "name": "Morgan Example" }
        ],
        "relationships": [
          {
            "type": "owns",
            "from": "Synthetic Alpha Holdings GmbH",
            "to": "Synthetic Workshop Operations GmbH"
          }
        ],
        "ubos": [
          { "person_name": "Morgan Example", "is_fallback_ubo": false }
        ],
        "forbidden_entities": [
          { "type": "person", "name": "Synthetic Alpha Holdings GmbH" }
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
- `release_blocker: false`
  Override the default release-gate behaviour. By default, all `baseline` cases
  are release-blocking and all `stretch` cases are informational.

## Expectations

Keep expectations explicit but not brittle. Good private smoke checks are:

- `document_result_type`
- `required_sections`
  - for example `["corporate_result", "identity_result"]` on mixed uploads
- `target_entity`
- key `entities`
- key `relationships`
- key `ubos`
- `minimum_entity_count`
- `minimum_relationship_count`
- `minimum_ubo_count`
- `forbidden_entities`
- `forbidden_relationships`

Prefer a few meaningful assertions over a full copied payload.

## Running

Run the default private dataset:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py
```

This default run includes only locally stable baseline cases.
By default it runs all local non-upstream cases, including `stretch` cases, but
only `baseline` failures make the suite release-blocking.

Include cases that require upstream extraction:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py --include-upstream-required
```

Run one case:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py --case fmw_register_scan
```

Run one category or tier:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py --category noisy_register_scan
./venv/bin/python scripts/run_private_smoke_suite.py --tier baseline
```

List case metadata without running extraction:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py --list-cases
```

Write a local machine-readable summary:

```bash
./venv/bin/python scripts/run_private_smoke_suite.py \
  --write-summary private_smoke_results/latest.json
```

Run a stable sequential release check that executes the local baseline first
and then each upstream-required case one by one:

```bash
./venv/bin/python scripts/run_private_release_check.py \
  --include-upstream-required \
  --write-summary private_smoke_results/release_check.json
```

This wrapper is the preferred release-readiness command for real private
documents because it avoids relying on one very long multimodal batch process.

## Output and Privacy

The runner intentionally prints only:

- case IDs
- category / tier / blocking / upstream flags
- pass/fail
- failure categories
- failed check types
- upstream availability state and coarse failure type
- aggregate counts
- result classification (`pass`, `content_fail`, `availability_fail`, `inconclusive`)
- degraded / retry-used signals

It does not print raw document text, full extracted payloads, or per-entity
diffs. Keep any written summaries in ignored local directories.

See also: [upstream_robustness.md](./upstream_robustness.md) for the upstream
failure taxonomy and degraded-outcome model used by the smoke and release
checks.

## Recommended Workflow

1. Run the public synthetic eval harness for every code change.
2. Run the private smoke suite default baseline for parser-first, deterministic, and known local stretch regressions.
3. Treat `release_ready=true` as the minimum bar for release from the private smoke layer.
4. Run `--include-upstream-required` only when a valid `OPENAI_API_KEY` is configured and you want product-near coverage for harder scan/structure cases.
5. If a real private case fails:
   - fix the issue
   - add a synthetic regression case to the public eval suite
   - keep the private case as a smoke test outside git

## Release-Gate Semantics

- `baseline` cases are the required-pass private readiness set.
- `stretch` cases stay visible and should be improved, but they do not block a
  release by default.
- `requires_upstream` cases are excluded from the default local run so missing
  local API credentials do not make the whole suite unusable.
- If a case fails because OpenAI could not be reached, the suite reports
  `upstream_unavailable` separately from content regression checks.
- A "green enough" private smoke run means:
  - all selected `baseline` cases passed
  - no regression in the specific categories you touched
  - any failing `stretch` cases are understood and accepted explicitly

## Recommended Release Check

For a practical local release signal:

1. Run the default public synthetic evals.
2. Run the default private smoke baseline.
3. Run the sequential private release check with `--include-upstream-required`
   if your changes touch OCR-heavy or multimodal extraction paths.

Use the sequential release check as the primary operator command because it
keeps the final result stable even when individual upstream-required cases are
slow.
