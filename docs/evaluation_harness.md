# Extraction Evaluation Harness

This repository includes a gold-dataset-based evaluation harness for
extraction quality. It runs sanitized or synthetic fixtures through the
production-faithful extraction payload path and compares the normalized result
against explicit expectations.

## What It Measures

- Entity extraction precision/recall
- Relationship extraction precision/recall
- Ownership percentage accuracy with tolerance-based comparison
- Target entity accuracy
- UBO precision/recall
- Output validity checks
- Output stability across repeated runs

## Dataset Format

Dataset file: `evals/datasets/extraction_quality_v1.json`

Each case includes:

- `case_id`: stable identifier for local runs and CI targeting
- `description`: short product-oriented explanation
- `fixtures`: one or more synthetic input files with path and content type
- `metadata`: optional jurisdiction/document metadata for maintainers
- `expectations.target_entity`: expected resolved target company/foundation/trust or `null`
- `expectations.entities`: expected product-level entities to find
- `expectations.relationships`: expected product-level edges to find
- `expectations.ubos`: expected deterministic UBO outputs
- `ownership_tolerance_pct`: optional per-case percent tolerance override
- `ignore_predicted_entity_types` / `ignore_predicted_relationship_types`: optional
  filters for low-value extras that should not dominate a case

The format is JSON so it stays easy to diff in git and can be consumed without
extra dependencies.

## Running Evals

Run the full dataset:

```bash
./venv/bin/python scripts/run_extraction_evals.py
```

Run a single case:

```bash
./venv/bin/python scripts/run_extraction_evals.py --case capital_company_ownership
```

Emit JSON for CI or machine-readable tooling:

```bash
./venv/bin/python scripts/run_extraction_evals.py --json
```

Skip the repeated stability pass:

```bash
./venv/bin/python scripts/run_extraction_evals.py --no-stability-check
```

The command exits nonzero when one or more cases fail.

For real-document smoke checks that must stay outside git, use the private
runner documented in [private_smoke_suite.md](/Users/emanuelkausel/kyclarity-backend/docs/private_smoke_suite.md).

## Adding a New Case

1. Add a sanitized or synthetic fixture under `evals/fixtures/inputs/`.
2. Add a new case entry to `evals/datasets/extraction_quality_v1.json`.
3. Keep expectations focused on product-relevant outputs:
   target entity, entities, ownership edges, and UBOs.
4. Prefer exact expectations over broad snapshots.
5. Run the harness locally and inspect any failures before updating the gold data.

## Accuracy Workflow

1. Run the full dataset and sort failures by `failure_categories`.
2. Expand the gold data only with synthetic fixtures that capture a real
   product-level weakness.
3. Fix the highest-value deterministic failure first instead of loosening the
   matcher.
4. Re-run the full dataset and compare the aggregate metrics before updating
   the gold expectations.
5. Only change a gold expectation when the intended product behavior itself was
   wrong or underspecified.

The current `v2` dataset emphasizes alias dedupe, target resolution,
ownership-percentage attribution, wrapper validity, multilingual legal forms,
mixed-upload separation, and documented fallback-UBO behavior. The multilingual
case still uses targeted ignore lists for low-value address extras so the eval
stays centered on ownership, target resolution, and UBO correctness.
