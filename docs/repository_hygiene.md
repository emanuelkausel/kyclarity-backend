# Repository Hygiene

This repository must not contain real or real-looking customer, identity, or corporate registry data.

## Allowed in Git

- Source code
- Synthetic test fixtures under `tests/fixtures/`
- Small text fixtures that use clearly synthetic names, addresses, IDs, and document text

## Never Commit

- Raw uploads or local corpora
- PDFs, scans, photos, screenshots, office documents, or OCR dumps
- Extracted JSON payloads with evidence text, source filenames, IDs, addresses, dates of birth, or registry details
- Debug exports, ad hoc reports, and cached model outputs
- `.env` or any other local secret file

## Local Private Test Data

If private document testing is needed, keep those files outside git in a local directory such as `private_test_data/`.
Use the private smoke runner described in [private_smoke_suite.md](/Users/emanuelkausel/kyclarity-backend/docs/private_smoke_suite.md) so real-document checks stay local and privacy-safe.

## Guardrails

- Ignore rules in `.gitignore` block local corpora and generated artifacts.
- `scripts/check_repo_hygiene.py` fails on forbidden document types, forbidden directories, and evidence-rich JSON files.
- `.githooks/pre-commit` and the CI workflow both run the hygiene check.

## History Cleanup

If sensitive content ever reaches git history, deleting it from the working tree
is not enough. Use a repository history rewrite and then follow the operational
cleanup steps in `docs/git_history_remediation.md`, including force-push,
local-clone refresh, CI cache cleanup, and secret rotation where applicable.
