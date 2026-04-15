# Git History Remediation

This repository underwent a history rewrite to remove previously committed
privacy-sensitive artifacts such as local secret files and historical fixture
manifests that referenced real or real-looking identity and registry documents.

## Purged History Paths

- `.env`
- `tests/fixtures/input_file_cases.json` (historical sensitive versions only; a
  new synthetic-only manifest was re-added after the rewrite)
- `.DS_Store`
- `__pycache__/main.cpython-311.pyc`
- `__pycache__/main.cpython-312.pyc`

## Required Follow-Up After the Rewrite

1. Force-push the rewritten branch and any rewritten remote-tracking refs.
2. Close or rebase open branches that still point to pre-rewrite commits.
3. Ask teammates to refresh local clones:
   `git fetch --all --prune` and `git reset --hard origin/main`,
   or reclone if there is any doubt.
4. Clear cached CI workspaces, deployment build caches, and any internal mirrors
   that may still retain pre-rewrite objects.
5. Treat forks, backups, downloaded archives, and previously cloned copies as
   potentially still containing the removed data until they are refreshed or
   deleted.
6. Rotate any secrets that ever appeared in `.env`.

## Going Forward

- Only sanitized or synthetic fixtures may live in git.
- Raw documents, extracted outputs, debug dumps, and local secret files must
  stay outside git.
- Run `python3 scripts/check_repo_hygiene.py` before pushing repository changes.
