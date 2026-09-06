"""Run the dedicated background job worker.

This process is the production counterpart to the API server:
- the API enqueues jobs into the durable runtime store
- the worker claims queued jobs, loads the short-lived shared spool, and
  persists terminal metadata

Production startup requires explicit Redis runtime-state and spool backends.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.job_worker import main


if __name__ == "__main__":
    raise SystemExit(main())
