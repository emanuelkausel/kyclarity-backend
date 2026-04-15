"""Run the dedicated background job worker.

This process is the production-friendly counterpart to the API server:
- the API enqueues jobs into the durable runtime store
- the worker claims queued jobs, loads the short-lived local spool, and
  persists terminal metadata

No sensitive payloads are stored in Redis/SQLite; raw files remain only in the
short-lived local spool configured by ``JOB_SPOOL_DIR``.
"""

from services.job_worker import main


if __name__ == "__main__":
    main()
