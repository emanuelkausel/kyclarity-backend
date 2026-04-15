## Runtime State

The backend now keeps operator-visible runtime controls in a dedicated
`RuntimeStateStore` layer instead of process-local memory.

### What Is Persisted

Only privacy-safe operational metadata is stored:

- job metadata:
  - `job_id`
  - `client_id`
  - `request_id`
  - lifecycle status
  - timestamps
  - retry count
  - sanitized terminal error metadata
  - minimized result payload suitable for `/jobs/{id}`
- per-client rate-limit counters
- per-client daily quota counters
- per-client concurrency slots
- lightweight upstream health/circuit metadata

### What Is Not Persisted

The runtime state layer must never persist:

- raw uploads
- OCR text
- prompt bodies
- raw LLM responses
- full debug dumps

Stored job results remain minimized by the existing retention rules so evidence
text and source-file references stay excluded unless explicitly enabled.

### Backends

Production target:
- `RedisRuntimeStateStore`

Local/dev fallback:
- `SQLiteRuntimeStateStore`

Select the backend with:

```bash
RUNTIME_STATE_BACKEND=redis
RUNTIME_STATE_REDIS_URL=redis://localhost:6379/0
```

or:

```bash
RUNTIME_STATE_BACKEND=sqlite
RUNTIME_STATE_SQLITE_PATH=/path/to/.runtime_state.sqlite3
```

`auto` mode prefers Redis when `RUNTIME_STATE_REDIS_URL` or `REDIS_URL` is
configured and falls back to SQLite otherwise.

### Job Execution Modes

Queued job metadata is durable, but actual execution can run in two modes:

- `JOB_WORKER_MODE=embedded`
  - the API process starts a local worker loop
  - useful for local development and tests
- `JOB_WORKER_MODE=external`
  - the API only enqueues jobs
  - a separate worker process must run:

```bash
./venv/bin/python scripts/run_job_worker.py
```

`external` is the production-safer mode because API availability and job
execution are no longer coupled to the same process lifecycle.

### Retention

- terminal job metadata uses the existing job retention TTLs
- request-id idempotency keys use the same bounded retention horizon
- rate-limit buckets expire automatically
- daily quota counters expire at the next UTC midnight
- concurrency slots use TTLs so orphaned workers do not block a client forever
- upstream health metadata uses a short TTL and is intentionally lightweight

### Failure Behavior

The backend does not silently drop into insecure local memory behavior when the
configured runtime store is unavailable.

- startup fails if the configured store cannot be reached
- rate-limit, quota, and concurrency enforcement fail closed with `503`
- job endpoints return `503` when durable state is unavailable
- slot-release failures are swallowed only after the terminal job state was
  already persisted, because the client-visible request must not be rewritten at
  that point

### Operational Notes

- Redis mode is the production-ready multi-instance option.
- SQLite mode is restart-safe for one node and local development, but it is not
  a multi-instance coordination backend.
- The local SQLite file is intentionally ignored via `.gitignore`.
- In `external` mode, jobs remain `queued` until a worker process is running.
- The short-lived spool in `JOB_SPOOL_DIR` is still local filesystem state; it
  keeps raw uploads out of Redis/SQLite but is not a shared blob store.
