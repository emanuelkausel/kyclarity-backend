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

### Job Spool Backends

Queued jobs still need short-lived access to raw upload bytes. Those bytes live
in a separate spool layer and are referenced from job metadata via an opaque
spool reference.

Backends:
- `JOB_SPOOL_BACKEND=redis`
  - production-ready option for separated API/worker deployments
  - uses aggressive TTL and no durable job metadata tables for raw bytes
- `JOB_SPOOL_BACKEND=filesystem`
  - simple local default under `JOB_SPOOL_DIR`
- `JOB_SPOOL_BACKEND=sqlite`
  - restart-safe local/dev fallback when a filesystem spool is inconvenient

Examples:

```bash
JOB_SPOOL_BACKEND=redis
JOB_SPOOL_REDIS_URL=redis://localhost:6379/1
JOB_WORKER_MODE=external
```

```bash
JOB_SPOOL_BACKEND=filesystem
JOB_SPOOL_DIR=/tmp/kyclarity-job-spool
JOB_WORKER_MODE=embedded
```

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
- Redis spool mode is the preferred option when API and worker do not share a
  filesystem.
- Filesystem spool mode remains host-local by design.
