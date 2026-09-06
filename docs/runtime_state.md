## Runtime State

The backend now keeps operator-visible runtime controls in a dedicated
`RuntimeStateStore` layer instead of process-local memory.

### What Is Persisted

Only privacy-safe operational metadata is stored:

- job metadata:
  - `job_id`
  - `client_id`
  - `request_id`
  - non-reversible upload `intent_digest` bound to the caller-defined `job_id`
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

For protocol-v2 jobs, once a result expires, the live row is removed and only a tombstone remains.
It contains `job_id`, owning `client_id`, `request_id`, `intent_digest`, the
original terminal status, and technical create/terminal/expiry timestamps. It
never contains filenames, upload bytes, results, or error details.

### Async Job API Versions

`POST /jobs` and `GET /jobs/{job_id}` are the legacy API. They keep the
server-assigned UUID, request-ID replay, force-reprocess, response shape, and
post-retention `404` behavior used by existing clients. The new identity and
tombstone fields are never added to those legacy responses.

`POST /v2/jobs` requires these request headers:

- `X-Job-ID`: canonical lowercase RFC 4122 UUIDv4 chosen by the caller
- `X-Upload-Intent-Digest`: lowercase 64-character SHA-256 digest of the v1
  ordered upload manifest
- `X-Request-ID`: correlation-only identifier (the Edge normally uses the same
  local UUID)

The backend recomputes the intent digest from the bounded, validated multipart
upload on every `POST`, including live-result and tombstone replays. A body that
does not match the declared digest fails with `409` before any replay `200`/`410`
is returned and without allocating a concurrency slot or spool.
The runtime store atomically binds `(job_id, client_id, digest)` before any spool
or worker dispatch. Identical concurrent or later calls reuse that one job even
when a retry presents a different correlation `X-Request-ID`; responses retain
the original request ID stored with the job. A different owner or digest fails
closed with HTTP `409` and `idempotency_conflict`. Reusing one request ID for a
different job ID also conflicts through the client-scoped request index. Neither
force-reprocess flags nor runtime version changes may delete or replace a
terminal identity.

Every live v2 job response includes `protocol_version: "v2"`. After the live
result expires, an identical `POST` and the corresponding
`GET /v2/jobs/{job_id}` return HTTP `410`, code `job_result_expired`, and the
original terminal status. A UUID that was never created remains HTTP `404`.
The closed 410 envelope is exactly `job_id`, `request_id`, `status`,
`terminal_at`, `result_expires_at`, `tombstone_expires_at`,
`protocol_version`, and `error`. All timestamps are the original UTC lifecycle
deadlines: repeated reads never re-anchor them. The error uses the original
request ID plus only the fixed `job_result_expired` code/message and
`retryable: false`. It never returns the old result, file list, or raw terminal
error. Conflicts use the closed `error` envelope with the fixed
`idempotency_conflict` code and message.
An internal upload reservation is never presented as an accepted queued job:
while its short lease is active, `GET` returns retryable HTTP `503`; after an
unfinished lease is released or expires, `GET` returns `404`, which safely
authorizes the Edge to repeat the same UUID/digest `POST`.
An abandoned, never-activated reservation retains only technical identity
metadata and is itself bounded by the same 7200-second replay horizon.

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

In local development, `auto` prefers Redis when `RUNTIME_STATE_REDIS_URL` or
`REDIS_URL` is configured and falls back to SQLite otherwise. Production-like
startup requires explicit Redis runtime-state and spool backends plus an
external worker; it does not silently accept local fallbacks.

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

The dedicated worker starts each extraction in a fresh `spawn` child process.
Timeout, claim loss, cancellation, and shutdown terminate (and, if necessary,
kill) the child process group and reap it before the worker continues. `SIGTERM`
and `SIGINT` trigger a controlled worker shutdown.

The worker publishes a shared, identifier-free heartbeat independently of job
duration. Operational readiness exposes only aggregate state (`configured`,
`active`, heartbeat age/status). Housekeeping readiness likewise contains only
age, bounded scan/removal counters, and whether cleanup has deferred backlog;
vault/cron readiness belongs to the Edge deployment rather than this service.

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

At worker startup and between claims, a bounded housekeeping pass removes
expired spool entries and physically purges expired SQLite job/tombstone rows;
it does not depend on an API request. Filesystem traversal rejects a symlinked
root, never follows child symlinks, caps entries and monotonic runtime per pass,
and reads blobs in bounded chunks under the upload/file-total limits. Claiming a
job atomically extends its spool expiry through the processing/reclaim reserve.

Production-like startup fails closed unless all of the following hold:

- execution uses an enabled external worker;
- runtime state and spool are explicitly configured as Redis with URLs;
- `0 < JOB_CLAIM_HEARTBEAT_SECONDS < JOB_CLAIM_TTL_SECONDS`;
- claim TTL covers processing timeout plus `JOB_CLAIM_EXPIRY_RESERVE_SECONDS`;
- spool TTL exceeds processing timeout plus `JOB_SPOOL_EXPIRY_RESERVE_SECONDS`;
- Redis connect/read and worker store-I/O deadlines are finite and positive;
- `JOB_WORKER_STORE_IO_TIMEOUT_SECONDS` covers both Redis socket deadlines,
  while claim TTL covers a heartbeat interval plus one bounded store call.

The defaults are `REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS=2`,
`REDIS_SOCKET_TIMEOUT_SECONDS=5`, and
`JOB_WORKER_STORE_IO_TIMEOUT_SECONDS=10`. Every worker runtime/spool operation
runs off the event loop behind that worker deadline. A slow or unavailable
store therefore cannot pause the extraction-child deadline or worker liveness;
ownership is revalidated after spool preparation and immediately before the
child starts.

Protocol v2 additionally publishes a fixed 900-second maximum processing window
and a fixed 1800-second minimum spool-validity window in health readiness. A
configured runtime outside those bounds fails production startup and is reported
as protocol-degraded so the Edge 900/1800-second contract cannot silently drift.

Local development may still opt into embedded, filesystem, or SQLite modes.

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

- protocol-v2 completed results remain available for exactly 900 seconds
- protocol-v2 failed, timed-out, and interrupted results remain available for
  exactly 300 seconds
- a minimal protocol-v2 terminal tombstone remains for exactly 7200 seconds
  from the original terminal timestamp
- these values are code-fixed wire semantics, not environment overrides; 7200
  seconds covers the 3300-second client replay window plus a 900-second reserve
- request-id uniqueness remains bound for the tombstone horizon; the
  independently stored payload-free tombstone prevents terminal identity reuse
- rate-limit buckets expire automatically
- daily quota counters expire at the next UTC midnight
- concurrency slots use TTLs so orphaned workers do not block a client forever
- upstream health metadata uses a short TTL and is intentionally lightweight

### Failure Behavior

The backend does not silently drop into insecure local memory behavior when the
configured runtime store is unavailable.

- startup fails if the configured store cannot be reached
- startup fails if fixed v2 protocol/upload constants no longer match the
  published contract
- rate-limit, quota, and concurrency enforcement fail closed with `503`
- job endpoints return `503` when durable state is unavailable
- slot-release failures are swallowed only after the terminal job state was
  already persisted, because the client-visible request must not be rewritten at
  that point

### Operational Notes

- Redis mode is the production-ready multi-instance option.
- SQLite transactions are restart-safe and serialize local multi-process
  reservations on one shared database file. Redis is still required when
  independent service instances do not share that file.
- Startup leaves reserving, queued, and processing records untouched; expired
  leases are recovered only by the atomic reservation/claim paths, so a rolling
  restart cannot revoke another worker's live claim or concurrency slot.
- Terminal worker writes compare the stored claim owner in the same transaction
  as the result and tombstone. A worker that lost its lease cannot overwrite or
  clean up its successor's job.
- The local SQLite file is intentionally ignored via `.gitignore`.
- In `external` mode, jobs remain `queued` until a worker process is running.
- Redis spool mode is the preferred option when API and worker do not share a
  filesystem.
- Filesystem spool mode remains host-local by design.
- the admin-only `/health/upstreams` response reports the non-sensitive v2
  protocol version and fixed retention lifetimes for deployment verification;
  it also reports shared-state worker liveness and aggregate housekeeping
  recency/counters (never worker, job, client, or spool identifiers)
- in external-worker mode, readiness is degraded unless both the worker
  heartbeat and the last successful bounded housekeeping cycle are current;
  vault and cron readiness are owned by the Edge deployment and are not
  inferred by the backend

### Mandatory real-document staging gate

Synthetic offline tests prove POST/claim/spawn/terminal-GET transport and
failure isolation, but they do not substitute for the private real-document
corpus of six private PDFs with a total of 41 business assertions. The normal
local gate does not perform a live run. Before production promotion, the actual
transport test remains a pre-deployment gate and must send those six PDFs
through deployed protocol v2 (`POST /v2/jobs`, external Redis-backed worker
claim/processing, then `GET /v2/jobs/{job_id}`), with live provider access only
in the approved private environment. The gate must evaluate all 41 assertions
and confirm terminal status/result shape, timeout/retention behavior, no raw
identifiers or document content in logs, and cleanup of temporary spool data.
