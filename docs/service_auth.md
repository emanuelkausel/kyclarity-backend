**Service Auth**
This backend now uses scoped service credentials instead of one global shared key as the primary trust boundary.

Configure credentials with exactly one of:
- `KYCLARITY_SERVICE_CREDENTIALS_JSON`
- `KYCLARITY_SERVICE_CREDENTIALS_FILE`

Credential format:
```json
{
  "credentials": [
    {
      "client_id": "extract-client",
      "api_key": "replace-with-secret",
      "enabled": true,
      "scopes": ["extract:run", "jobs:create", "jobs:read"],
      "rate_limit_per_minute": 60,
      "burst_limit": 10,
      "daily_quota": 0,
      "max_concurrent_jobs": 2,
      "created_at": "2026-04-15T00:00:00Z",
      "rotated_at": "2026-04-15T00:00:00Z"
    }
  ]
}
```

Available scopes:
- `extract:run`: synchronous extraction requests
- `jobs:create`: async job submission
- `jobs:read`: read async job state
- `debug:read`: access debug pipeline endpoints
- `admin:ops`: operational endpoints such as `/health/upstreams` and cross-client job visibility

Request controls:
- Per-client token-bucket rate limiting on protected routes
- Optional per-client daily quotas
- Per-client concurrent job cap on `/jobs`
- `429` responses are used for rate, quota, and concurrency limits

Debug/admin hardening:
- `/debug/pipeline` requires `debug:read`
- `DEBUG_ENDPOINTS_ENABLED` must still be true
- `KYCLARITY_DEBUG_TOKEN` remains an optional second operator gate
- `/health/upstreams` requires `admin:ops`

Rotation and revocation:
- Rotate by replacing `api_key` and updating `rotated_at`
- Revoke by setting `enabled` to `false`
- Remove unused credentials instead of leaving dormant broad-scope entries

Legacy compatibility:
- `KYCLARITY_API_KEY` is transitional only
- It is ignored unless `AUTH_LEGACY_SHARED_KEY_ENABLED=true`
- The legacy credential is limited to `extract:run`, `jobs:create`, and `jobs:read`

Privacy-safe audit logging:
- Logs include request ID, client ID, route, auth outcome, response status, and coarse control details
- Logs must not include API keys, uploaded content, prompts, extracted entities, addresses, IDs, or raw document text

Current limitation:
- Rate limits, quotas, and concurrent job tracking are in-memory and therefore single-instance only
- Multi-instance deployments need shared state before limits become globally authoritative
