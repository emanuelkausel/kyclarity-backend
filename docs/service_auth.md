**Service Auth**
This backend now uses scoped service credentials instead of one global shared key as the primary trust boundary.

Production-like environments (`RENDER=true`, `ENV=production`, or `ENV=staging`)
must boot with scoped credentials. Legacy shared-key auth is disabled there by
default and is only available as an explicit transitional break-glass mode.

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

Production default:
- Set `KYCLARITY_SERVICE_CREDENTIALS_JSON` or `KYCLARITY_SERVICE_CREDENTIALS_FILE`
- Do not set `AUTH_LEGACY_SHARED_KEY_ENABLED`
- Startup fails closed if scoped credentials are missing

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
- In production-like environments, legacy auth is rejected by default
- A temporary break-glass override requires both:
  - `AUTH_LEGACY_SHARED_KEY_ENABLED=true`
  - `AUTH_ALLOW_LEGACY_IN_PRODUCTION=true`

Operational verification:
- `/health/upstreams` now includes an `auth` section for admin clients
- Check `configured_auth_modes`, `legacy_enabled`, and `counters`
- Production cutover is complete when `legacy_enabled=false` and no `legacy_shared_key.*` counters appear

Rotation / revocation workflow:
1. Add or update the scoped client credential payload
2. Deploy the new config
3. Move callers to the new client key
4. Verify only `scoped_api_key.*` counters increase
5. Disable or remove the old credential entry

Privacy-safe audit logging:
- Logs include request ID, client ID, route, auth outcome, response status, and coarse control details
- Logs must not include API keys, uploaded content, prompts, extracted entities, addresses, IDs, or raw document text

Current limitation:
- Rate limits, quotas, and concurrent job tracking are in-memory and therefore single-instance only
- Multi-instance deployments need shared state before limits become globally authoritative
- Transitional legacy code still exists for explicit non-production or break-glass usage, but production should operate with scoped credentials only
