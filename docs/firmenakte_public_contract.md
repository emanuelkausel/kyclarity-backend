# Firmenakte public response contract

The OpenAPI schemas are generated from `RegistryCheckResult` and
`JobStatusResponse`. Firmenakte is a commercial, non-official source.

## Response locations

The manual endpoint returns `RegistryCheckResult` directly from
`POST /registry/at/check`.

A completed corporate-only job contains the same registry result at:

- `result.registry_check`
- `result.corporate_result.registry_check`

A mixed completed job contains it at:

- `result.corporate_result.registry_check`

Frontend code should first inspect `result.registry_check`, then the nested
corporate location. Jobs created before automatic verification, skipped
automatic checks, and non-corporate results may omit both locations.

## Automatic states

- **Not attempted/skipped:** `registry_check` is normally absent. No public
  skip reason exists, and the frontend must not infer one. If a legacy/manual
  object has `automatic_verification_attempted=false`, provider availability is
  not evidence that an automatic lookup occurred.
- **Attempted but unavailable:** `automatic_verification_attempted=true`,
  `registry_check_available=false`, snapshot availability is `unavailable`, a
  safe `failure_classification` is present, and manual review is normally true.
- **Resolved:** all three fact layers are populated as available,
  `unique_company_resolved=true`, policy id is
  `firmenakte_unique_exact_identity_v1`, and manual review is false. A corrected
  value does not replace `extracted_facts`; its contradiction records
  `resolved_by_explicit_policy`.
- **Ambiguous:** `unique_company_resolved=false`, candidates are omitted,
  resolved facts retain the extracted view, and manual review is true. Policy
  id is null because the resolution policy was not applied.

A `missing_from_one_source` comparison remains explicitly single-source. After
unique identity resolution, an observation supplied only by Firmenakte is
informational: it uses `resolution_status=no_action_required`,
`recommended_escalation=no_action_required`, and
`reason_code=provider_only_observation`. It is not an agreement, correction, or
document-extracted fact. Document-only or directionally uncertain missing
evidence remains unresolved. Other unresolved comparisons continue to require
manual review independently of identity resolution.

The fact layers contain only `company_name`, `registration_number`,
`legal_form`, `status`, and `address_or_seat`. Every field is nullable and may
also be absent in older stored jobs. Unknown future resolution reasons must be
rendered with a generic fallback rather than treated as success.

## Backward compatibility

Older completed jobs may omit `registry_check`. Older registry objects may omit
all automatic fields; their model defaults represent not attempted. Stored jobs
are not rewritten. Active and failed jobs omit `result`; failed jobs expose only
the allowlisted safe error shape.

## TypeScript integration

Use the generated OpenAPI client as the source of truth. The minimum lookup is:

```ts
type JobStatus = "queued" | "processing" | "completed" | "failed" | "timed_out" | "interrupted";

function registryCheck(job: JobStatusResponse): RegistryCheckResult | undefined {
  return job.result?.registry_check ?? job.result?.corporate_result?.registry_check ?? undefined;
}

function automaticCardVisible(check: RegistryCheckResult | undefined): boolean {
  return check?.automatic_verification_attempted === true;
}
```

Treat `registry_check` and every automatic field as optional when reading older
jobs. Use a default branch for unknown enum strings received from a newer
backend.
