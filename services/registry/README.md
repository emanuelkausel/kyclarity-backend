# Austrian Registry Cross-Check

`POST /registry/at/check` is an authenticated, explicit, read-only company
cross-check. It does not modify submitted facts, extraction results, entities,
relationships, ownership, or UBO calculations.

## Firmenakte production configuration

The integration fails closed and is disabled by default. Set all of the
following Render environment variables to enable it:

- `ENABLE_AT_REGISTRY_CHECK=true` enables the explicit Austrian registry-check endpoint.
- `ENABLE_FIRMENAKTE_PROVIDER=true` permits the Firmenakte provider.
- `AT_REGISTRY_PROVIDER=firmenakte` selects the provider.
- `FIRMENAKTE_API_KEY` contains the secret provider credential and must be set
  through Render's secret environment-variable controls.
- `ENABLE_AT_REGISTRY_AUTO_ENRICHMENT=false` keeps registry calls out of normal
  document extraction. Set this to `true` only after the controlled automatic
  workflow is approved; the repository default remains disabled.
- `AT_REGISTRY_MAX_SOURCE_AGE_SECONDS=2592000` marks provider crawl timestamps
  older than 30 days for manual review; use a positive integer.

Missing or invalid configuration returns an unavailable result when the
explicit workflow is invoked. It does not prevent application startup and does
not fall back to mock or fabricated data.

The allowlisted Firmenakte fields are registration number, company name, legal
form, active/inactive status, registered address, and source crawl timestamp.
Assignments, directors, shareholders, ownership, UBOs, financials, employees,
documents, GISA data, and insolvency conclusions are deliberately unsupported.

The response retains source identity, commercial authority classification,
availability, minimized evidence references, provenance, and deterministic
contradictions. Contradictions remain unresolved; Firmenakte is never selected
as the winning value and `suggested_enrichments` remains empty for this path.
Provider failures return safe classifications without raw response bodies or
authentication details.

## Automatic target-company verification

Automatic verification runs after deterministic target resolution and only
when all four controls above select and enable Firmenakte, the resolved target
is Austrian, and a company name or usable Firmenbuchnummer exists. Only the
resolved target is checked. Status polling and page rendering read the stored
job result and cannot cause provider calls. Missing credentials produce a
structured unavailable result without failing extraction.

The policy `firmenakte_unique_exact_identity_v1` accepts either a valid direct
FNR lookup with no conflicting name/legal-form/location evidence, or exactly
one search row whose fully normalized name is equal and whose available legal
form and location do not conflict. Fuzzy-only or multiple plausible matches
remain unresolved and require manual review. Search uses
`GET /api/v1/businesses` with `search`, `page=1`, and `pageSize=100`; the official
contract currently permits up to 1000, while the lower bounded page keeps the
response conservative. A result can resolve only when pagination proves the
entire result set is present; incomplete or inconsistent pagination requires
manual review and causes no later-page or detail request. The list row already
contains the allowlisted identity fields, so no follow-up detail request is
needed. The hard budget is two requests for a direct lookup
followed by a not-found/identity-conflict search, and one request for search
alone. There are no retries, including for HTTP 429.

The result keeps document-derived `extracted_facts`, minimized commercial
`registry_observations`, and a separate `resolved_verified_facts` view. A
registration-number correction is marked `resolved_by_explicit_policy` while
the original mismatch remains in `contradictions`; extraction entities and UBO
inputs are never rewritten. Search projection discards persons, assignments,
directors, ownership, UBO, financial, document, GISA, coordinate, hash, and
provider-metadata sections before validation.

For queued jobs, a minimized marker keyed by job id and hashed target identity
is kept in the configured runtime-state store for the completed-job retention
window. A worker retry reuses the stored result. If a process stops after the
marker is written but before an outcome is stored, the retry makes no second
request and reports an unknown prior outcome for manual review. This guarantee
lasts only as long as the runtime-state marker retention; a wholly new job is a
new budget.

To activate later on Render, retain `ENABLE_AT_REGISTRY_CHECK=true`,
`ENABLE_FIRMENAKTE_PROVIDER=true`, `AT_REGISTRY_PROVIDER=firmenakte`, and the
secret `FIRMENAKTE_API_KEY`, then change exactly
`ENABLE_AT_REGISTRY_AUTO_ENRICHMENT=true` and redeploy. The explicit endpoint
remains the retry/review fallback.

## Controlled post-deployment smoke test

Use an authorized service credential with `extract:run` scope to submit one
fictional or approved public-documentation Firmenbuchnummer to
`POST /registry/at/check`. Confirm only the HTTP result, source availability,
failure classification, observation field names/count, and provenance. Do not
print request headers, provider payloads, company values, addresses, persons,
or environment variables. Do not retry a failed smoke request automatically.

## Legacy providers

`AT_REGISTRY_PROVIDER=mock` remains available for tests. The legacy `generic`
and `compass` adapters retain their existing configurable transport behavior,
but are not used by the Firmenakte contract integration.
