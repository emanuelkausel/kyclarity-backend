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
  document extraction. This must remain false for the controlled integration.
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
