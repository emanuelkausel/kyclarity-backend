# Austrian Registry Provider Notes

Use `ENABLE_AT_REGISTRY_CHECK=true` to attach Austrian registry verification to the existing corporate extraction flow.

Provider selection:
- `AT_REGISTRY_PROVIDER=mock` uses the in-memory mock provider for tests and local wiring checks.
- `AT_REGISTRY_PROVIDER=generic` uses the HTTP provider with configurable generic paths.
- `AT_REGISTRY_PROVIDER=compass` also uses the HTTP provider, but is intended for the future Compass/Wirtschafts-Compass integration once real API documentation is available.

Required HTTP-provider environment variables:
- `AT_REGISTRY_API_URL`
- `AT_REGISTRY_API_KEY`
- `AT_REGISTRY_SEARCH_PATH`
- `AT_REGISTRY_COMPANY_DETAIL_PATH`
- `AT_REGISTRY_TIMEOUT_SECONDS`
- `AT_REGISTRY_MAX_RETRIES`
- `AT_REGISTRY_RETRY_BACKOFF_SECONDS`

Important:
- The default path values are generic placeholders only. They are not Compass documentation and must be replaced with real routes once Compass API docs are available.

Where to plug in real Compass details later:
- Update path configuration or deployment env for the real Compass routes in `AT_REGISTRY_SEARCH_PATH` and `AT_REGISTRY_COMPANY_DETAIL_PATH`.
- Adjust response mapping in `services/registry/austrian_provider.py`:
  - `map_registry_company_payload()`
  - `extract_registry_companies_from_search_payload()`
  - `_extract_managing_directors()`
  - `_extract_shareholders()`

Privacy boundaries:
- Only minimal lookup data should leave the service: registration number if available, otherwise company name plus seat/address context.
- Do not add raw provider responses to API output.
- Shareholder data may be mapped internally for future reconciliation, but is not serialized in normal endpoint responses.
- Do not log provider payloads or API keys.
