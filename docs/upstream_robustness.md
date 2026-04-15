# Upstream Robustness Model

This backend treats upstream extraction as a bounded, privacy-minimized
candidate-generation step. It does not assume the provider is always fast,
reachable, or semantically correct.

## Failure Taxonomy

The upstream path now distinguishes these categories:

- `availability_failure`
  - transport/connectivity failure reaching the provider
- `timeout`
  - request exceeded the task timeout profile
- `rate_limit`
  - provider throttled the request
- `transient_provider_error`
  - provider returned a retryable 5xx-style failure
- `malformed_response`
  - provider answered, but the response was unusable or invalid against the schema
- `content_insufficiency`
  - upstream answered, but the extracted result was too weak to trust
- `minimization_starvation`
  - routing/minimization left no safe high-signal input for the upstream step
- `local_preprocessing_failure`
  - OCR/preprocessing failed before upstream extraction could be meaningful

These categories appear in `processing_errors[*].failure_category` and inform
private smoke / release reporting.

## Timeout and Retry Strategy

The backend no longer treats every upstream task the same.

- `single_text`
  - shorter timeout
  - transport retries allowed
  - one structured-validation retry allowed
- `chunked_text`
  - shorter timeout
  - bounded transport retries
  - one validation retry allowed
- `multimodal_conservative`
  - longer timeout for OCR-heavy or visual work
  - only bounded transport retries
  - no blind schema-validation retry loop

The key rule is:

- retry transport-like failures when a retry may help
- do not repeatedly retry content-quality or malformed-result failures as if
  they were network problems

## Execution Strategy

For difficult multimodal work:

- private release checks run baseline first, then upstream-required cases
  sequentially
- multimodal visual batches are handled more conservatively
- if a later batch fails after earlier batches succeeded, the successful partial
  result is preserved instead of being discarded
- chunked text extraction preserves successful chunks when some chunks fail

This reduces all-or-nothing behaviour on hard real documents.

## Partial and Degraded Outcomes

If an upstream-dependent step fails:

- deterministic parser-derived facts are preserved where available
- successful partial upstream results are preserved where available
- the payload is marked with:
  - `partial: true`
  - `processing_errors`
  - `degraded`

`degraded` summarizes whether the failure was primarily:

- upstream/availability-driven
- content-driven
- minimization-driven
- preprocessing-driven

The backend intentionally prefers partial but trustworthy output over broad
speculative output.

## Private Smoke / Release Interpretation

Private smoke results now separate:

- `pass`
- `content_fail`
- `availability_fail`
- `inconclusive`

Use this interpretation:

- `availability_fail`
  - provider/network instability, not necessarily a product regression
- `content_fail`
  - the provider answered but the extraction quality or output shape regressed
- `inconclusive`
  - degraded run with enough instability that the case should not be treated as
    a clean content verdict

## Remaining Limitations

- Upstream-required cases still depend on provider availability.
- Large multimodal documents remain slower and less predictable than
  parser-first or text-only cases.
- The sequential private release check is preferred over one large monolithic
  batch run for hard real documents.
