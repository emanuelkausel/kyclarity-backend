# Upstream Data Minimization

This backend applies document-class-aware minimization before any upstream LLM
or multimodal API call. The goal is to reduce third-party transfer, reduce
hallucination noise, and keep privacy-preserving behavior as the default.

## Default Rules

- Parser-first wins: if deterministic parsing is sufficient, no broad LLM call
  is made.
- Only minimized snippets are sent upstream, not raw full-page text by default.
- Source filenames are excluded from upstream payloads unless explicitly
  enabled with `OPENAI_INCLUDE_SOURCE_METADATA=true`.
- Identity and residency content are excluded from non-identity extraction
  tasks by default.
- Visual page forwarding is minimized to pages that still matter after text
  minimization.

## Task Categories

The minimization layer maps document classes into task categories:

- `ownership`
  Used for register, shareholder, capital, partnership, and foundation/trust
  ownership-style extraction.
- `subject_address`
  Used when subject company/address resolution is the main need.
- `identity`
  Used for identity-document extraction only.
- `generic`
  Conservative fallback for non-structured documents.

## What Is Included

### Ownership

Included:

- subject/company-identifying lines
- address lines
- management lines
- ownership/shareholder/capital lines
- partnership role lines
- foundation/trust control lines

Excluded by default:

- passport / ID lines
- MRZ content
- residency registration lines
- unrelated narrative sections
- local filenames

### Subject / Address

Included:

- company header / subject lines
- address lines
- management lines

Excluded by default:

- identity-document lines
- residency-only lines
- broad ownership tables unless still needed for subject resolution

### Identity

Included:

- document number lines
- MRZ / identity marker lines
- holder-identifying lines

Excluded by default:

- unrelated corporate ownership content
- residency and attachment text that is not needed for identity extraction

## Mixed-Document Handling

For mixed uploads or mixed-page documents, the backend now:

- minimizes text at the segment/page level before prompt construction
- excludes identity/residency segments from ownership tasks
- excludes identity-marked visual pages from ownership tasks
- keeps only pages that correspond to minimized text segments when building
  multimodal payloads

This means a document can still be processed as one upload, but only the
task-relevant slices should cross the upstream boundary.

## Observability

The backend logs privacy-safe minimization metrics such as:

- segments in vs segments sent
- pages in vs pages sent
- chars in vs chars sent
- visual pages in vs visual pages sent
- payload size approximation
- whether parser sufficiency avoided an upstream call

These logs do not include raw text, names, addresses, IDs, or document
contents.

## Safe Extension Rules

When extending minimization logic:

1. Add deterministic signal detection first.
2. Prefer snippet or line selection over forwarding whole pages.
3. Keep identity/residency exclusion as the default unless the task is
   explicitly identity-related.
4. Do not widen source metadata or evidence transfer by default.
5. Add a focused test that inspects the actual payload-building behavior.
