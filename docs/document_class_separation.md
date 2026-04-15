**Document Class Separation**
The backend now separates privacy-sensitive identity/residency material from corporate/register ownership material before extraction.

Operational classes:
- `corporate`
  feeds ownership/register extraction only
- `identity`
  feeds identity-document extraction only
- `other`
  stays isolated from ownership extraction by default

Document-class mapping:
- Corporate/register classes:
  `corporate_register_excerpt`, `corporate_support_document`, `shareholder_list`, `share_capital_table`, `partnership_register`, `foundation_or_trust_document`, `organigram_or_structure_chart`
- Identity/personal class:
  `identity_document`
- Other/unclassified class:
  `generic_unstructured_document`

Mixed-upload handling:
- Files are first ingested normally
- Mixed plans are then split by page/segment signals into operational subplans
- Identity/residency pages are excluded from corporate extraction prompts
- Other/unclassified pages are not silently merged into corporate ownership extraction
- Corporate, identity, and other results are post-processed separately and only combined at a high-level response wrapper

Response behavior:
- Corporate-only requests keep the legacy graph payload and add `document_result_type: "corporate"`
- Other-only requests keep the legacy graph payload and add `document_result_type: "other"`
- Identity-only requests return `identity_result` with only `holders`, `documents`, and `notes`
- Mixed requests return a wrapper with `corporate_result`, `identity_result`, optional `other_result`, and routing metadata

Privacy defaults:
- Identity content is never co-mingled with corporate ownership prompts by default
- Identity responses omit evidence text and source-file provenance
- Identity upstream calls skip prompt-result caching
- Identity debug extraction stages are blocked even when debug endpoints are enabled
- Short-lived retained job payloads store a minimized identity section without document numbers or issuing-authority details

Safe extension rules:
- Add new document classes by mapping them explicitly to `corporate`, `identity`, or `other`
- Do not let new identity/residency markers fall back into corporate extraction
- If classification is uncertain, prefer `other` over broadening ownership inputs
- Keep class-specific response sections narrow; do not reintroduce a single oversized mixed payload
