# Repository Standards

This file defines global coding standards for all future work in this repository.
These rules apply to all human developers and all AI agents, including Codex.

## GDPR / Privacy by Design

- Treat all uploaded documents, extracted entities, ownership structures, and UBO data as personal or sensitive business data.
- Apply data minimization by default:
  - send only the minimum necessary data to upstream services
  - process only relevant pages, segments, and fields
  - avoid broad full-document forwarding when deterministic parsing is sufficient
- Do not persist raw uploaded files, raw OCR text, rendered images, prompts, or full model outputs unless there is a short-lived, explicit operational need.
- Prefer in-memory, short-lived processing over persistence.
- Keep a strict boundary between:
  - transient request-local processing
  - short-lived async job state
  - public API response payloads
- Do not log raw documents, raw prompts, extracted personal data, ownership details, IDs, addresses, dates of birth, or API secrets.
- Keep privacy-safe defaults in production:
  - no debug leaks
  - no unnecessary evidence exposure
  - no retention broadening by convenience
- Do not claim legal compliance in code or comments. Implement technical safeguards that support GDPR/DSGVO alignment.

## Deterministic Backend Logic

- Prefer deterministic Python logic over LLM-based decision-making wherever possible.
- Use LLMs for candidate extraction only, not for final truth maintenance.
- Final ownership graph, percentages, endpoint resolution, and UBO logic must be decided and validated in Python.
- Validate all outputs before response assembly, including:
  - schema correctness
  - ownership percentage bounds
  - graph consistency
  - relationship endpoint validity
  - target entity correctness
- Handle conflicts explicitly. Do not silently merge weak or contradictory facts.
- Prefer:
  - explicit evidence over inferred evidence
  - parser-derived structured facts over weaker LLM guesses
  - partial but correct output over broad but unstable output

## Code Quality Standards

- Write clean, modular, production-grade Python.
- Keep functions small, focused, and composable.
- Reuse existing helpers and extend current flows instead of duplicating logic.
- Avoid unnecessary dependencies and framework complexity.
- Preserve current public API behavior unless a change is clearly required.
- Make changes incrementally; do not broad-rewrite working subsystems without strong justification.

## Commenting Standards

- All non-trivial logic must be clearly commented in English.
- Comments must explain reasoning and intent, not restate obvious code.
- Add comments especially around:
  - extraction/routing decisions
  - ownership and graph normalization
  - precedence/conflict rules
  - validation logic
  - retention and privacy boundaries
  - performance/cost tradeoffs
- If a future maintainer would need to reconstruct why a rule exists, document it.
- Do not add low-value comments like “assign variable” or “loop through list.”

## Performance and Cost Awareness

- Minimize unnecessary upstream API calls.
- Minimize payload size before every LLM request.
- Prefer parser-first and deterministic-first paths for structured documents.
- Avoid redundant computation, repeated normalization, and repeated extraction of the same input.
- Keep multimodal processing conservative and evidence-driven.
- Preserve latency and cost awareness when adding new logic.

## Safe Defaults

- Never weaken privacy, security, retention, validation, or sanitization by default.
- Never disable validation to make bad data “work.”
- Never expand logging detail in a way that risks leaking sensitive data.
- Never broaden retention scope without an explicit operational reason.
- When in doubt, choose the safer, more conservative behavior and document the tradeoff.

## Repository Data Hygiene

- Never commit real or real-looking personal/company documents to this repository.
- Only sanitized or synthetic fixtures may live under `tests/fixtures/`.
- Raw PDFs, images, office documents, OCR dumps, and extracted output payloads must stay outside git in a local private directory such as `private_test_data/`.
- Generated extraction reports, debug payloads, and evidence-rich JSON must never be committed.
- Run `python3 scripts/check_repo_hygiene.py` before opening a PR if fixtures, tests, or local tooling changed.

## Instructions for AI Agents

- These rules always apply, even if a prompt does not repeat them.
- Any generated code must comply with all standards in this file.
- If a requested change conflicts with these rules:
  - prioritize these rules
  - implement the safest acceptable version
  - document the decision in code comments or commit messaging as appropriate
- AI-generated changes must preserve determinism, validation, privacy boundaries, and production safety.
