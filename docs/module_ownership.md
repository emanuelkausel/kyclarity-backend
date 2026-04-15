## Module Ownership

`main.py`
- Real process entrypoint only.
- Exposes `app = create_app()` plus a temporary explicit compatibility surface for older tests and local tools.

`api/app_factory.py`, `api/runtime.py`, `api/error_handlers.py`
- Own FastAPI wiring, middleware, startup validation, and public error boundaries.
- New HTTP/framework concerns should go here, not into service modules.

`api/routes_*.py`
- Declare routes and auth dependencies only.
- Route modules should import concrete handlers directly, never through broad facades.

`services/extraction_service.py`
- Owns extraction orchestration, OpenAI call flow, chunking, and upload-to-payload execution.

`services/ingestion_service.py`, `services/routing_service.py`, `services/parser_service.py`
- Own ingestion, classification, minimization, parser-first extraction, and routing decisions.

`services/relationship_service.py`, `services/postprocess_service.py`, `services/ubo_service.py`
- Own graph repair, normalization, response shaping, and deterministic UBO logic.

`services/job_service.py`, `services/job_handlers.py`
- `job_service.py` owns in-memory job state and retention helpers.
- `job_handlers.py` owns request-facing async job orchestration.

`services/operations_service.py`
- Owns health/debug/root operational endpoints.

`services/backend_service.py`
- Transitional compatibility shim only.
- Do not add new business logic, utility helpers, or re-export sprawl here.

## Anti-Patterns To Avoid

- Broad facades with `import *`
- Duplicating helpers across modules instead of choosing one canonical home
- Importing request handlers through unrelated service modules
- Hiding startup/auth/error behavior inside a god file
- Adding new test/tool dependencies on the compatibility shim when direct imports are practical
