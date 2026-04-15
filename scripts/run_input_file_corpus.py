"""Run the local synthetic sample corpus through the extraction endpoint.

This script is intentionally local-first and privacy-safe. It exercises the
real ``/extract`` endpoint via FastAPI's in-process ``TestClient`` using only
synthetic fixtures that are safe to keep in git. Operators who want to test
private customer documents should do so from a local, git-ignored directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT_DIR / "tests" / "fixtures" / "synthetic_inputs"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def content_type_for_path(path: Path) -> str:
    return {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".txt": "text/plain",
    }.get(path.suffix.lower(), "application/octet-stream")


def list_input_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )


def summarize_payload(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    entities = payload.get("entities") or []
    relationships = payload.get("relationships") or []
    ubo_analysis = payload.get("ubo_analysis") or {}
    target_entity_id = ((payload.get("graph") or {}).get("target_entity_id"))
    entity_by_id = {entity.get("id"): entity for entity in entities if entity.get("id")}
    target_entity = entity_by_id.get(target_entity_id or "")
    ubo_list = ubo_analysis.get("ubo_list") or []
    processing_errors = payload.get("processing_errors") or []

    return {
        "file": path.name,
        "entity_count": len(entities),
        "relationship_count": len(relationships),
        "ubo_count": len(ubo_list),
        "partial": bool(payload.get("partial")),
        "processing_error_count": len(processing_errors),
        "target_entity_id": target_entity_id,
        "target_entity_name": target_entity.get("name") if target_entity else None,
        "relationship_types": sorted({relationship.get("type") for relationship in relationships if relationship.get("type")}),
    }


def print_result_line(result: dict[str, Any]) -> None:
    status = result["status"]
    summary = result.get("summary") or {}
    target = summary.get("target_entity_name") or "-"
    partial = " partial" if summary.get("partial") else ""
    print(
        f"[{status}] {result['file']} | "
        f"entities={summary.get('entity_count', 0)} "
        f"relationships={summary.get('relationship_count', 0)} "
        f"ubos={summary.get('ubo_count', 0)} "
        f"target={target}{partial}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local input corpus through /extract.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing local sample files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to store the full JSON report. Do not commit generated reports.",
    )
    parser.add_argument(
        "--filter",
        dest="name_filter",
        default=None,
        help="Only process files whose name contains this case-insensitive substring.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with status 1 if any file returns a non-200 response or an exception.",
    )
    return parser


def main_cli() -> int:
    args = build_parser().parse_args()
    input_dir = args.input_dir
    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        return 2

    files = list_input_files(input_dir)
    if args.name_filter:
        needle = args.name_filter.lower()
        files = [path for path in files if needle in path.name.lower()]
    if not files:
        print("No matching input files found.", file=sys.stderr)
        return 2

    # The runner uses the in-process FastAPI app. When no API key is configured
    # locally we inject a temporary one so the auth dependency still runs while
    # keeping the tool self-contained.
    api_key = os.getenv("KYCLARITY_API_KEY")
    if not api_key:
        api_key = "local-corpus-runner"
        os.environ["KYCLARITY_API_KEY"] = api_key

    from api.app_factory import create_app
    from services.ingestion_service import route_uploaded_file

    client = TestClient(create_app())
    results: list[dict[str, Any]] = []
    any_error = False

    for path in files:
        raw = path.read_bytes()
        content_type = content_type_for_path(path)
        try:
            plan = route_uploaded_file(raw, path.name, content_type)
            response = client.post(
                "/extract",
                headers={"X-API-Key": api_key},
                files={"files": (path.name, raw, content_type)},
            )
            result: dict[str, Any] = {
                "file": path.name,
                "content_type": content_type,
                "routing": {
                    "pipeline": plan.pipeline,
                    "document_class": plan.document_class,
                    "decision_trace": plan.decision_trace,
                    "relevant_segment_count": len(plan.relevant_segments),
                    "visual_page_count": len(plan.visual_pages),
                },
                "status": response.status_code,
            }
            if response.status_code == 200:
                payload = response.json()
                result["summary"] = summarize_payload(path, payload)
                if args.output:
                    result["payload"] = payload
            else:
                any_error = True
                result["error"] = response.text
            results.append(result)
            print_result_line(result)
        except Exception as exc:  # pragma: no cover - operational harness
            any_error = True
            result = {
                "file": path.name,
                "content_type": content_type,
                "status": "exception",
                "error": repr(exc),
            }
            results.append(result)
            print(f"[exception] {path.name} | {exc}", file=sys.stderr)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_dir": str(input_dir),
            "file_count": len(files),
            "results": results,
        }
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Full report written to {args.output}")

    return 1 if any_error and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
