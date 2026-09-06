"""End-to-end ASGI regressions for bounded job multipart intake."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import Callable
from unittest.mock import patch

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.testclient import TestClient

from api.error_handlers import register_error_handlers
from api.job_upload_limits import JobUploadLimitsMiddleware
from services.upload_service import read_upload_bytes


def _multipart_body(parts: list[tuple[str, bytes]], *, boundary: str = "synthetic-boundary") -> bytes:
    body = bytearray()
    for filename, payload in parts:
        body.extend(f"--{boundary}\r\n".encode("ascii"))
        body.extend(
            (
                'Content-Disposition: form-data; name="files"; '
                f'filename="{filename}"\r\n'
            ).encode("ascii")
        )
        body.extend(b"Content-Type: application/pdf\r\n\r\n")
        body.extend(payload)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("ascii"))
    return bytes(body)


def _truncated_multipart_body(*, boundary: str = "synthetic-boundary") -> bytes:
    """Build a body whose first file ends but whose second file never closes."""

    complete_first_part = _multipart_body(
        [("first.pdf", b"first")],
        boundary=boundary,
    )[: -len(f"--{boundary}--\r\n")]
    incomplete_second_part = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="files"; filename="second.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode("ascii") + b"second"
    return complete_first_part + incomplete_second_part


class _TrackedSpooledTemporaryFile:
    """Delegate tempfile operations while recording explicit close calls."""

    def __init__(self, factory, *args, **kwargs) -> None:
        self._wrapped = factory(*args, **kwargs)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self._wrapped.close()

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


async def _invoke_asgi(
    app,
    *,
    chunks: list[bytes] | None = None,
    headers: list[tuple[bytes, bytes]] | None = None,
    receive: Callable | None = None,
    path: str = "/v2/jobs",
):
    supplied_chunks = list(chunks or [])

    async def normal_receive():
        if not supplied_chunks:
            return {"type": "http.request", "body": b"", "more_body": False}
        chunk = supplied_chunks.pop(0)
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": bool(supplied_chunks),
        }

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 443),
    }
    await app(scope, receive or normal_receive, send)
    return sent


def _status(messages) -> int:
    return next(message["status"] for message in messages if message["type"] == "http.response.start")


def _response_json(messages) -> dict:
    body = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
    return json.loads(body)


class _RecordingASGIApp:
    def __init__(self) -> None:
        self.calls = 0
        self.body = b""

    async def __call__(self, _scope, receive, send) -> None:
        self.calls += 1
        while True:
            message = await receive()
            self.body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})


class _StepClock:
    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.index = 0

    def __call__(self) -> float:
        value = self.values[min(self.index, len(self.values) - 1)]
        self.index += 1
        return value


class JobUploadASGIBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_content_length_is_rejected_before_receive(self) -> None:
        for path in ("/jobs", "/v2/jobs"):
            with self.subTest(path=path):
                downstream = _RecordingASGIApp()

                async def forbidden_receive():
                    raise AssertionError("oversized declared body must not be received")

                middleware = JobUploadLimitsMiddleware(downstream, max_request_bytes=10)
                messages = await _invoke_asgi(
                    middleware,
                    headers=[(b"content-length", b"11")],
                    receive=forbidden_receive,
                    path=path,
                )

                self.assertEqual(_status(messages), 413)
                self.assertEqual(downstream.calls, 0)

    async def test_missing_content_length_is_allowed_and_replayed(self) -> None:
        downstream = _RecordingASGIApp()
        middleware = JobUploadLimitsMiddleware(downstream, max_request_bytes=6)

        messages = await _invoke_asgi(middleware, chunks=[b"abc", b"def"])

        self.assertEqual(_status(messages), 204)
        self.assertEqual(downstream.body, b"abcdef")

    async def test_false_small_content_length_is_rejected_during_receive(self) -> None:
        downstream = _RecordingASGIApp()
        middleware = JobUploadLimitsMiddleware(downstream, max_request_bytes=10)

        messages = await _invoke_asgi(
            middleware,
            chunks=[b"abc", b"d"],
            headers=[(b"content-length", b"3")],
        )

        self.assertEqual(_status(messages), 400)
        self.assertEqual(downstream.calls, 0)

    async def test_chunked_body_cannot_exceed_limit(self) -> None:
        downstream = _RecordingASGIApp()
        middleware = JobUploadLimitsMiddleware(downstream, max_request_bytes=5)

        messages = await _invoke_asgi(middleware, chunks=[b"abc", b"def"])

        self.assertEqual(_status(messages), 413)
        self.assertEqual(downstream.calls, 0)

    async def test_hanging_receive_hits_absolute_deadline(self) -> None:
        downstream = _RecordingASGIApp()

        async def hanging_receive():
            await asyncio.Future()

        middleware = JobUploadLimitsMiddleware(downstream, max_request_bytes=10, timeout_seconds=0.01)
        messages = await _invoke_asgi(middleware, receive=hanging_receive)

        self.assertEqual(_status(messages), 408)
        self.assertEqual(_response_json(messages)["error"]["code"], "request_timeout")
        self.assertEqual(downstream.calls, 0)

    async def test_exact_request_boundary_is_accepted(self) -> None:
        downstream = _RecordingASGIApp()
        middleware = JobUploadLimitsMiddleware(downstream, max_request_bytes=6)

        messages = await _invoke_asgi(
            middleware,
            chunks=[b"abcdef"],
            headers=[(b"content-length", b"6")],
        )

        self.assertEqual(_status(messages), 204)
        self.assertEqual(downstream.body, b"abcdef")

    async def test_preparser_tempfiles_close_once_on_success_limit_error_and_truncated_eof(self) -> None:
        boundary = "synthetic-boundary"
        cases = (
            ("success", _multipart_body([("one.pdf", b"1234")], boundary=boundary), 4, 204, 1),
            ("limit_error", _multipart_body([("one.pdf", b"12345")], boundary=boundary), 4, 413, 1),
            ("truncated", _truncated_multipart_body(boundary=boundary), 10, 400, 2),
        )
        real_spooled_file = tempfile.SpooledTemporaryFile

        for name, body, max_file_bytes, expected_status, expected_files in cases:
            with self.subTest(name=name):
                created = []

                def tracking_spooled_file(*args, **kwargs):
                    handle = _TrackedSpooledTemporaryFile(real_spooled_file, *args, **kwargs)
                    created.append(handle)
                    return handle

                downstream = _RecordingASGIApp()
                middleware = JobUploadLimitsMiddleware(
                    downstream,
                    max_request_bytes=4096,
                    max_files=2,
                    max_file_bytes=max_file_bytes,
                    max_total_file_bytes=20,
                )
                with patch(
                    "starlette.formparsers.SpooledTemporaryFile",
                    side_effect=tracking_spooled_file,
                ):
                    messages = await _invoke_asgi(
                        middleware,
                        chunks=[body],
                        headers=[
                            (b"content-length", str(len(body)).encode("ascii")),
                            (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                        ],
                    )

                self.assertEqual(_status(messages), expected_status)
                self.assertEqual(len(created), expected_files)
                self.assertTrue(all(handle.closed for handle in created))
                self.assertEqual([handle.close_calls for handle in created], [1] * expected_files)


class JobUploadMultipartTests(unittest.TestCase):
    @staticmethod
    def _app(
        *,
        max_request_bytes: int = 4096,
        max_files: int = 2,
        max_file_bytes: int = 4,
        max_total_file_bytes: int = 7,
        monotonic: Callable[[], float] | None = None,
    ) -> FastAPI:
        app = FastAPI()
        options = {
            "max_request_bytes": max_request_bytes,
            "max_files": max_files,
            "max_file_bytes": max_file_bytes,
            "max_total_file_bytes": max_total_file_bytes,
        }
        if monotonic is not None:
            options["monotonic"] = monotonic
            options["timeout_seconds"] = 1.0
        app.add_middleware(JobUploadLimitsMiddleware, **options)
        register_error_handlers(app)

        @app.post("/v2/jobs")
        async def consume(files: list[UploadFile] = File(...)):
            sizes = []
            for upload in files:
                raw = await read_upload_bytes(upload, max_bytes=max_file_bytes)
                sizes.append(len(raw))
            return {"sizes": sizes}

        return app

    def test_individual_file_limit_is_enforced_before_route(self) -> None:
        with TestClient(self._app()) as client:
            response = client.post("/v2/jobs", files={"files": ("synthetic.pdf", b"12345", "application/pdf")})

        self.assertEqual(response.status_code, 413)
        self.assertNotIn("synthetic.pdf", response.text)

    def test_total_file_limit_is_enforced(self) -> None:
        with TestClient(self._app()) as client:
            response = client.post(
                "/v2/jobs",
                files=[
                    ("files", ("first.pdf", b"1234", "application/pdf")),
                    ("files", ("second.pdf", b"5678", "application/pdf")),
                ],
            )

        self.assertEqual(response.status_code, 413)
        self.assertNotIn("first.pdf", response.text)
        self.assertNotIn("second.pdf", response.text)

    def test_file_count_limit_is_enforced(self) -> None:
        with TestClient(self._app()) as client:
            response = client.post(
                "/v2/jobs",
                files=[
                    ("files", ("one.pdf", b"1", "application/pdf")),
                    ("files", ("two.pdf", b"2", "application/pdf")),
                    ("files", ("three.pdf", b"3", "application/pdf")),
                ],
            )

        self.assertEqual(response.status_code, 413)

    def test_deadline_can_expire_while_multipart_is_being_parsed(self) -> None:
        clock = _StepClock([0.0, 0.0, 0.0, 2.0])
        with TestClient(self._app(monotonic=clock)) as client:
            response = client.post("/v2/jobs", files={"files": ("synthetic.pdf", b"1", "application/pdf")})

        self.assertEqual(response.status_code, 408)
        self.assertEqual(response.json()["error"]["code"], "request_timeout")

    def test_malformed_multipart_closes_parser_tempfiles(self) -> None:
        boundary = "synthetic-boundary"
        body = (
            _multipart_body([("synthetic.pdf", b"abc")], boundary=boundary)[:-len(f"--{boundary}--\r\n")]
            + f"--{boundary}\r\nBROKEN HEADER\r\n\r\nx\r\n--{boundary}--\r\n".encode("ascii")
        )
        created = []
        real_spooled_file = tempfile.SpooledTemporaryFile

        def tracking_spooled_file(*args, **kwargs):
            handle = real_spooled_file(*args, **kwargs)
            created.append(handle)
            return handle

        with patch("starlette.formparsers.SpooledTemporaryFile", side_effect=tracking_spooled_file):
            with TestClient(self._app(max_file_bytes=10)) as client:
                response = client.post(
                    "/v2/jobs",
                    content=body,
                    headers={"content-type": f"multipart/form-data; boundary={boundary}"},
                )

        self.assertEqual(response.status_code, 400)
        self.assertTrue(created)
        self.assertTrue(all(handle.closed for handle in created))
        self.assertNotIn("synthetic.pdf", response.text)

    def test_truncated_multipart_is_rejected_on_both_production_job_routes(self) -> None:
        from api.app_factory import create_app

        boundary = "synthetic-boundary"
        body = _truncated_multipart_body(boundary=boundary)
        client = TestClient(create_app(), raise_server_exceptions=False)
        try:
            for path in ("/jobs", "/v2/jobs"):
                with self.subTest(path=path):
                    response = client.post(
                        path,
                        content=body,
                        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
                    )

                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json()["error"]["code"], "bad_request")
                    self.assertNotIn("first.pdf", response.text)
                    self.assertNotIn("second.pdf", response.text)
        finally:
            client.close()

    def test_exact_multipart_request_boundary_is_accepted(self) -> None:
        boundary = "synthetic-boundary"
        body = _multipart_body([("synthetic.pdf", b"1234")], boundary=boundary)
        app = self._app(
            max_request_bytes=len(body),
            max_files=1,
            max_file_bytes=4,
            max_total_file_bytes=4,
        )
        with TestClient(app) as client:
            response = client.post(
                "/v2/jobs",
                content=body,
                headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"sizes": [4]})


class UploadFileChunkReadTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_file_is_never_read_without_a_bound(self) -> None:
        class FakeUpload:
            filename = "synthetic.pdf"
            content_type = "application/pdf"

            def __init__(self) -> None:
                self.remaining = bytearray(b"123456")
                self.read_sizes = []
                self.closed = False

            async def read(self, size: int):
                self.read_sizes.append(size)
                chunk = bytes(self.remaining[:size])
                del self.remaining[:size]
                return chunk

            async def close(self):
                self.closed = True

        upload = FakeUpload()
        raw = await read_upload_bytes(upload, max_bytes=6, chunk_bytes=2)

        self.assertEqual(raw, b"123456")
        self.assertEqual(upload.read_sizes, [2, 2, 2, 1])
        self.assertTrue(upload.closed)

    async def test_upload_read_cannot_succeed_after_shared_deadline(self) -> None:
        class SlowUpload:
            filename = "synthetic.pdf"
            content_type = "application/pdf"
            closed = False

            async def read(self, _size: int):
                return b""

            async def close(self):
                self.closed = True

        upload = SlowUpload()
        clock = _StepClock([0.0, 2.0])
        with self.assertRaisesRegex(HTTPException, "deadline") as raised:
            await read_upload_bytes(
                upload,
                max_bytes=4,
                deadline_at=1.0,
                monotonic=clock,
            )

        self.assertEqual(getattr(raised.exception, "status_code", None), 408)
        self.assertTrue(upload.closed)


if __name__ == "__main__":
    unittest.main()
