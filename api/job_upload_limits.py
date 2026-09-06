"""Bound job multipart bodies at the earliest application-controlled ASGI point.

FastAPI resolves ``UploadFile`` parameters only after Starlette has parsed the
multipart body. This middleware therefore consumes the request stream first,
under one absolute deadline and one byte ceiling, into a spooled temporary
file. The bounded stream is then replayed to the framework in small chunks.
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.formparsers import MultiPartParser

from config.runtime import (
    JOB_UPLOAD_REQUEST_TIMEOUT_SECONDS,
    MAX_JOB_UPLOAD_FILES,
    MAX_JOB_UPLOAD_REQUEST_BYTES,
    MAX_JOB_UPLOAD_TOTAL_BYTES,
    MAX_UPLOAD_SIZE_BYTES,
)


ASGIMessage = dict[str, Any]
ASGIScope = dict[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]

JOB_UPLOAD_DEADLINE_STATE_KEY = "job_upload_deadline_monotonic"
JOB_UPLOAD_TIMEOUT_DETAIL = "The upload request deadline was exceeded."
_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,160}\Z")
_JOB_UPLOAD_PATHS = frozenset({"/jobs", "/v2/jobs"})
_REPLAY_CHUNK_BYTES = 64 * 1024


class _JobUploadLimitExceeded(MultiPartException):
    pass


class _JobUploadDeadlineExceeded(MultiPartException):
    pass


class _BoundedJobMultipartParser(MultiPartParser):
    """Count file parts and bytes while python-multipart consumes the stream."""

    def __init__(
        self,
        headers: Headers,
        stream,
        *,
        max_files: int,
        max_file_bytes: int,
        max_total_file_bytes: int,
        max_part_size: int,
    ) -> None:
        super().__init__(
            headers,
            stream,
            max_files=max_files,
            max_fields=1000,
            max_part_size=max_part_size,
        )
        self._max_file_bytes = max_file_bytes
        self._max_total_file_bytes = max_total_file_bytes
        self._current_file_bytes = 0
        self._total_file_bytes = 0
        self._saw_closing_boundary = False

    def on_part_begin(self) -> None:
        super().on_part_begin()
        self._current_file_bytes = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is not None:
            received = end - start
            self._current_file_bytes += received
            self._total_file_bytes += received
            if self._current_file_bytes > self._max_file_bytes:
                raise _JobUploadLimitExceeded("A file exceeded the upload limit.")
            if self._total_file_bytes > self._max_total_file_bytes:
                raise _JobUploadLimitExceeded("The files exceeded the total upload limit.")
        super().on_part_data(data, start, end)

    def on_headers_finished(self) -> None:
        try:
            super().on_headers_finished()
        except MultiPartException as exc:
            if "Too many files" in exc.message:
                raise _JobUploadLimitExceeded("Too many files were uploaded.") from exc
            raise

    def on_end(self) -> None:
        """Record the parser callback emitted only for a complete closing boundary."""

        super().on_end()
        self._saw_closing_boundary = True

    @property
    def saw_closing_boundary(self) -> bool:
        return self._saw_closing_boundary

    def close_opened_files(self) -> None:
        """Close every parser-owned tempfile once, including incomplete parts."""

        for temporary_file in self._files_to_close_on_error:
            if not temporary_file.closed:
                temporary_file.close()


def _request_id_from_scope(scope: ASGIScope) -> str:
    for raw_name, raw_value in scope.get("headers", ()):
        if raw_name.lower() != b"x-request-id":
            continue
        try:
            candidate = raw_value.decode("ascii")
        except UnicodeDecodeError:
            break
        if _REQUEST_ID.fullmatch(candidate):
            return candidate
        break
    return str(uuid.uuid4())


def _content_length(scope: ASGIScope) -> tuple[int | None, str | None]:
    transfer_encodings = [value for name, value in scope.get("headers", ()) if name.lower() == b"transfer-encoding"]
    values = [value for name, value in scope.get("headers", ()) if name.lower() == b"content-length"]
    if values and transfer_encodings:
        return None, "Content-Length and Transfer-Encoding cannot be combined."
    if not values:
        return None, None
    if len(values) != 1:
        return None, "The Content-Length header is invalid."
    try:
        value = values[0].decode("ascii")
    except UnicodeDecodeError:
        return None, "The Content-Length header is invalid."
    if not value or not value.isdigit() or len(value) > 20:
        return None, "The Content-Length header is invalid."
    return int(value), None


async def _send_error(
    send: ASGISend,
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
) -> None:
    body = json.dumps(
        {"error": {"code": code, "message": message, "request_id": request_id}},
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"x-request-id", request_id.encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class JobUploadLimitsMiddleware:
    """Enforce bounded body intake for legacy and v2 job creation routes."""

    def __init__(
        self,
        app: Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]],
        *,
        max_request_bytes: int = MAX_JOB_UPLOAD_REQUEST_BYTES,
        timeout_seconds: float = JOB_UPLOAD_REQUEST_TIMEOUT_SECONDS,
        spool_memory_bytes: int = 1024 * 1024,
        max_files: int = MAX_JOB_UPLOAD_FILES,
        max_file_bytes: int = MAX_UPLOAD_SIZE_BYTES,
        max_total_file_bytes: int = MAX_JOB_UPLOAD_TOTAL_BYTES,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            max_request_bytes < 1
            or timeout_seconds <= 0
            or spool_memory_bytes < 1
            or max_files < 1
            or max_file_bytes < 1
            or max_total_file_bytes < 1
        ):
            raise ValueError("Job upload limits must be positive.")
        self.app = app
        self.max_request_bytes = max_request_bytes
        self.timeout_seconds = timeout_seconds
        self.spool_memory_bytes = spool_memory_bytes
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.max_total_file_bytes = max_total_file_bytes
        self.monotonic = monotonic

    async def _validate_multipart(self, scope: ASGIScope, spool, deadline: float) -> None:
        headers = Headers(scope=scope)
        if not headers.get("content-type", "").lower().startswith("multipart/form-data"):
            return

        async def stream():
            spool.seek(0)
            while True:
                if self.monotonic() >= deadline:
                    raise _JobUploadDeadlineExceeded(JOB_UPLOAD_TIMEOUT_DETAIL)
                chunk = spool.read(_REPLAY_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
                if self.monotonic() >= deadline:
                    raise _JobUploadDeadlineExceeded(JOB_UPLOAD_TIMEOUT_DETAIL)

        parser = _BoundedJobMultipartParser(
            headers,
            stream(),
            max_files=self.max_files,
            max_file_bytes=self.max_file_bytes,
            max_total_file_bytes=self.max_total_file_bytes,
            max_part_size=self.max_request_bytes,
        )
        try:
            await parser.parse()
            # python-multipart 0.0.20 does not validate its terminal state in
            # ``finalize()``. Without this callback check, EOF after one complete
            # part silently discards a following partial file and can reach the
            # production handler as a successful, shorter upload set.
            if not parser.saw_closing_boundary:
                raise MultiPartException("Malformed multipart body.")
        except (_JobUploadLimitExceeded, _JobUploadDeadlineExceeded):
            raise
        except Exception as exc:
            # python-multipart can raise parser-specific errors after opening
            # temporary files. Convert them into one non-data-bearing error.
            raise MultiPartException("Malformed multipart body.") from exc
        finally:
            # FormData contains only completed parts. Closing the parser's own
            # handle registry also covers an unfinished final part; the closed
            # guard avoids double-closing files already handled on an exception.
            parser.close_opened_files()

    async def __call__(self, scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        if (
            scope.get("type") != "http"
            or str(scope.get("method") or "").upper() != "POST"
            or scope.get("path") not in _JOB_UPLOAD_PATHS
        ):
            await self.app(scope, receive, send)
            return

        deadline = self.monotonic() + self.timeout_seconds
        state = scope.setdefault("state", {})
        state[JOB_UPLOAD_DEADLINE_STATE_KEY] = deadline
        request_id = _request_id_from_scope(scope)
        declared_length, length_error = _content_length(scope)
        if length_error is not None:
            await _send_error(
                send,
                status_code=400,
                code="bad_request",
                message="Request could not be processed.",
                request_id=request_id,
            )
            return
        if declared_length is not None and declared_length > self.max_request_bytes:
            await _send_error(
                send,
                status_code=413,
                code="payload_too_large",
                message="The uploaded payload exceeds the maximum allowed size.",
                request_id=request_id,
            )
            return

        spool = tempfile.SpooledTemporaryFile(max_size=self.spool_memory_bytes, mode="w+b")
        received = 0
        disconnected = False
        try:
            while True:
                remaining = deadline - self.monotonic()
                if remaining <= 0:
                    await _send_error(
                        send,
                        status_code=408,
                        code="request_timeout",
                        message=JOB_UPLOAD_TIMEOUT_DETAIL,
                        request_id=request_id,
                    )
                    return
                try:
                    message = await asyncio.wait_for(receive(), timeout=remaining)
                except asyncio.TimeoutError:
                    await _send_error(
                        send,
                        status_code=408,
                        code="request_timeout",
                        message=JOB_UPLOAD_TIMEOUT_DETAIL,
                        request_id=request_id,
                    )
                    return
                if message.get("type") == "http.disconnect":
                    disconnected = True
                    return
                if message.get("type") != "http.request":
                    await _send_error(
                        send,
                        status_code=400,
                        code="bad_request",
                        message="Request could not be processed.",
                        request_id=request_id,
                    )
                    return
                chunk = bytes(message.get("body") or b"")
                received += len(chunk)
                if declared_length is not None and received > declared_length:
                    await _send_error(
                        send,
                        status_code=400,
                        code="bad_request",
                        message="Request could not be processed.",
                        request_id=request_id,
                    )
                    return
                if received > self.max_request_bytes:
                    await _send_error(
                        send,
                        status_code=413,
                        code="payload_too_large",
                        message="The uploaded payload exceeds the maximum allowed size.",
                        request_id=request_id,
                    )
                    return
                spool.write(chunk)
                if self.monotonic() >= deadline:
                    await _send_error(
                        send,
                        status_code=408,
                        code="request_timeout",
                        message=JOB_UPLOAD_TIMEOUT_DETAIL,
                        request_id=request_id,
                    )
                    return
                if not message.get("more_body", False):
                    break

            # A false-small Content-Length must not permit request smuggling or
            # cross-layer disagreement about where this body ends.
            if declared_length is not None and declared_length != received:
                await _send_error(
                    send,
                    status_code=400,
                    code="bad_request",
                    message="Request could not be processed.",
                    request_id=request_id,
                )
                return

            try:
                await self._validate_multipart(scope, spool, deadline)
            except _JobUploadDeadlineExceeded:
                await _send_error(
                    send,
                    status_code=408,
                    code="request_timeout",
                    message=JOB_UPLOAD_TIMEOUT_DETAIL,
                    request_id=request_id,
                )
                return
            except _JobUploadLimitExceeded:
                await _send_error(
                    send,
                    status_code=413,
                    code="payload_too_large",
                    message="The uploaded payload exceeds the maximum allowed size.",
                    request_id=request_id,
                )
                return
            except MultiPartException:
                await _send_error(
                    send,
                    status_code=400,
                    code="bad_request",
                    message="Request could not be processed.",
                    request_id=request_id,
                )
                return

            spool.seek(0)
            replayed = 0

            async def replay_receive() -> ASGIMessage:
                nonlocal replayed
                if self.monotonic() >= deadline:
                    # Starlette's multipart parser closes every temporary
                    # UploadFile when receive raises. A TimeoutError then flows
                    # through the application's privacy-safe 408 handler.
                    raise MultiPartException(JOB_UPLOAD_TIMEOUT_DETAIL)
                if replayed >= received:
                    return {"type": "http.request", "body": b"", "more_body": False}
                chunk = spool.read(min(_REPLAY_CHUNK_BYTES, received - replayed))
                replayed += len(chunk)
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": replayed < received,
                }

            await self.app(scope, replay_receive, send)
        finally:
            spool.close()
            if disconnected:
                state.pop(JOB_UPLOAD_DEADLINE_STATE_KEY, None)
