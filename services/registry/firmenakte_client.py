"""Isolated async transport for one Firmenakte company-detail lookup."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
from typing import Any

import httpx

from domain.source_provenance import SourceSnapshot
from services.registry.firmenakte_mapper import (
    map_firmenakte_response,
    normalize_austrian_registration_number,
    project_firmenakte_search_response,
)


FIRMENAKTE_API_ORIGIN = "https://api.firmenakte.at"
FIRMENAKTE_API_KEY_ENV = "FIRMENAKTE_API_KEY"
FIRMENAKTE_USER_AGENT = "KYClarity/1.0"
FIRMENAKTE_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
FIRMENAKTE_SEARCH_PAGE_SIZE = 100
FIRMENAKTE_TIMEOUT = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=5.0)


class FirmenakteConfigurationError(RuntimeError):
    """Raised when the credential is unavailable; never includes credential data."""


class FirmenakteInputError(ValueError):
    """Raised before transport when a Firmenbuchnummer cannot be made safe."""


@dataclass(frozen=True)
class FirmenakteLookupResult:
    """Mapped result with only non-sensitive transport metadata."""

    snapshot: SourceSnapshot
    http_status: int | None


@dataclass(frozen=True)
class FirmenakteSearchResult:
    """Minimized search candidates or one safe failure snapshot."""

    candidates: tuple[dict[str, Any], ...] = ()
    failure_snapshot: SourceSnapshot | None = None
    http_status: int | None = None
    retrieved_at: datetime | None = None
    page_number: int | None = None
    page_size: int | None = None
    total_records: int | None = None
    total_pages: int | None = None
    result_set_complete: bool = False
    completeness_reason: str = "pagination_unavailable"


def _search_page_is_complete(
    *, page_number: int, page_size: int, total_records: int, total_pages: int | None, returned: int
) -> tuple[bool, str]:
    """Prove completeness from validated metadata; uncertainty fails closed."""

    expected_pages = 0 if total_records == 0 else (total_records + page_size - 1) // page_size
    inconsistent = (
        page_number != 1
        or page_size != FIRMENAKTE_SEARCH_PAGE_SIZE
        or returned > page_size
        or total_records < returned
        or (total_pages is not None and total_pages != expected_pages)
    )
    if inconsistent:
        return False, "pagination_inconsistent"
    if total_records > returned or (total_pages is not None and total_pages > 1):
        return False, "pagination_incomplete"
    if total_records != returned:
        return False, "pagination_completeness_unproven"
    return True, "pagination_complete"


def normalize_firmenakte_lookup_fnr(value: str) -> str:
    """Accept common human FNR forms, then enforce the provider path format."""

    if not isinstance(value, str) or not value.strip():
        raise FirmenakteInputError("A valid Austrian Firmenbuchnummer is required.")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise FirmenakteInputError("A valid Austrian Firmenbuchnummer is required.")
    # Only an optional FN prefix, decimal number and one check letter are
    # accepted. This rejects path, query, fragment and percent-encoding syntax
    # before a URL exists.
    match = re.fullmatch(r"(?i)\s*(?:FN\s*)?0*([1-9]\d{0,8})\s*([a-z])\s*", value)
    if match is None:
        raise FirmenakteInputError("A valid Austrian Firmenbuchnummer is required.")
    canonical = f"{match.group(1)}{match.group(2).lower()}"
    try:
        return normalize_austrian_registration_number(canonical)
    except ValueError as exc:
        raise FirmenakteInputError("A valid Austrian Firmenbuchnummer is required.") from exc


def _json_content_type(response: httpx.Response) -> bool:
    media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    return media_type == "application/json" or media_type.endswith("+json")


def _safe_failure_snapshot(
    classification_status: int,
    *,
    retrieved_at: datetime,
    subject_entity_reference: str,
) -> SourceSnapshot:
    # Empty ProblemDetails is valid under the official schema for 400/500 and
    # lets the existing mapper remain the sole failure-snapshot constructor.
    return map_firmenakte_response(
        {},
        http_status=classification_status,
        retrieved_at=retrieved_at,
        subject_entity_reference=subject_entity_reference,
    )


class FirmenakteClient:
    """Reusable client wrapper that never exposes its API credential."""

    __slots__ = ("_api_key", "_client", "_owns_client", "_clock", "_closed")

    def __init__(
        self,
        *,
        api_key: str,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise FirmenakteConfigurationError("Firmenakte API credential is not configured.")
        self._api_key = api_key
        self._client = http_client or httpx.AsyncClient(
            timeout=FIRMENAKTE_TIMEOUT,
            follow_redirects=False,
        )
        self._owns_client = http_client is None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._closed = False

    @classmethod
    def from_environment(
        cls,
        *,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], datetime] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "FirmenakteClient":
        environment = os.environ if environ is None else environ
        api_key = environment.get(FIRMENAKTE_API_KEY_ENV)
        if api_key is None or not api_key.strip():
            raise FirmenakteConfigurationError("Firmenakte API credential is not configured.")
        return cls(api_key=api_key, http_client=http_client, clock=clock)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(origin={FIRMENAKTE_API_ORIGIN!r}, closed={self._closed!r})"

    async def __aenter__(self) -> "FirmenakteClient":
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def lookup_company(self, registration_number: str) -> FirmenakteLookupResult:
        if self._closed:
            raise RuntimeError("Firmenakte client is closed.")
        fnr = normalize_firmenakte_lookup_fnr(registration_number)
        subject_reference = f"firmenakte-lookup:{fnr}"
        url = f"{FIRMENAKTE_API_ORIGIN}/api/v1/businesses/{fnr}"
        request = httpx.Request(
            "GET",
            url,
            headers={
                "x-api-key": self._api_key,
                "Accept": "application/json",
                "User-Agent": FIRMENAKTE_USER_AGENT,
            },
        )

        try:
            response = await self._client.send(request, stream=True, follow_redirects=False)
        except (httpx.TimeoutException, httpx.TransportError):
            retrieved_at = self._clock()
            snapshot = _safe_failure_snapshot(
                500,
                retrieved_at=retrieved_at,
                subject_entity_reference=subject_reference,
            )
            return FirmenakteLookupResult(snapshot=snapshot, http_status=None)

        retrieved_at = self._clock()
        try:
            if 300 <= response.status_code < 400:
                snapshot = _safe_failure_snapshot(
                    response.status_code,
                    retrieved_at=retrieved_at,
                    subject_entity_reference=subject_reference,
                )
                return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)
            if response.status_code not in {200, 400, 401, 403, 404, 429, 500}:
                snapshot = _safe_failure_snapshot(
                    response.status_code,
                    retrieved_at=retrieved_at,
                    subject_entity_reference=subject_reference,
                )
                return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)
            if response.status_code == 403:
                # Cloudflare can reject non-browser service signatures with an
                # HTML body. Classify the status without reading or retaining
                # that body, and never retry this owner-action condition.
                snapshot = _safe_failure_snapshot(
                    403,
                    retrieved_at=retrieved_at,
                    subject_entity_reference=subject_reference,
                )
                return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)
            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    declared_size = FIRMENAKTE_MAX_RESPONSE_BYTES + 1
                if declared_size < 0 or declared_size > FIRMENAKTE_MAX_RESPONSE_BYTES:
                    snapshot = _safe_failure_snapshot(
                        400,
                        retrieved_at=retrieved_at,
                        subject_entity_reference=subject_reference,
                    )
                    return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)
            if not _json_content_type(response):
                snapshot = _safe_failure_snapshot(
                    400,
                    retrieved_at=retrieved_at,
                    subject_entity_reference=subject_reference,
                )
                return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)

            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > FIRMENAKTE_MAX_RESPONSE_BYTES:
                    snapshot = _safe_failure_snapshot(
                        400,
                        retrieved_at=retrieved_at,
                        subject_entity_reference=subject_reference,
                    )
                    return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)
                body.extend(chunk)
            try:
                payload: Any = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                snapshot = _safe_failure_snapshot(
                    400,
                    retrieved_at=retrieved_at,
                    subject_entity_reference=subject_reference,
                )
                return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)

            snapshot = map_firmenakte_response(
                payload,
                http_status=response.status_code,
                retrieved_at=retrieved_at,
                subject_entity_reference=subject_reference,
            )
            return FirmenakteLookupResult(snapshot=snapshot, http_status=response.status_code)
        except (httpx.TimeoutException, httpx.TransportError):
            snapshot = _safe_failure_snapshot(
                500,
                retrieved_at=retrieved_at,
                subject_entity_reference=subject_reference,
            )
            return FirmenakteLookupResult(snapshot=snapshot, http_status=None)
        finally:
            await response.aclose()

    async def search_companies(self, company_name: str) -> FirmenakteSearchResult:
        """Search one first page by name and retain only identity fields."""

        if self._closed:
            raise RuntimeError("Firmenakte client is closed.")
        if not isinstance(company_name, str) or not company_name.strip() or len(company_name.strip()) > 300:
            raise FirmenakteInputError("A valid company name is required.")
        if any(ord(character) < 32 or ord(character) == 127 for character in company_name):
            raise FirmenakteInputError("A valid company name is required.")
        subject_reference = "firmenakte-search"
        request = httpx.Request(
            "GET",
            f"{FIRMENAKTE_API_ORIGIN}/api/v1/businesses",
            params={
                "search": company_name.strip(),
                "page": "1",
                "pageSize": str(FIRMENAKTE_SEARCH_PAGE_SIZE),
            },
            headers={
                "x-api-key": self._api_key,
                "Accept": "application/json",
                "User-Agent": FIRMENAKTE_USER_AGENT,
            },
        )
        try:
            response = await self._client.send(request, stream=True, follow_redirects=False)
        except (httpx.TimeoutException, httpx.TransportError):
            return FirmenakteSearchResult(
                failure_snapshot=_safe_failure_snapshot(
                    500, retrieved_at=self._clock(), subject_entity_reference=subject_reference
                )
            )
        retrieved_at = self._clock()
        try:
            status = response.status_code
            if status == 403 or 300 <= status < 400 or status not in {200, 400, 401, 403, 429, 500}:
                return FirmenakteSearchResult(
                    failure_snapshot=_safe_failure_snapshot(
                        status, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                    ),
                    http_status=status,
                )
            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    declared_size = FIRMENAKTE_MAX_RESPONSE_BYTES + 1
                if declared_size < 0 or declared_size > FIRMENAKTE_MAX_RESPONSE_BYTES:
                    return FirmenakteSearchResult(
                        failure_snapshot=_safe_failure_snapshot(
                            400, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                        ),
                        http_status=status,
                    )
            if not _json_content_type(response):
                return FirmenakteSearchResult(
                    failure_snapshot=_safe_failure_snapshot(
                        400, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                    ),
                    http_status=status,
                )
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > FIRMENAKTE_MAX_RESPONSE_BYTES:
                    return FirmenakteSearchResult(
                        failure_snapshot=_safe_failure_snapshot(
                            400, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                        ),
                        http_status=status,
                    )
                body.extend(chunk)
            try:
                payload: Any = json.loads(body)
                page = project_firmenakte_search_response(payload) if status == 200 else None
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return FirmenakteSearchResult(
                    failure_snapshot=_safe_failure_snapshot(
                        400, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                    ),
                    http_status=status,
                )
            if status != 200:
                return FirmenakteSearchResult(
                    failure_snapshot=_safe_failure_snapshot(
                        status, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                    ),
                    http_status=status,
                )
            assert page is not None
            complete, completeness_reason = _search_page_is_complete(
                page_number=page.page_number,
                page_size=page.page_size,
                total_records=page.total_records,
                total_pages=page.total_pages,
                returned=len(page.candidates),
            )
            return FirmenakteSearchResult(
                candidates=page.candidates if complete else (),
                http_status=status,
                retrieved_at=retrieved_at,
                page_number=page.page_number,
                page_size=page.page_size,
                total_records=page.total_records,
                total_pages=page.total_pages,
                result_set_complete=complete,
                completeness_reason=completeness_reason,
            )
        except (httpx.TimeoutException, httpx.TransportError):
            return FirmenakteSearchResult(
                failure_snapshot=_safe_failure_snapshot(
                    500, retrieved_at=retrieved_at, subject_entity_reference=subject_reference
                )
            )
        finally:
            await response.aclose()
