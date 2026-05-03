"""Austrian registry provider factory, HTTP transport, and flexible response mapping.

Compass/Wirtschafts-Compass is not wired to any hardcoded proprietary endpoint
here. The HTTP provider uses configurable search/detail paths and a permissive
field mapper so the concrete API contract can be filled in later once the real
documentation and credentials are available.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import quote

import httpx

from config.runtime import (
    AT_REGISTRY_API_KEY,
    AT_REGISTRY_API_URL,
    AT_REGISTRY_COMPANY_DETAIL_PATH,
    AT_REGISTRY_MAX_RETRIES,
    AT_REGISTRY_PROVIDER,
    AT_REGISTRY_RETRY_BACKOFF_SECONDS,
    AT_REGISTRY_SEARCH_PATH,
    AT_REGISTRY_TIMEOUT_SECONDS,
)
from services.registry.mock_provider import MockAustrianRegistryProvider
from services.registry.provider_interface import (
    RegistryProvider,
    RegistryProviderConfigurationError,
    RegistryProviderResponseError,
    RegistryProviderTransportError,
)
from services.registry.schemas import RegistryCompanyData

COMPANY_NAME_KEYS = ("company_name", "companyName", "name", "firma", "firmenwortlaut")
REGISTRATION_NUMBER_KEYS = ("registration_number", "registrationNumber", "fn", "firmenbuchnummer")
LEGAL_FORM_KEYS = ("legal_form", "legalForm", "rechtsform")
SEAT_KEYS = ("seat", "sitz", "city")
ADDRESS_KEYS = ("address", "anschrift", "adresse")
STATUS_KEYS = ("status", "companyStatus", "firmenstatus")
MANAGING_DIRECTOR_KEYS = ("managing_directors", "managingDirectors", "geschaeftsfuehrer", "geschäftsführer", "organs")
SHAREHOLDER_KEYS = ("shareholders", "gesellschafter", "ownerships", "beteiligungen")
SEARCH_RESULT_KEYS = ("results", "companies", "items", "data", "hits")


@dataclass(frozen=True)
class ProviderPaths:
    search_path: str
    company_detail_path: str


def _minimize_text_field(value: str | None, *, max_length: int) -> str:
    """Constrain outbound provider fields to the minimum necessary lookup data."""

    compact = " ".join((value or "").split())
    return compact[:max_length].strip()


def _candidate_values(payload: dict[str, Any], keys: Iterable[str]) -> list[Any]:
    values: list[Any] = []
    for key in keys:
        if key in payload:
            values.append(payload[key])
    return values


def _first_scalar(payload: dict[str, Any], keys: Iterable[str]) -> str | None:
    for value in _candidate_values(payload, keys):
        if isinstance(value, str):
            compact = " ".join(value.split()).strip()
            if compact:
                return compact
    return None


def _first_nested_scalar(payload: dict[str, Any], paths: Iterable[tuple[str, ...]]) -> str | None:
    for path in paths:
        current: Any = payload
        for key in path:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        if isinstance(current, str):
            compact = " ".join(current.split()).strip()
            if compact:
                return compact
    return None


def _string_list_from_value(value: Any) -> list[str]:
    if isinstance(value, str):
        compact = " ".join(value.split()).strip()
        return [compact] if compact else []
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        if isinstance(item, str):
            compact = " ".join(item.split()).strip()
            if compact:
                result.append(compact)
        elif isinstance(item, dict):
            person_name = (
                _first_scalar(item, ("name", "fullName", "personName", "displayName"))
                or _first_nested_scalar(item, (("person", "name"), ("person", "fullName")))
            )
            if person_name:
                result.append(person_name)
    return result


def _extract_managing_directors(payload: dict[str, Any]) -> list[str]:
    direct = _string_list_from_value(payload.get("managing_directors"))
    if direct:
        return direct
    for key in MANAGING_DIRECTOR_KEYS:
        value = payload.get(key)
        directors = _string_list_from_value(value)
        if directors:
            return directors
        if key == "organs" and isinstance(value, list):
            organ_names: list[str] = []
            for organ in value:
                if not isinstance(organ, dict):
                    continue
                role_text = " ".join(
                    filter(
                        None,
                        [
                            _first_scalar(organ, ("role", "function", "type", "bezeichnung")),
                            _first_nested_scalar(organ, (("role", "name"),)),
                        ],
                    )
                ).lower()
                if not role_text:
                    continue
                if "geschaeftsf" not in role_text and "geschäftsf" not in role_text and "managing" not in role_text:
                    continue
                organ_names.extend(
                    _string_list_from_value(organ.get("persons"))
                    or _string_list_from_value(organ.get("members"))
                    or _string_list_from_value([organ])
                )
            if organ_names:
                return organ_names
    return []


def _normalize_shareholder_item(item: dict[str, Any]) -> dict[str, str | float | None] | None:
    name = _first_scalar(item, ("name", "companyName", "personName", "gesellschafter", "shareholder"))
    if not name:
        name = _first_nested_scalar(item, (("shareholder", "name"), ("participant", "name"), ("owner", "name")))
    if not name:
        return None
    percentage_value: float | None = None
    for raw in _candidate_values(item, ("percentage", "ownershipPercent", "anteil", "beteiligung")):
        if isinstance(raw, (int, float)):
            percentage_value = float(raw)
            break
        if isinstance(raw, str):
            compact = raw.replace("%", "").replace(",", ".").strip()
            try:
                percentage_value = float(compact)
                break
            except ValueError:
                continue
    return {
        "name": name,
        "role": _first_scalar(item, ("role", "type", "kind")),
        "ownership_percent": percentage_value,
    }


def _extract_shareholders(payload: dict[str, Any]) -> list[dict[str, str | float | None]]:
    for key in SHAREHOLDER_KEYS:
        value = payload.get(key)
        if isinstance(value, list):
            normalized = [_normalize_shareholder_item(item) for item in value if isinstance(item, dict)]
            return [item for item in normalized if item is not None]
        if isinstance(value, dict):
            maybe_items = value.get("items") or value.get("entries")
            if isinstance(maybe_items, list):
                normalized = [_normalize_shareholder_item(item) for item in maybe_items if isinstance(item, dict)]
                return [item for item in normalized if item is not None]
    return []


def map_registry_company_payload(payload: dict[str, Any]) -> RegistryCompanyData:
    """Map a flexible provider response object into the internal registry schema."""

    company_name = _first_scalar(payload, COMPANY_NAME_KEYS) or _first_nested_scalar(payload, (("company", "name"), ("firma", "wortlaut")))
    registration_number = _first_scalar(payload, REGISTRATION_NUMBER_KEYS) or _first_nested_scalar(
        payload,
        (("company", "registrationNumber"), ("company", "fn"), ("register", "number")),
    )
    if not company_name:
        raise RegistryProviderResponseError("Registry provider response did not contain a recognizable company name.")
    return RegistryCompanyData.model_validate(
        {
            "company_name": company_name,
            "registration_number": registration_number,
            "legal_form": _first_scalar(payload, LEGAL_FORM_KEYS)
            or _first_nested_scalar(payload, (("company", "legalForm"), ("rechtsform", "bezeichnung"))),
            "seat": _first_scalar(payload, SEAT_KEYS)
            or _first_nested_scalar(payload, (("address", "city"), ("anschrift", "ort"), ("sitz", "ort"))),
            "address": _first_scalar(payload, ADDRESS_KEYS)
            or _first_nested_scalar(payload, (("address", "full"), ("anschrift", "full"), ("anschrift", "adresse"))),
            "status": _first_scalar(payload, STATUS_KEYS)
            or _first_nested_scalar(payload, (("status", "name"), ("companyStatus", "label"))),
            "managing_directors": _extract_managing_directors(payload),
            "shareholders": _extract_shareholders(payload),
            "raw_source": None,
        }
    )


def extract_registry_companies_from_search_payload(payload: Any) -> list[RegistryCompanyData]:
    """Normalize a search response into registry-company candidates."""

    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = None
        for key in SEARCH_RESULT_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                items = value
                break
        if items is None and any(isinstance(value, dict) for value in payload.values()):
            nested_lists = [value for value in payload.values() if isinstance(value, list)]
            items = nested_lists[0] if nested_lists else [payload]
        elif items is None:
            items = [payload]
    else:
        raise RegistryProviderResponseError("Registry search response was neither an object nor a list.")

    normalized: list[RegistryCompanyData] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            normalized.append(map_registry_company_payload(item))
        except RegistryProviderResponseError:
            continue
    return normalized


class AustrianRegistryHttpProvider(RegistryProvider):
    """HTTP-backed provider with configurable paths and provider identity."""

    def __init__(
        self,
        *,
        provider_name: str,
        api_url: str,
        api_key: str,
        paths: ProviderPaths,
        timeout_seconds: float = AT_REGISTRY_TIMEOUT_SECONDS,
        max_retries: int = AT_REGISTRY_MAX_RETRIES,
        retry_backoff_seconds: float = AT_REGISTRY_RETRY_BACKOFF_SECONDS,
    ):
        if not api_url or not api_key:
            raise RegistryProviderConfigurationError("Austrian registry provider requires API URL and API key.")
        self.provider_name = provider_name
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._paths = paths
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._retry_backoff_seconds = max(0.0, retry_backoff_seconds)

    async def search_company(self, query: str) -> list[RegistryCompanyData]:
        minimized_query = _minimize_text_field(query, max_length=160)
        if not minimized_query:
            return []
        payload = await self._request("GET", self._paths.search_path, params={"q": minimized_query})
        return extract_registry_companies_from_search_payload(payload)

    async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
        minimized_reg_no = _minimize_text_field(reg_no, max_length=64)
        if not minimized_reg_no:
            return None
        path = self._paths.company_detail_path.format(reg_no=quote(minimized_reg_no, safe=""))
        payload = await self._request("GET", path)
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise RegistryProviderResponseError("Registry lookup response was not an object.")
        return map_registry_company_payload(payload)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> Any:
        url = f"{self._api_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        timeout = httpx.Timeout(self._timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await client.request(method, url, headers=headers, params=params)
                    if response.status_code == 404:
                        return None
                    response.raise_for_status()
                    return response.json()
                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    if attempt >= self._max_retries:
                        raise RegistryProviderTransportError("Registry provider request failed.") from exc
                    await asyncio.sleep(self._retry_backoff_seconds * (attempt + 1))
                except httpx.HTTPStatusError as exc:
                    status_code = exc.response.status_code
                    if 500 <= status_code < 600 and attempt < self._max_retries:
                        await asyncio.sleep(self._retry_backoff_seconds * (attempt + 1))
                        continue
                    raise RegistryProviderTransportError(f"Registry provider returned HTTP {status_code}.") from exc
                except ValueError as exc:
                    raise RegistryProviderResponseError("Registry provider returned invalid JSON.") from exc
        return None


def build_provider_paths() -> ProviderPaths:
    """Load configurable search/detail paths without assuming a provider contract.

    The defaults are generic placeholders so local tests and future Compass
    integration share the same transport code without claiming these are the
    real Compass endpoints.
    """

    search_path = (AT_REGISTRY_SEARCH_PATH or "/companies/search").strip()
    detail_path = (AT_REGISTRY_COMPANY_DETAIL_PATH or "/companies/{reg_no}").strip()
    if not search_path.startswith("/") or not detail_path.startswith("/"):
        raise RegistryProviderConfigurationError("Registry provider paths must start with '/'.")
    if "{reg_no}" not in detail_path:
        raise RegistryProviderConfigurationError("Registry company detail path must contain '{reg_no}'.")
    return ProviderPaths(search_path=search_path, company_detail_path=detail_path)


def build_austrian_registry_provider() -> RegistryProvider:
    """Construct the configured provider without hardcoding a Compass contract."""

    provider_name = (AT_REGISTRY_PROVIDER or "generic").strip().lower()
    if provider_name == "mock":
        return MockAustrianRegistryProvider()
    if provider_name in {"generic", "compass"}:
        return AustrianRegistryHttpProvider(
            provider_name=provider_name,
            api_url=AT_REGISTRY_API_URL,
            api_key=AT_REGISTRY_API_KEY,
            paths=build_provider_paths(),
        )
    raise RegistryProviderConfigurationError(f"Unsupported AT_REGISTRY_PROVIDER value '{provider_name}'.")
