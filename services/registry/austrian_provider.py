"""HTTP provider abstraction for Austrian commercial registry APIs."""

from __future__ import annotations

import asyncio
from urllib.parse import quote

import httpx

from config.runtime import (
    AT_REGISTRY_API_KEY,
    AT_REGISTRY_API_URL,
    AT_REGISTRY_MAX_RETRIES,
    AT_REGISTRY_RETRY_BACKOFF_SECONDS,
    AT_REGISTRY_TIMEOUT_SECONDS,
)
from services.registry.provider_interface import (
    RegistryProvider,
    RegistryProviderConfigurationError,
    RegistryProviderTransportError,
)
from services.registry.schemas import RegistryCompanyData


class AustrianRegistryProvider(RegistryProvider):
    """Thin HTTP client that keeps external provider specifics out of reconciliation."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        timeout_seconds: float = AT_REGISTRY_TIMEOUT_SECONDS,
        max_retries: int = AT_REGISTRY_MAX_RETRIES,
        retry_backoff_seconds: float = AT_REGISTRY_RETRY_BACKOFF_SECONDS,
    ):
        if not api_url or not api_key:
            raise RegistryProviderConfigurationError("Austrian registry provider requires API URL and API key.")
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._retry_backoff_seconds = max(0.0, retry_backoff_seconds)

    async def search_company(self, query: str) -> list[RegistryCompanyData]:
        minimized_query = _minimize_text_field(query, max_length=160)
        if not minimized_query:
            return []
        payload = await self._request("GET", "/companies/search", params={"q": minimized_query})
        items = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise RegistryProviderTransportError("Registry search response did not contain a results list.")
        return [self._parse_company(item) for item in items if isinstance(item, dict)]

    async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
        minimized_reg_no = _minimize_text_field(reg_no, max_length=64)
        if not minimized_reg_no:
            return None
        payload = await self._request("GET", f"/companies/{quote(minimized_reg_no, safe='')}")
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise RegistryProviderTransportError("Registry lookup response was not an object.")
        return self._parse_company(payload)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> dict | None:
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
                    raise RegistryProviderTransportError("Registry provider returned invalid JSON.") from exc
        return None

    @staticmethod
    def _parse_company(payload: dict) -> RegistryCompanyData:
        # Keep field mapping narrow so only company-identifying data crosses the boundary.
        return RegistryCompanyData.model_validate(
            {
                "company_name": payload.get("company_name") or payload.get("name"),
                "registration_number": payload.get("registration_number") or payload.get("firmenbuchnummer"),
                "legal_form": payload.get("legal_form"),
                "address": payload.get("address"),
                "seat": payload.get("seat"),
                "status": payload.get("status"),
                "managing_directors": payload.get("managing_directors") or [],
                "raw_source": None,
            }
        )


def build_austrian_registry_provider() -> AustrianRegistryProvider:
    """Construct the configured real provider and fail fast on missing config."""

    return AustrianRegistryProvider(api_url=AT_REGISTRY_API_URL, api_key=AT_REGISTRY_API_KEY)


def _minimize_text_field(value: str | None, *, max_length: int) -> str:
    """Constrain outbound provider fields to the minimum necessary lookup data."""

    compact = " ".join((value or "").split())
    return compact[:max_length].strip()
