"""Provider abstraction for Austrian registry data sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from services.registry.schemas import RegistryCompanyData


class RegistryProviderError(Exception):
    """Base provider failure that callers can downgrade without crashing."""


class RegistryProviderConfigurationError(RegistryProviderError):
    """Provider is enabled but missing required runtime configuration."""


class RegistryProviderTransportError(RegistryProviderError):
    """Provider request failed due to timeout, connectivity, or invalid payload."""


class RegistryProviderResponseError(RegistryProviderError):
    """Provider answered, but the response shape was unusable for reconciliation."""


class RegistryProvider(ABC):
    """Minimal provider contract so later APIs can be swapped cleanly."""

    provider_name = "unknown"

    @abstractmethod
    async def search_company(self, query: str) -> list[RegistryCompanyData]:
        """Return candidate companies for a minimal search query."""

    @abstractmethod
    async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
        """Return one company by official registration number when available."""

    def telemetry_details(self) -> dict[str, Any]:
        """Expose privacy-safe provider metadata for logs and metrics."""

        return {"provider_name": self.provider_name}
