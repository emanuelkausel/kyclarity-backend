"""Mock provider for unit and endpoint tests."""

from __future__ import annotations

from services.registry.matching import normalize_company_name, normalize_registration_number
from services.registry.provider_interface import RegistryProvider
from services.registry.schemas import RegistryCompanyData


class MockAustrianRegistryProvider(RegistryProvider):
    """In-memory provider that mimics the real provider contract."""

    provider_name = "mock"

    def __init__(self, companies: list[RegistryCompanyData] | None = None):
        self._companies = companies or []

    async def search_company(self, query: str) -> list[RegistryCompanyData]:
        normalized_query = normalize_company_name(query)
        if not normalized_query:
            return []
        return [
            company
            for company in self._companies
            if normalized_query in normalize_company_name(company.company_name)
        ]

    async def get_company_by_registration_number(self, reg_no: str) -> RegistryCompanyData | None:
        normalized_reg_no = normalize_registration_number(reg_no)
        for company in self._companies:
            if normalize_registration_number(company.registration_number) == normalized_reg_no:
                return company
        return None
