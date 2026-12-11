import sys
from pathlib import Path
from typing import Any, Protocol

# pyrefly: ignore[missing-import]
import httpx
# pyrefly: ignore[missing-import]
from langchain_core.tools import tool

# Ensure root-level schemas.py is importable whether invoked as module or script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from schemas import JobPosting  # noqa: E402
from src.scout_agent.config import (  # noqa: E402
    ADZUNA_APP_ID,
    ADZUNA_APP_KEY,
    ADZUNA_COUNTRY,
    JOBS_API_TIMEOUT_SECONDS,
    JOBS_PROVIDER,
)


class JobsProvider(Protocol):
    """Clean, swappable interface for any external jobs API."""

    def search(
        self,
        title: str,
        location: str,
        page: int = 1,
        results_per_page: int = 20,
    ) -> list[JobPosting] | str:
        """Fetch and normalize job postings, or return an error string."""
        ...


def _handle_http_error(provider_name: str, exc: Exception) -> str:
    """Convert network/HTTP exceptions into a clear message for the agent."""
    if isinstance(exc, httpx.TimeoutException):
        return (
            f"{provider_name} API timed out after {JOBS_API_TIMEOUT_SECONDS}s. "
            "Try again or narrow/broaden the query."
        )
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return (
                f"{provider_name} API rate limit exceeded (HTTP 429). "
                "Wait briefly or continue with already-collected postings."
            )
        return f"{provider_name} API returned HTTP {status}: {exc.response.text[:200]}"
    if isinstance(exc, httpx.HTTPError):
        return f"{provider_name} network error: {exc}"
    return f"{provider_name} unexpected error: {exc}"


class JobicyProvider:
    """Public Jobicy remote-jobs API provider (no API key required)."""

    BASE_URL = "https://jobicy.com/api/v2/remote-jobs"

    def search(
        self,
        title: str,
        location: str = "",
        page: int = 1,
        results_per_page: int = 20,
    ) -> list[JobPosting] | str:
        # Jobicy supports count (1-50) and tag; geo is optional.
        params: dict[str, Any] = {
            "count": max(1, min(results_per_page, 50)),
            "tag": title,
        }
        if location and location.lower() not in ("remote", "anywhere", "global"):
            params["geo"] = location.lower()

        try:
            with httpx.Client(timeout=JOBS_API_TIMEOUT_SECONDS) as client:
                resp = client.get(self.BASE_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            return _handle_http_error("Jobicy", exc)

        raw_jobs = payload.get("jobs", []) or []
        postings: list[JobPosting] = []
        for item in raw_jobs:
            sal_min = item.get("annualSalaryMin")
            sal_max = item.get("annualSalaryMax")
            postings.append(
                JobPosting(
                    id=f"jobicy-{item.get('id', '')}",
                    title=str(item.get("jobTitle") or "").strip(),
                    company=str(item.get("companyName") or "Unknown").strip(),
                    location=str(item.get("jobGeo") or location or "Remote").strip(),
                    description=str(item.get("jobDescription") or item.get("jobExcerpt") or "").strip(),
                    salary_min=float(sal_min) if sal_min not in (None, "", 0) else None,
                    salary_max=float(sal_max) if sal_max not in (None, "", 0) else None,
                    salary_period="annual" if (sal_min or sal_max) else None,
                    currency=item.get("salaryCurrency") or None,
                    posted_at=item.get("pubDate") or None,
                    url=item.get("url") or None,
                )
            )
        return postings


class AdzunaProvider:
    """Adzuna Jobs API provider (requires ADZUNA_APP_ID and ADZUNA_APP_KEY)."""

    def __init__(self, app_id: str, app_key: str, country: str = "us") -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.country = country

    def search(
        self,
        title: str,
        location: str = "",
        page: int = 1,
        results_per_page: int = 20,
    ) -> list[JobPosting] | str:
        url = f"https://api.adzuna.com/v1/api/jobs/{self.country}/search/{max(1, page)}"
        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": title,
            "results_per_page": max(1, min(results_per_page, 50)),
            "content-type": "application/json",
        }
        if location:
            params["where"] = location

        try:
            with httpx.Client(timeout=JOBS_API_TIMEOUT_SECONDS) as client:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            return _handle_http_error("Adzuna", exc)

        raw_jobs = payload.get("results", []) or []
        postings: list[JobPosting] = []
        for item in raw_jobs:
            sal_min = item.get("salary_min")
            sal_max = item.get("salary_max")
            company = (item.get("company") or {}).get("display_name") or "Unknown"
            loc = (item.get("location") or {}).get("display_name") or location or "Unknown"
            postings.append(
                JobPosting(
                    id=f"adzuna-{item.get('id', '')}",
                    title=str(item.get("title") or "").strip(),
                    company=str(company).strip(),
                    location=str(loc).strip(),
                    description=str(item.get("description") or "").strip(),
                    salary_min=float(sal_min) if sal_min is not None else None,
                    salary_max=float(sal_max) if sal_max is not None else None,
                    salary_period="annual" if (sal_min is not None or sal_max is not None) else None,
                    currency=None,
                    posted_at=item.get("created") or None,
                    url=item.get("redirect_url") or None,
                )
            )
        return postings


def get_jobs_provider() -> JobsProvider:
    """Return the active JobsProvider based on config/credentials."""
    use_adzuna = JOBS_PROVIDER == "adzuna" or (
        JOBS_PROVIDER == "auto" and bool(ADZUNA_APP_ID and ADZUNA_APP_KEY)
    )
    if use_adzuna:
        if not (ADZUNA_APP_ID and ADZUNA_APP_KEY):
            raise ValueError("JOBS_PROVIDER=adzuna requires ADZUNA_APP_ID and ADZUNA_APP_KEY.")
        return AdzunaProvider(ADZUNA_APP_ID, ADZUNA_APP_KEY, ADZUNA_COUNTRY)
    return JobicyProvider()


@tool
def search_jobs(
    title: str,
    location: str = "",
    page: int = 1,
    results_per_page: int = 20,
) -> list[dict[str, Any]] | str:
    """Search live job postings by title and location.

    Returns a list of normalized JobPosting dicts on success, or a clear
    error message string if the request times out, hits rate limits, or fails.
    """
    provider = get_jobs_provider()
    result = provider.search(
        title=title,
        location=location,
        page=page,
        results_per_page=results_per_page,
    )
    if isinstance(result, str):
        return result
    return [posting.model_dump() for posting in result]
