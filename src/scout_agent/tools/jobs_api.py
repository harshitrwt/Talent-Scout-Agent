import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Protocol

import httpx
from langchain_core.tools import tool

from ..config import (
    ADZUNA_APP_ID,
    ADZUNA_APP_KEY,
    ADZUNA_COUNTRY,
    JOBS_API_TIMEOUT_SECONDS,
    JOBS_PROVIDER,
)
from ..schemas import JobPosting


# Supported country codes per Adzuna API docs (developer.adzuna.com):
# lowercase ISO 3166-1 alpha-2 codes used in /v1/api/jobs/{country}/search/{page}.
ADZUNA_SUPPORTED_COUNTRIES: set[str] = {
    "at", "au", "br", "ca", "de", "fr", "gb", "in", "nz", "pl", "us", "za",
}

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "br": "BRL",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "nz": "NZD",
    "pl": "PLN",
    "us": "USD",
    "za": "ZAR",
}

LOCATION_TO_COUNTRY: dict[str, str] = {
    "bangalore": "in",
    "bengaluru": "in",
    "noida": "in",
    "delhi": "in",
    "new delhi": "in",
    "mumbai": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "india": "in",
    "texas": "us",
    "new york": "us",
    "austin": "us",
    "san francisco": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "usa": "us",
    "us": "us",
    "united states": "us",
    "london": "gb",
    "manchester": "gb",
    "uk": "gb",
    "united kingdom": "gb",
    "toronto": "ca",
    "vancouver": "ca",
    "canada": "ca",
    "sydney": "au",
    "melbourne": "au",
    "australia": "au",
    "berlin": "de",
    "munich": "de",
    "germany": "de",
    "paris": "fr",
    "france": "fr",
    "warsaw": "pl",
    "poland": "pl",
    "auckland": "nz",
    "new zealand": "nz",
    "sao paulo": "br",
    "brazil": "br",
    "cape town": "za",
    "johannesburg": "za",
    "south africa": "za",
    "vienna": "at",
    "austria": "at",
}


def location_to_country(location: str, default: str = ADZUNA_COUNTRY) -> str:
    """Deterministically map a city/state/country string to an Adzuna country code."""
    text = location.strip().lower()
    if not text:
        return default
    for token in (t.strip() for t in text.split(",")):
        if token in LOCATION_TO_COUNTRY:
            return LOCATION_TO_COUNTRY[token]
    for key, code in LOCATION_TO_COUNTRY.items():
        if key in text:
            return code
    return default


_REPO_ROOT = Path(__file__).resolve().parents[3]
_CACHE_DIR = _REPO_ROOT / ".cache" / "jobs_api"
_CACHE_TTL_SECONDS = 24 * 60 * 60
_LAST_CALL_META: dict[str, Any] = {
    "cache_hit": False,
    "provider": "",
    "status_code": None,
    "raw_count": 0,
    "api_message": None,
    "predicted_salaries_excluded": 0,
    "jobicy_keyword_fallback": None,
}


def get_last_call_meta() -> dict[str, Any]:
    """Return metadata (cache_hit, provider) from the most recent search_jobs call."""
    return dict(_LAST_CALL_META)


def _cache_path(provider_name: str, params: dict[str, Any]) -> Path:
    key_payload = json.dumps({"provider": provider_name, "params": params}, sort_keys=True)
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    return _CACHE_DIR / f"{provider_name.lower()}_{digest}.json"


def _read_cache(path: Path) -> list[JobPosting] | None:
    if not path.exists():
        return None
    if (time.time() - path.stat().st_mtime) >= _CACHE_TTL_SECONDS:
        return None
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        if not items:
            return None
        return [JobPosting.model_validate(item) for item in items]
    except Exception:
        return None


def _write_cache(path: Path, postings: list[JobPosting]) -> None:
    if not postings:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([p.model_dump() for p in postings], indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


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


_JOBICY_PERIOD_MAP: dict[str, str] = {
    "hour": "hourly",
    "hourly": "hourly",
    "hr": "hourly",
    "month": "monthly",
    "monthly": "monthly",
    "mo": "monthly",
    "year": "annual",
    "yearly": "annual",
    "annual": "annual",
    "annually": "annual",
}


def _map_jobicy_period(raw_period: Any, has_salary: bool) -> str | None:
    """Map Jobicy's salaryPeriod string to hourly/monthly/annual."""
    if not has_salary:
        return None
    if not raw_period:
        return "annual"
    return _JOBICY_PERIOD_MAP.get(str(raw_period).strip().lower(), "annual")


_GENERIC_TITLE_WORDS = {
    "senior", "junior", "mid", "lead", "staff", "principal", "intern",
    "engineer", "developer", "manager", "specialist", "associate", "remote",
}


def _pick_single_keyword(title: str) -> str | None:
    """Return the most specific single keyword for a multi-word title, or None if single-word."""
    words = re.findall(r"[a-zA-Z]+", title.lower())
    if len(words) <= 1:
        return None
    specific = [w for w in words if w not in _GENERIC_TITLE_WORDS and len(w) >= 3]
    if specific:
        # For 'Data Analyst' -> 'analyst' (specific domain noun at end); for 'Python Engineer' -> 'python'.
        return specific[-1]
    return words[-1]


def _parse_jobicy_items(raw_jobs: list[dict[str, Any]], location: str) -> list[JobPosting]:
    postings: list[JobPosting] = []
    for item in raw_jobs:
        sal_min = item.get("salaryMin")
        sal_max = item.get("salaryMax")
        has_salary = sal_min not in (None, "", 0) or sal_max not in (None, "", 0)
        currency = str(item.get("salaryCurrency") or "").strip().upper() or None
        postings.append(
            JobPosting(
                id=f"jobicy-{item.get('id', '')}",
                title=str(item.get("jobTitle") or "").strip(),
                company=str(item.get("companyName") or "Unknown").strip(),
                location=str(item.get("jobGeo") or location or "Remote").strip(),
                description=str(item.get("jobDescription") or item.get("jobExcerpt") or "").strip(),
                salary_min=float(sal_min) if sal_min not in (None, "", 0) else None,
                salary_max=float(sal_max) if sal_max not in (None, "", 0) else None,
                salary_period=_map_jobicy_period(item.get("salaryPeriod"), has_salary),
                currency=currency,
                posted_at=item.get("pubDate") or None,
                url=item.get("url") or None,
            )
        )
    return postings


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
        params: dict[str, Any] = {
            "count": max(1, min(results_per_page, 50)),
            "tag": title,
        }
        # Jobicy's `geo` parameter only accepts region/country names, not cities/states.
        loc_lower = location.strip().lower()
        if loc_lower in ("usa", "us", "united states", "uk", "canada", "europe", "australia", "germany", "france", "poland", "spain", "brazil", "mexico", "japan", "india", "latam"):
            params["geo"] = "usa" if loc_lower in ("us", "united states") else loc_lower

        # Check 24h on-disk cache before calling external API
        cache_file = _cache_path("jobicy", params)
        cached = _read_cache(cache_file)
        if cached is not None:
            _LAST_CALL_META.update(
                {"cache_hit": True, "provider": "Jobicy", "status_code": "cached", "raw_count": len(cached), "api_message": None}
            )
            return cached

        _LAST_CALL_META.update(
            {
                "cache_hit": False,
                "provider": "Jobicy",
                "status_code": None,
                "raw_count": 0,
                "api_message": None,
                "jobicy_keyword_fallback": None,
            }
        )
        try:
            with httpx.Client(timeout=JOBS_API_TIMEOUT_SECONDS) as client:
                resp = client.get(self.BASE_URL, params=params)
                _LAST_CALL_META["status_code"] = resp.status_code
                if resp.status_code == 204 or not resp.content.strip():
                    return f"Jobicy API returned HTTP {resp.status_code} (empty body)."
                resp.raise_for_status()
                try:
                    payload = resp.json()
                except ValueError:
                    return f"Jobicy API returned non-JSON response (HTTP {resp.status_code})."
        except Exception as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                _LAST_CALL_META["status_code"] = exc.response.status_code
            return _handle_http_error("Jobicy", exc)

        api_msg = payload.get("message") or payload.get("error")
        if api_msg:
            _LAST_CALL_META["api_message"] = str(api_msg)

        raw_jobs = payload.get("jobs", []) or []
        _LAST_CALL_META["raw_count"] = len(raw_jobs)
        postings = _parse_jobicy_items(raw_jobs, location)

        # Fallback: if multi-word tag returned 0, retry once with most specific single keyword
        if not postings:
            kw = _pick_single_keyword(title)
            if kw:
                kw_params = {**params, "tag": kw}
                try:
                    with httpx.Client(timeout=JOBS_API_TIMEOUT_SECONDS) as client:
                        kw_resp = client.get(self.BASE_URL, params=kw_params)
                        _LAST_CALL_META["status_code"] = kw_resp.status_code
                        if kw_resp.status_code != 204 and kw_resp.content.strip():
                            kw_resp.raise_for_status()
                            kw_payload = kw_resp.json()
                            kw_raw = kw_payload.get("jobs", []) or []
                            kw_postings = _parse_jobicy_items(kw_raw, location)
                            title_words = [
                                w for w in re.findall(r"[a-zA-Z]+", title.lower())
                                if w not in _GENERIC_TITLE_WORDS and len(w) >= 3
                            ] or [kw]
                            postings = [
                                p for p in kw_postings
                                if any(w in p.title.lower() for w in title_words)
                            ]
                            _LAST_CALL_META["raw_count"] = len(kw_raw)
                            _LAST_CALL_META["jobicy_keyword_fallback"] = (
                                f"Jobicy tag '{title}' returned 0; retried with keyword '{kw}' "
                                f"and matched {len(postings)}/{len(kw_raw)} postings by title."
                            )
                except Exception:
                    pass

        _write_cache(cache_file, postings)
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

        # Check 24h on-disk cache (exclude app_id/app_key from cache key)
        cache_params = {
            "country": self.country,
            "page": max(1, page),
            "what": title,
            "where": location,
            "results_per_page": max(1, min(results_per_page, 50)),
        }
        cache_file = _cache_path("adzuna", cache_params)
        cached = _read_cache(cache_file)
        if cached is not None:
            _LAST_CALL_META.update(
                {"cache_hit": True, "provider": "Adzuna", "status_code": "cached", "raw_count": len(cached), "api_message": None}
            )
            return cached

        _LAST_CALL_META.update(
            {"cache_hit": False, "provider": "Adzuna", "status_code": None, "raw_count": 0, "api_message": None}
        )
        try:
            with httpx.Client(timeout=JOBS_API_TIMEOUT_SECONDS) as client:
                resp = client.get(url, params=params)
                _LAST_CALL_META["status_code"] = resp.status_code
                if resp.status_code == 204 or not resp.content.strip():
                    return f"Adzuna API returned HTTP {resp.status_code} (empty body)."
                resp.raise_for_status()
                try:
                    payload = resp.json()
                except ValueError:
                    return f"Adzuna API returned non-JSON response (HTTP {resp.status_code})."
        except Exception as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                _LAST_CALL_META["status_code"] = exc.response.status_code
            return _handle_http_error("Adzuna", exc)

        raw_jobs = payload.get("results", []) or []
        _LAST_CALL_META["raw_count"] = len(raw_jobs)
        postings: list[JobPosting] = []
        predicted_excluded = 0
        for item in raw_jobs:
            is_predicted = str(item.get("salary_is_predicted") or "0").strip().lower() in ("1", "true", "yes")
            if is_predicted and (item.get("salary_min") is not None or item.get("salary_max") is not None):
                predicted_excluded += 1
                sal_min = None
                sal_max = None
            else:
                sal_min = item.get("salary_min")
                sal_max = item.get("salary_max")
            company = (item.get("company") or {}).get("display_name") or "Unknown"
            loc = (item.get("location") or {}).get("display_name") or location or "Unknown"
            currency = (
                (item.get("currency") or COUNTRY_TO_CURRENCY.get(self.country.lower()))
                if (sal_min is not None or sal_max is not None)
                else None
            )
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
                    currency=currency,
                    posted_at=item.get("created") or None,
                    url=item.get("redirect_url") or None,
                )
            )
        _LAST_CALL_META["predicted_salaries_excluded"] = predicted_excluded
        _write_cache(cache_file, postings)
        return postings


def get_jobs_provider(country_code: str | None = None, location: str = "") -> JobsProvider:
    """Route Remote/Anywhere -> Jobicy; specific locations -> Adzuna if keys exist; allow JOBS_PROVIDER override."""
    override = JOBS_PROVIDER
    is_remote = location.strip().lower() in ("", "remote", "anywhere", "global", "worldwide")

    if override == "jobicy":
        return JobicyProvider()

    if override == "adzuna" or (override == "auto" and not is_remote and ADZUNA_APP_ID and ADZUNA_APP_KEY):
        if not (ADZUNA_APP_ID and ADZUNA_APP_KEY):
            raise ValueError("JOBS_PROVIDER=adzuna requires ADZUNA_APP_ID and ADZUNA_APP_KEY.")
        code = (country_code or ADZUNA_COUNTRY).strip().lower()
        if code not in ADZUNA_SUPPORTED_COUNTRIES:
            code = ADZUNA_COUNTRY
        return AdzunaProvider(ADZUNA_APP_ID, ADZUNA_APP_KEY, code)

    return JobicyProvider()


@tool
def search_jobs(
    title: str,
    location: str = "",
    page: int = 1,
    results_per_page: int = 20,
    country_code: str = "",
) -> list[dict[str, Any]] | str:
    """Search live job postings by title, location, and optional 2-letter country_code.

    Returns a list of normalized JobPosting dicts on success, or a clear
    error message string if the request times out, hits rate limits, or fails.
    """
    resolved_code = country_code or location_to_country(location)
    provider = get_jobs_provider(country_code=resolved_code, location=location)
    _LAST_CALL_META.update(
        {
            "cache_hit": False,
            "provider": type(provider).__name__,
            "status_code": None,
            "raw_count": 0,
            "api_message": None,
            "predicted_salaries_excluded": 0,
            "jobicy_keyword_fallback": None,
        }
    )
    result = provider.search(
        title=title,
        location=location,
        page=page,
        results_per_page=results_per_page,
    )
    if isinstance(result, str):
        return result
    return [posting.model_dump() for posting in result]
