from collections import Counter
from datetime import datetime, timedelta, timezone
import re
import statistics
from typing import Any, Iterable

from ..schemas import JobPosting

# Bounds for sanity-checking normalized annual salaries (ignores 0, negative, or absurd typos).
MIN_VALID_ANNUAL_SALARY = 1_000.0
MAX_VALID_ANNUAL_SALARY = 20_000_000.0

_PERIOD_MULTIPLIERS: dict[str, float] = {
    "hour": 2080.0,
    "hourly": 2080.0,
    "hr": 2080.0,
    "month": 12.0,
    "monthly": 12.0,
    "mo": 12.0,
    "year": 1.0,
    "yearly": 1.0,
    "annual": 1.0,
    "annually": 1.0,
}

_SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
}


def _parse_datetime(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 date/datetime string into a UTC-aware datetime."""
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_demand_metrics(
    postings: list[JobPosting],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute posting count, 7d/30d recency shares, and top 5 hiring employers."""
    total = len(postings)
    if total == 0:
        return {
            "total_postings": 0,
            "posted_last_7d": 0,
            "posted_last_30d": 0,
            "share_last_7d_pct": 0.0,
            "share_last_30d_pct": 0.0,
            "top_employers": [],
        }

    ref_now = now or datetime.now(timezone.utc)
    cutoff_7d = ref_now - timedelta(days=7)
    cutoff_30d = ref_now - timedelta(days=30)

    count_7d = 0
    count_30d = 0
    employers: Counter[str] = Counter()

    for p in postings:
        dt = _parse_datetime(p.posted_at)
        if dt is not None:
            if dt >= cutoff_7d:
                count_7d += 1
            if dt >= cutoff_30d:
                count_30d += 1

        company = (p.company or "").strip()
        if company and company.lower() != "unknown":
            employers[company] += 1

    top_employers = [
        {"company": name, "count": count}
        for name, count in employers.most_common(5)
    ]
    concentration_warning: str | None = None
    if total >= 2 and top_employers:
        top_name = top_employers[0]["company"]
        top_cnt = top_employers[0]["count"]
        share = top_cnt / total
        if share > 0.40:
            concentration_warning = (
                f"Employer concentration caveat: {top_name} accounts for "
                f"{share * 100:.1f}% ({top_cnt}/{total}) of postings."
            )

    return {
        "total_postings": total,
        "posted_last_7d": count_7d,
        "posted_last_30d": count_30d,
        "share_last_7d_pct": round((count_7d / total) * 100, 1),
        "share_last_30d_pct": round((count_30d / total) * 100, 1),
        "top_employers": top_employers,
        "employer_concentration_warning": concentration_warning,
    }


def _annualize_salary(posting: JobPosting) -> float | None:
    """Return a single normalized annual midpoint salary, or None if missing/absurd."""
    vals = [v for v in (posting.salary_min, posting.salary_max) if v is not None and v > 0]
    if not vals:
        return None

    midpoint = sum(vals) / len(vals)
    period = (posting.salary_period or "annual").strip().lower()
    multiplier = _PERIOD_MULTIPLIERS.get(period, 1.0)
    annual = midpoint * multiplier

    if annual < MIN_VALID_ANNUAL_SALARY or annual > MAX_VALID_ANNUAL_SALARY:
        return None
    return annual


def compute_salary_metrics(postings: list[JobPosting]) -> tuple[dict[str, Any], list[str]]:
    """Compute annual salary median, 25th-75th percentiles, and disclosure % in dominant currency."""
    total = len(postings)
    if total == 0:
        return {
            "currency": None,
            "period": "annual",
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "sample_count": 0,
            "median": None,
            "p25": None,
            "p75": None,
        }, []

    by_currency: dict[str, list[float]] = {}
    disclosed_count = 0

    for p in postings:
        annual = _annualize_salary(p)
        if annual is None:
            continue
        disclosed_count += 1
        currency = (p.currency or "Unspecified").strip().upper()
        if currency == "UNSPECIFIED":
            currency = "Unspecified"
        by_currency.setdefault(currency, []).append(annual)

    disclosure_rate_pct = round((disclosed_count / total) * 100, 1)
    if not by_currency:
        return {
            "currency": None,
            "period": "annual",
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "sample_count": 0,
            "median": None,
            "p25": None,
            "p75": None,
        }, ["No valid salary data disclosed in fetched postings."]

    notes: list[str] = []
    outlier_count = 0
    filtered_by_currency: dict[str, list[float]] = {}
    for cur, vals in by_currency.items():
        if len(vals) >= 5:
            med = statistics.median(vals)
            kept = [v for v in vals if (0.25 * med) <= v <= (4.0 * med)]
            outlier_count += len(vals) - len(kept)
            if kept:
                filtered_by_currency[cur] = kept
        else:
            filtered_by_currency[cur] = vals

    if outlier_count > 0:
        notes.append(f"Excluded {outlier_count} salary outlier(s).")
        disclosed_count = sum(len(v) for v in filtered_by_currency.values())
        disclosure_rate_pct = round((disclosed_count / total) * 100, 1)

    if not filtered_by_currency:
        return {
            "currency": None,
            "period": "annual",
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "sample_count": 0,
            "median": None,
            "p25": None,
            "p75": None,
        }, [*notes, "No valid salary data disclosed after outlier filtering."]

    dominant_currency = max(filtered_by_currency, key=lambda c: len(filtered_by_currency[c]))
    dominant_salaries = sorted(filtered_by_currency[dominant_currency])
    excluded_counts = {c: len(v) for c, v in filtered_by_currency.items() if c != dominant_currency}

    if excluded_counts:
        excluded_summary = ", ".join(f"{cnt} {cur}" for cur, cnt in excluded_counts.items())
        notes.append(
            f"Assumption: Salary stats use dominant currency {dominant_currency} only "
            f"(excluded {excluded_summary}; no FX conversion)."
        )

    n = len(dominant_salaries)
    median_val = round(statistics.median(dominant_salaries), 2)
    if n >= 2:
        q1, _, q3 = statistics.quantiles(dominant_salaries, n=4, method="inclusive")
        p25_val, p75_val = round(q1, 2), round(q3, 2)
    else:
        p25_val = p75_val = median_val

    return {
        "currency": dominant_currency,
        "period": "annual",
        "disclosed_count": disclosed_count,
        "disclosure_rate_pct": disclosure_rate_pct,
        "sample_count": n,
        "median": median_val,
        "p25": p25_val,
        "p75": p75_val,
    }, notes


def normalize_skill(name: str) -> str:
    """Normalize common skill spelling variants into a canonical label."""
    cleaned = re.sub(r"\s+", " ", name.strip())
    if not cleaned:
        return ""
    return _SKILL_ALIASES.get(cleaned.lower(), cleaned)


def merge_skill_batches(
    batch_skill_maps: Iterable[dict[str, int]],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Sum normalized skill counts across batches and return the top N skills."""
    totals: Counter[str] = Counter()
    for skill_map in batch_skill_maps:
        for raw_skill, count in skill_map.items():
            if count <= 0:
                continue
            canonical = normalize_skill(raw_skill)
            if canonical:
                totals[canonical] += count

    return [
        {"skill": skill, "posting_count": count}
        for skill, count in totals.most_common(top_n)
    ]
