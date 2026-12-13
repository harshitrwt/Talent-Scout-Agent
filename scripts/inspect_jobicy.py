import httpx


def main() -> None:
    resp = httpx.get("https://jobicy.com/api/v2/remote-jobs", params={"count": 50}, timeout=15)
    resp.raise_for_status()
    jobs = resp.json().get("jobs", []) or []
    print(f"Fetched {len(jobs)} raw Jobicy items.")
    if not jobs:
        return

    print("\nKeys of first raw Jobicy item:")
    print(sorted(jobs[0].keys()))

    salary_related = [
        k for k in sorted({k for j in jobs for k in j.keys()})
        if any(w in k.lower() for w in ("salary", "currency", "period", "pay", "rate"))
    ]
    print("\nSalary/currency/period-related keys across batch:", salary_related)

    sample_salary_items = [
        {k: j.get(k) for k in salary_related}
        for j in jobs
        if any(j.get(k) not in (None, "", 0) for k in salary_related)
    ][:5]
    print("\nSample non-empty salary/period/currency values:", sample_salary_items)

    distinct_geos = sorted({str(j.get("jobGeo") or "") for j in jobs})
    print(f"\nDistinct jobGeo values ({len(distinct_geos)}):")
    for geo in distinct_geos:
        print(" -", repr(geo))


if __name__ == "__main__":
    main()
