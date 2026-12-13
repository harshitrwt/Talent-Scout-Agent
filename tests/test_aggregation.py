from datetime import datetime, timedelta, timezone

from scout_agent.config import get_confidence_level
from scout_agent.nodes.analyse import BatchSkills, PostingSkills, _format_batch, analyse_batches
from scout_agent.schemas import JobPosting
from scout_agent.utils.aggregation import (
    compute_demand_metrics,
    compute_salary_metrics,
    merge_skill_batches,
)


def _posting(
    idx: int,
    company: str = "Acme",
    posted_at: str | None = None,
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_period: str | None = None,
    currency: str | None = None,
) -> JobPosting:
    return JobPosting(
        id=f"p-{idx}",
        title=f"Engineer {idx}",
        company=company,
        location="Remote",
        description="Python, PostgreSQL, Docker",
        posted_at=posted_at,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_period=salary_period,
        currency=currency,
    )


def test_demand_metrics_recency_and_top_employers() -> None:
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    postings = [
        _posting(1, company="Alpha", posted_at=(now - timedelta(days=2)).isoformat()),
        _posting(2, company="Alpha", posted_at=(now - timedelta(days=6)).isoformat()),
        _posting(3, company="Beta", posted_at=(now - timedelta(days=15)).isoformat()),
        _posting(4, company="Gamma", posted_at=(now - timedelta(days=45)).isoformat()),
        _posting(5, company="Delta", posted_at=None),
        _posting(6, company="Epsilon"),
        _posting(7, company="Zeta"),
    ]
    demand = compute_demand_metrics(postings, now=now)
    assert demand["total_postings"] == 7
    assert demand["posted_last_7d"] == 2
    assert demand["posted_last_30d"] == 3
    assert len(demand["top_employers"]) == 5
    assert demand["top_employers"][0] == {"company": "Alpha", "count": 2}


def test_salary_metrics_normalizes_periods_mixed_currencies_and_outliers() -> None:
    postings = [
        # $50/hr -> $104,000/yr
        _posting(1, salary_min=50, salary_max=50, salary_period="hourly", currency="USD"),
        # $10,000/mo -> $120,000/yr
        _posting(2, salary_min=10000, salary_max=10000, salary_period="monthly", currency="USD"),
        # $140,000/yr
        _posting(3, salary_min=130000, salary_max=150000, salary_period="annual", currency="USD"),
        # Mixed currency (excluded with assumption, no FX conversion)
        _posting(4, salary_min=90000, salary_max=90000, salary_period="annual", currency="EUR"),
        # Outliers / missing (ignored)
        _posting(5, salary_min=0, salary_max=0, salary_period="annual", currency="USD"),
        _posting(6, salary_min=500, salary_max=500, salary_period="annual", currency="USD"),
        _posting(7, salary_min=50_000_000, salary_max=50_000_000, salary_period="annual", currency="USD"),
        _posting(8, salary_min=None, salary_max=None),
    ]
    salary, notes = compute_salary_metrics(postings)
    assert salary["currency"] == "USD"
    assert salary["period"] == "annual"
    assert salary["disclosed_count"] == 4
    assert salary["sample_count"] == 3
    assert salary["median"] == 120000.0
    assert salary["p25"] == 112000.0
    assert salary["p75"] == 130000.0
    assert salary["disclosure_rate_pct"] == round((4 / 8) * 100, 1)
    assert any("dominant currency USD only" in n and "1 EUR" in n for n in notes)


def test_confidence_thresholds_at_boundaries() -> None:
    assert get_confidence_level(9) == "Low"
    assert get_confidence_level(10) == "Medium"
    assert get_confidence_level(29) == "Medium"
    assert get_confidence_level(30) == "High"


def test_merge_skill_batches_normalizes_and_caps_once_per_posting() -> None:
    batches = [
        {"Postgres": 10, "JS": 8, "k8s": 5, "Python": 12},
        {"PostgreSQL": 4, "JavaScript": 3, "Kubernetes": 2, "Docker": 9},
        {f"Skill{i}": 1 for i in range(15)},
    ]
    merged = merge_skill_batches(batches, top_n=10)
    assert len(merged) == 10
    by_name = {item["skill"]: item["posting_count"] for item in merged}
    assert by_name["PostgreSQL"] == 14
    assert by_name["JavaScript"] == 11
    assert by_name["Kubernetes"] == 7

    # Also verify analyse_batches counts each normalized skill once per posting
    small_batch = [_posting(i) for i in range(2)]

    class DuplicatePerPostingLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return BatchSkills(
                postings=[
                    PostingSkills(index=1, skills=["Postgres", "PostgreSQL", "Python", "Python"]),
                    PostingSkills(index=2, skills=["PostgreSQL"]),
                ]
            )

    out = analyse_batches({"postings": small_batch}, llm=DuplicatePerPostingLLM())
    by_skill = {s["skill"]: s["posting_count"] for s in out["aggregated_metrics"]["top_skills"]}
    assert by_skill == {"PostgreSQL": 2, "Python": 1}


def test_analyse_250_postings_produces_3_batches_and_exact_merged_counts() -> None:
    postings = [_posting(i) for i in range(250)]

    class DeterministicBatchLLM:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            self.calls += 1
            batch_len = 100 if self.calls in (1, 2) else 50
            return BatchSkills(
                postings=[
                    PostingSkills(
                        index=i,
                        skills=["Python", "Postgres" if i % 2 == 0 else "PostgreSQL"],
                    )
                    for i in range(1, batch_len + 1)
                ]
            )

    llm = DeterministicBatchLLM()
    out = analyse_batches({"postings": postings}, llm=llm)
    assert llm.calls == 3  # 100 + 100 + 50
    assert len(out["batch_analyses"]) == 3
    by_name = {s["skill"]: s["posting_count"] for s in out["aggregated_metrics"]["top_skills"]}
    assert by_name["Python"] == 250
    assert by_name["PostgreSQL"] == 250


def test_analyse_batches_retry_and_skip_on_malformed_output() -> None:
    postings = [_posting(i) for i in range(150)]  # 2 batches (100 + 50)

    class FlakyBatchLLM:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls in (1, 2):  # fail batch 1 twice
                raise ValueError("Malformed JSON")
            return BatchSkills(
                postings=[PostingSkills(index=i, skills=["SQL"]) for i in range(1, 16)]
            )

    out = analyse_batches({"postings": postings}, llm=FlakyBatchLLM())
    assert len(out["batch_analyses"]) == 1
    assert out["aggregated_metrics"]["top_skills"] == [{"skill": "SQL", "posting_count": 15}]
    assert any("Skipped skill batch 1/2 after retry failed" in n for n in out["run_notes"])


def test_format_batch_strips_html_entities_and_keeps_2500_chars() -> None:
    tail_skill = "Kubernetes"
    filler = "Experience with Python &amp; SQL. " * 60  # > 1200 chars
    html_desc = f"<h3>About</h3>\n<ul><li>Build APIs&nbsp;in Python &amp; SQL</li></ul>\n<p>{filler} {tail_skill}</p>"
    posting = JobPosting(
        id="html-1",
        title="Backend Engineer",
        company="Acme",
        location="Remote",
        description=html_desc,
    )
    formatted = _format_batch([posting])
    assert "<h3>" not in formatted and "<li>" not in formatted
    assert "&amp;" not in formatted and "&nbsp;" not in formatted
    assert "Python & SQL" in formatted
    assert tail_skill in formatted
