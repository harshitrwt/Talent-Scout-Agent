from pathlib import Path
import shutil
import uuid

import pytest

from scout_agent.nodes.brief import derive_hiring_outlook, write_brief
from scout_agent.schemas import (
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
)


@pytest.fixture
# pyrefly: ignore[bad-return]
def local_tmp_path() -> Path:
    path = Path(".pytest_cache") / f"brief_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _postings(n: int) -> list[JobPosting]:
    return [
        JobPosting(
            id=f"p-{i}",
            title="Data Analyst",
            company="Acme",
            location="Bangalore",
            description="SQL, Python",
        )
        for i in range(n)
    ]


def test_write_brief_overrides_confidence_and_fills_run_notes(local_tmp_path: Path) -> None:
    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            # Intentionally wrong confidence tags & wrong run_notes counts
            return MarketBrief(
                summary="Healthy demand for Data Analysts in Bangalore.",
                insights=[
                    Insight(finding="Strong SQL demand", confidence="Low", posting_count=35),
                    Insight(finding="Moderate Python demand", confidence="High", posting_count=15),
                    Insight(finding="Niche Spark mention", confidence="High", posting_count=4),
                ],
                recommendations=Recommendations(
                    suggested_title="Data Analyst",
                    salary_band="INR 800,000–1,400,000",
                    top_skills=["SQL", "Python"],
                ),
                hiring_outlook=HiringOutlook(
                    label="Hard to fill",  # should be overridden by rule -> Favourable
                    reason="Balanced supply and pay transparency.",
                ),
                run_notes=RunNotes(
                    questions_asked=[],
                    answers_given=[],
                    postings_analysed=999,
                    assumptions=[],
                ),
            )

    state = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "preferences": {},
        "clarifying_questions": ["Which seniority?"],
        "clarifying_answers": ["Round 1: Mid-level"],
        "postings": _postings(35),
        "aggregated_metrics": {
            "demand": {"total_postings": 35, "share_last_7d_pct": 25.0, "top_employers": []},
            "salary": {"currency": "INR", "period": "annual", "disclosure_rate_pct": 50.0, "sample_count": 18, "median": 1100000, "p25": 800000, "p75": 1400000},
            "top_skills": [{"skill": "SQL", "posting_count": 35}],
        },
        "run_notes": ["Assumption: Salary stats use dominant currency INR only."],
    }

    out = write_brief(state, llm=FakeBriefLLM(), output_dir=local_tmp_path)
    brief: MarketBrief = out["brief"]

    assert [i.confidence for i in brief.insights] == ["High", "Medium", "Low"]
    assert brief.hiring_outlook.label == "Favourable"
    assert brief.run_notes.postings_analysed == 35
    assert brief.run_notes.questions_asked == ["Which seniority?"]
    assert brief.run_notes.answers_given == ["Round 1: Mid-level"]
    assert any("dominant currency INR" in a for a in brief.run_notes.assumptions)

    assert (local_tmp_path / "data_analyst_bangalore.json").exists()
    assert (local_tmp_path / "data_analyst_bangalore.md").exists()
    assert "## Hiring Outlook" in out["brief_markdown"]


def test_write_brief_retries_once_then_falls_back_on_error(local_tmp_path: Path) -> None:
    class BrokenBriefLLM:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            self.calls += 1
            raise ValueError("Malformed JSON")

    llm = BrokenBriefLLM()
    state = {
        "role": "Niche Role",
        "location": "Small Town",
        "clarifying_questions": [],
        "clarifying_answers": [],
        "postings": _postings(5),
        "aggregated_metrics": {
            "demand": {"total_postings": 5, "share_last_7d_pct": 20.0},
            "salary": {"disclosure_rate_pct": 0.0, "sample_count": 0},
            "top_skills": [{"skill": "Python", "posting_count": 4}],
        },
        "run_notes": [],
    }

    out = write_brief(state, llm=llm, output_dir=local_tmp_path)
    assert llm.calls == 2
    brief: MarketBrief = out["brief"]
    assert brief.hiring_outlook.label == "Hard to fill"
    assert "directional and not evidence of talent scarcity" in brief.hiring_outlook.reason
    assert any("Fallback brief used" in a for a in brief.run_notes.assumptions)
    assert (local_tmp_path / "niche_role_small_town.json").exists()
    assert (local_tmp_path / "niche_role_small_town.md").exists()


def test_derive_hiring_outlook_rules() -> None:
    assert derive_hiring_outlook({"total_postings": 5}, {"disclosure_rate_pct": 80}, []) == "Hard to fill"
    assert derive_hiring_outlook({"total_postings": 45, "share_last_7d_pct": 50}, {"disclosure_rate_pct": 20}, [{"skill": "SQL"}]) == "Competitive"
    assert derive_hiring_outlook({"total_postings": 35, "share_last_7d_pct": 20}, {"disclosure_rate_pct": 50}, [{"skill": "SQL"}]) == "Favourable"


def test_broadened_global_scope_updates_heading_summary_and_outlook(local_tmp_path: Path) -> None:
    class BroadenedBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="There is a healthy pool of candidates in London.",
                insights=[Insight(finding="Cisco is requested in 20 postings", confidence="Medium", posting_count=20)],
                recommendations=Recommendations(
                    suggested_title="Network Engineer",
                    salary_band="GBP 60,000",
                    top_skills=["Cisco"],
                ),
                hiring_outlook=HiringOutlook(label="Favourable", reason="Strong volume."),
                run_notes=RunNotes(postings_analysed=30),
            )

    state = {
        "role": "Network Engineer",
        "location": "London",
        "location_scope": "broadened_global",
        "requested_location_matches": 2,
        "postings": _postings(30),
        "aggregated_metrics": {
            "demand": {"total_postings": 30, "share_last_7d_pct": 20.0},
            "salary": {"currency": "GBP", "period": "annual", "disclosure_rate_pct": 50.0, "sample_count": 15, "median": 60000, "p25": 50000, "p75": 70000},
            "top_skills": [{"skill": "Cisco", "posting_count": 20}],
        },
        "run_notes": [],
    }
    out = write_brief(state, llm=BroadenedBriefLLM(), output_dir=local_tmp_path)
    brief: MarketBrief = out["brief"]

    assert "(broadened: global/remote results)" in out["brief_markdown"].splitlines()[0]
    assert brief.summary.startswith("Only 2 of 30 postings matched London; the rest are remote/global roles.")
    assert "healthy pool" not in brief.summary.lower()
    assert brief.hiring_outlook.label == "Hard to fill"
    assert "Only 2 of 30 postings matched London" in brief.hiring_outlook.reason


def test_unsupported_numbers_in_insight_are_replaced_and_confidence_uses_own_count(local_tmp_path: Path) -> None:
    class HallucinatingInsightLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Market summary.",
                insights=[
                    # Unsupported numbers (99%, 999,999) -> should be replaced by templated insight
                    Insight(
                        finding="99% of roles pay USD 999,999.",
                        confidence="High",
                        posting_count=35,
                    ),
                    # Supported number (8) -> kept, confidence derived from its own posting_count=8 -> Low
                    Insight(
                        finding="Python appears in 8 postings.",
                        confidence="High",
                        posting_count=8,
                    ),
                ],
                recommendations=Recommendations(
                    suggested_title="Data Analyst",
                    salary_band="USD 100,000",
                    top_skills=["Python"],
                ),
                hiring_outlook=HiringOutlook(label="Favourable", reason="Good volume."),
                run_notes=RunNotes(postings_analysed=35),
            )

    state = {
        "role": "Data Analyst",
        "location": "Remote",
        "postings": _postings(35),
        "aggregated_metrics": {
            "demand": {"total_postings": 35, "posted_last_30d": 35, "share_last_7d_pct": 20.0},
            "salary": {"currency": "USD", "period": "annual", "disclosure_rate_pct": 50.0, "sample_count": 18, "median": 100000, "p25": 90000, "p75": 110000},
            "top_skills": [{"skill": "Python", "posting_count": 8}],
        },
        "run_notes": [],
    }
    out = write_brief(state, llm=HallucinatingInsightLLM(), output_dir=local_tmp_path)
    insights = out["brief"].insights
    assert "999,999" not in insights[0].finding
    assert "Python" in insights[0].finding
    assert insights[1].finding == "Python appears in 8 postings."
    assert insights[1].posting_count == 8
    assert insights[1].confidence == "Low"


def test_salary_band_notes_small_sample_under_5(local_tmp_path: Path) -> None:
    from scout_agent.nodes.brief import _format_salary_band

    band = _format_salary_band(
        {"currency": "INR", "period": "annual", "sample_count": 3, "median": 1200000, "p25": 900000, "p75": 1500000}
    )
    assert band == "INR 900,000–1,500,000 (median 1,200,000, annual) — based on 3 postings"


def test_zero_postings_skips_llm_and_builds_deterministic_brief(local_tmp_path: Path) -> None:
    class NeverCalledLLM:
        def with_structured_output(self, schema):
            raise AssertionError("LLM should not be called when 0 postings exist")

    out = write_brief(
        {
            "role": "quantum plumber",
            "location": "Remote",
            "postings": [],
            "aggregated_metrics": {"demand": {"total_postings": 0}, "salary": {}, "top_skills": []},
            "run_notes": [],
        },
        llm=NeverCalledLLM(),
        output_dir=local_tmp_path,
    )
    brief: MarketBrief = out["brief"]
    assert brief.recommendations.top_skills == []
    assert brief.recommendations.salary_band == "Insufficient disclosed pay data"
    assert brief.insights[0].posting_count == 0
    assert brief.hiring_outlook.reason == "No postings could be retrieved, so this is not evidence of scarce talent."


def test_skill_insight_uses_smallest_verified_count_not_total_postings(local_tmp_path: Path) -> None:
    class InflatedCountLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Market summary.",
                insights=[
                    Insight(
                        finding="Python appears in 4 postings and SQL appears in 4 postings",
                        confidence="High",
                        posting_count=37,
                    )
                ],
                recommendations=Recommendations(
                    suggested_title="Data Analyst",
                    salary_band="USD 100,000",
                    top_skills=["Python", "SQL"],
                ),
                hiring_outlook=HiringOutlook(label="Favourable", reason="Good volume."),
                run_notes=RunNotes(postings_analysed=37),
            )

    state = {
        "role": "Data Analyst",
        "location": "Remote",
        "postings": _postings(37),
        "aggregated_metrics": {
            "demand": {"total_postings": 37, "posted_last_30d": 37, "share_last_7d_pct": 20.0},
            "salary": {"currency": "USD", "period": "annual", "disclosure_rate_pct": 50.0, "sample_count": 18, "median": 100000, "p25": 90000, "p75": 110000},
            "top_skills": [
                {"skill": "Python", "posting_count": 4},
                {"skill": "SQL", "posting_count": 4},
            ],
        },
        "run_notes": [],
    }
    out = write_brief(state, llm=InflatedCountLLM(), output_dir=local_tmp_path)
    ins = out["brief"].insights[0]
    assert ins.posting_count == 4
    assert ins.confidence == "Low"


def test_thin_data_overrides_llm_outlook_reason_with_fixed_sentence(local_tmp_path: Path) -> None:
    class CustomReasonLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Small sample.",
                insights=[Insight(finding="Python appears in 6 postings.", confidence="Low", posting_count=6)],
                recommendations=Recommendations(
                    suggested_title="Data Analyst",
                    salary_band="USD 100,000",
                    top_skills=["Python"],
                ),
                hiring_outlook=HiringOutlook(
                    label="Hard to fill",
                    reason="Severe talent shortage across the entire region!",
                ),
                run_notes=RunNotes(postings_analysed=6),
            )

    out = write_brief(
        {
            "role": "Data Analyst",
            "location": "Austin, TX",
            "requested_location_matches": 6,
            "postings": _postings(6),
            "aggregated_metrics": {
                "demand": {"total_postings": 6, "posted_last_30d": 6},
                "salary": {},
                "top_skills": [{"skill": "Python", "posting_count": 6}],
            },
            "run_notes": [],
        },
        llm=CustomReasonLLM(),
        output_dir=local_tmp_path,
    )
    assert (
        out["brief"].hiring_outlook.reason
        == "Only 6 of 6 postings matched Austin, TX; limited local data, so this is directional and not evidence of talent scarcity."
    )


def test_remote_request_never_broadened_global_and_single_posting_salary_band(local_tmp_path: Path) -> None:
    from scout_agent.nodes.brief import _format_salary_band

    assert (
        _format_salary_band({"currency": "USD", "period": "annual", "sample_count": 1, "median": 105000, "p25": 105000, "p75": 105000})
        == "USD 105,000 (single posting)"
    )

    class RemoteLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="There are 5 Data Analyst openings in the USA.",
                insights=[Insight(finding="SQL appears in 5 postings.", confidence="Low", posting_count=5)],
                recommendations=Recommendations(suggested_title="Data Analyst", salary_band="ignored", top_skills=[]),
                hiring_outlook=HiringOutlook(label="Hard to fill", reason="ignored"),
                run_notes=RunNotes(
                    postings_analysed=5,
                    assumptions=["LLM invented assumption that must be dropped"],
                ),
            )

    out = write_brief(
        {
            "role": "Data Analyst",
            "location": "Remote, USA",
            "location_scope": "broadened_global",
            "requested_location_matches": 0,
            "postings": _postings(5),
            "aggregated_metrics": {
                "demand": {"total_postings": 5, "posted_last_30d": 5, "share_last_7d_pct": 40.0},
                "salary": {"currency": "USD", "period": "annual", "disclosure_rate_pct": 20.0, "sample_count": 1, "median": 105000, "p25": 105000, "p75": 105000},
                "top_skills": [{"skill": "SQL", "posting_count": 5}],
            },
            "run_notes": ["Excluded 1 salary outlier(s)."],
        },
        llm=RemoteLLM(),
        output_dir=local_tmp_path,
    )
    brief: MarketBrief = out["brief"]
    assert out["brief_markdown"].splitlines()[0] == "# Talent Market Brief: Data Analyst — Remote, USA (remote/global)"
    assert "Only 0 of 5" not in brief.summary
    assert brief.summary == (
        "Analysed 5 remote postings for Data Analyst. Pay is disclosed in 20.0% of postings (USD 105,000 (single posting))."
    )
    assert brief.hiring_outlook.reason == (
        "5 remote postings (40.0% in the last 7 days, 20.0% pay disclosure); "
        "fewer than 15, so this is directional and not evidence of talent scarcity."
    )
    assert brief.run_notes.assumptions == ["Excluded 1 salary outlier(s)."]
