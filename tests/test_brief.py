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
    assert "thin" in brief.hiring_outlook.reason.lower()
    assert any("Fallback brief used" in a for a in brief.run_notes.assumptions)
    assert (local_tmp_path / "niche_role_small_town.json").exists()
    assert (local_tmp_path / "niche_role_small_town.md").exists()


def test_derive_hiring_outlook_rules() -> None:
    assert derive_hiring_outlook({"total_postings": 5}, {"disclosure_rate_pct": 80}, []) == "Hard to fill"
    assert derive_hiring_outlook({"total_postings": 45, "share_last_7d_pct": 50}, {"disclosure_rate_pct": 20}, [{"skill": "SQL"}]) == "Competitive"
    assert derive_hiring_outlook({"total_postings": 35, "share_last_7d_pct": 20}, {"disclosure_rate_pct": 50}, [{"skill": "SQL"}]) == "Favourable"
