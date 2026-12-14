from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import shutil
from unittest.mock import patch
import uuid

from langchain_core.messages import AIMessage
import pytest

from scout_agent.cli import initial_state
from scout_agent.graph import build_graph
from scout_agent.nodes.analyse import BatchSkills, PostingSkills
from scout_agent.nodes.brief import _collect_allowed_numbers
from scout_agent.nodes.intake import IntakeAssessment
from scout_agent.schemas import (
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from scout_agent.tools import jobs_api
from scout_agent.tools.jobs_api import AdzunaProvider, JobicyProvider


@pytest.fixture
def local_outputs_dir(monkeypatch: pytest.MonkeyPatch) -> Path:
    path = Path(".pytest_cache") / f"scen_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("scout_agent.nodes.brief._DEFAULT_OUTPUTS_DIR", path)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _assert_all_numbers_in_metrics(brief: MarketBrief, metrics: dict, total_postings: int) -> None:
    allowed = _collect_allowed_numbers(metrics, total_postings)
    texts = [brief.summary, brief.hiring_outlook.reason, *(ins.finding for ins in brief.insights)]
    for text in texts:
        for raw in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", text):
            val = float(raw.replace(",", ""))
            assert any(abs(val - a) <= 1.0 for a in allowed), (
                f"Unsupported number {val} in {text!r}; allowed={sorted(allowed)}"
            )


def test_scenario_1_data_analyst_sydney_drops_outlier_no_thin_data(local_outputs_dir: Path) -> None:
    now = datetime.now(timezone.utc)
    # 24 AUD postings around 70,000 + one 1,000 outlier
    sydney_postings = [
        JobPosting(
            id=f"syd-{i}",
            title="Data Analyst",
            company=f"AusCo {i}",
            location="Sydney",
            description=f"Data Analyst role {i} in Sydney using SQL and Python.",
            salary_min=1000.0 if i == 0 else float(65000 + (i % 5) * 2500),
            salary_max=1000.0 if i == 0 else float(65000 + (i % 5) * 2500),
            salary_period="annual",
            currency="AUD",
            posted_at=(now - timedelta(days=3)).isoformat(),
        )
        for i in range(24)
    ]

    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Data Analyst", location="Sydney", country_code="au", is_clear=True)

    class FakeSearchLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Data Analyst"], location="Sydney")
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Data Analyst", "location": "Sydney"}}],
            )

    class FakeSydneyProvider:
        def search(self, title, location="", page=1, results_per_page=20):
            return sydney_postings

    class FakeAnalyseLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def invoke(self, messages):
            return BatchSkills(
                postings=[PostingSkills(index=i, skills=["SQL", "Python"]) for i in range(1, 25)]
            )

    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Analysed 24 postings for Data Analyst in Sydney with 95.8% pay disclosure.",
                insights=[
                    Insight(finding="SQL appears in 24 postings.", confidence="Medium", posting_count=24),
                    Insight(finding="Python appears in 24 postings.", confidence="Medium", posting_count=24),
                ],
                recommendations=Recommendations(suggested_title="Data Analyst", salary_band="ignored", top_skills=["Fake"]),
                hiring_outlook=HiringOutlook(label="Competitive", reason="ignored"),
                run_notes=RunNotes(postings_analysed=24),
            )

    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )
    with patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=FakeSydneyProvider()):
        res = graph.invoke(initial_state("Data Analyst, Sydney"), config={"configurable": {"thread_id": "scen-1"}})

    brief: MarketBrief = res["brief"]
    salary = res["aggregated_metrics"]["salary"]
    assert salary["currency"] == "AUD"
    assert salary["p25"] >= 65000.0
    assert any("Excluded 1 salary outlier(s)." in n for n in res["run_notes"])
    assert "limited local data" not in brief.hiring_outlook.reason.lower()
    assert "thin" not in brief.summary.lower()
    _assert_all_numbers_in_metrics(brief, res["aggregated_metrics"], len(res["postings"]))


def test_scenario_2_remote_usa_uses_jobicy_only_and_no_in_usa_claim(
    local_outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jobs_api, "JOBS_PROVIDER", "auto")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_ID", "fake-id")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_KEY", "fake-key")

    # Verify routing helper directly
    assert isinstance(jobs_api.get_jobs_provider(country_code="us", location="Remote, USA"), JobicyProvider)

    now = datetime.now(timezone.utc)
    remote_postings = [
        JobPosting(
            id=f"rem-{i}",
            title="Data Scientist",
            company=f"RemoteCo {i % 5}",
            location="Anywhere",
            description=f"Remote Data Scientist {i} using Python and SQL.",
            posted_at=(now - timedelta(days=2)).isoformat(),
        )
        for i in range(18)
    ]

    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Data Scientist", location="Remote, USA", country_code="us", is_clear=True)

    class FakeSearchLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Data Scientist"], location="Remote, USA")
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Data Scientist", "location": "Remote, USA"}}],
            )

    class FakeAnalyseLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def invoke(self, messages):
            return BatchSkills(
                postings=[PostingSkills(index=i, skills=["Python", "SQL"]) for i in range(1, 19)]
            )

    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                # Intentionally claims "in the USA" -> should be caught and replaced!
                summary="There are 18 Data Scientist openings in the USA.",
                insights=[Insight(finding="Python appears in 18 postings.", confidence="Medium", posting_count=18)],
                recommendations=Recommendations(suggested_title="Data Scientist", salary_band="N/A", top_skills=[]),
                hiring_outlook=HiringOutlook(label="Competitive", reason="ignored"),
                run_notes=RunNotes(postings_analysed=18),
            )

    adzuna_calls = 0

    def fail_adzuna(*args, **kwargs):
        nonlocal adzuna_calls
        adzuna_calls += 1
        raise AssertionError("Adzuna must not be called for Remote, USA")

    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )
    with (
        patch.object(AdzunaProvider, "search", side_effect=fail_adzuna),
        patch.object(JobicyProvider, "search", return_value=remote_postings),
    ):
        res = graph.invoke(initial_state("Data Scientist, Remote, USA"), config={"configurable": {"thread_id": "scen-2"}})

    brief: MarketBrief = res["brief"]
    assert adzuna_calls == 0
    assert res["api_calls_made"] == 0
    assert "remote/global" in res["brief_markdown"].splitlines()[0].lower()
    assert "in the usa" not in brief.summary.lower()
    assert "remote postings" in brief.summary.lower()
    _assert_all_numbers_in_metrics(brief, res["aggregated_metrics"], len(res["postings"]))


def test_scenario_3_niche_role_3_postings_thin_data_and_low_confidence(local_outputs_dir: Path) -> None:
    niche_postings = [
        JobPosting(
            id=f"niche-{i}",
            title="Cobol Mainframe Architect",
            company=f"Bank {i}",
            location="Leeds",
            description=f"Cobol Mainframe Architect {i} in Leeds.",
        )
        for i in range(3)
    ]

    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Cobol Mainframe Architect", location="Leeds", country_code="gb", is_clear=True)

    class FakeSearchLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Previous plan:" in str(messages[1].content):
                return SearchPlan(title_variants=["Cobol Mainframe Architect"], location="", date_range_days=60, broadening_note="Dropped city")
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Cobol Mainframe Architect"], location="Leeds")
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Cobol Mainframe Architect", "location": ""}}],
            )

    class FakeAnalyseLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def invoke(self, messages):
            return BatchSkills(postings=[PostingSkills(index=i, skills=["COBOL"]) for i in range(1, 4)])

    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Healthy pool in Leeds with 3 postings.",
                insights=[Insight(finding="COBOL appears in 3 postings.", confidence="High", posting_count=3)],
                recommendations=Recommendations(suggested_title="Cobol Mainframe Architect", salary_band="N/A", top_skills=[]),
                hiring_outlook=HiringOutlook(label="Favourable", reason="LLM reason"),
                run_notes=RunNotes(postings_analysed=3),
            )

    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )
    with patch.object(JobicyProvider, "search", return_value=niche_postings):
        res = graph.invoke(initial_state("Cobol Mainframe Architect, Leeds"), config={"configurable": {"thread_id": "scen-3"}})

    brief: MarketBrief = res["brief"]
    assert all(ins.confidence == "Low" for ins in brief.insights)
    assert "limited local data" in brief.hiring_outlook.reason.lower()
    assert "healthy pool" not in brief.summary.lower()
    assert "(broadened:" in res["brief_markdown"].splitlines()[0].lower()
    _assert_all_numbers_in_metrics(brief, res["aggregated_metrics"], len(res["postings"]))


def test_scenario_4_zero_postings_skips_llm_no_invented_skills(local_outputs_dir: Path) -> None:
    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Underwater Basket Weaver", location="Remote", is_clear=True)

    class FakeSearchLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Previous plan:" in str(messages[1].content):
                return SearchPlan(title_variants=["Underwater Basket Weaver"], location="", date_range_days=60, broadening_note="Broadened")
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Underwater Basket Weaver"], location="Remote")
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Underwater Basket Weaver", "location": "Remote"}}],
            )

    class NeverCalledLLM:
        def with_structured_output(self, schema, **kwargs):
            raise AssertionError("LLM must not be called for 0 postings")

    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=NeverCalledLLM(),
        brief_llm=NeverCalledLLM(),
    )
    with patch.object(JobicyProvider, "search", return_value=[]):
        res = graph.invoke(initial_state("Underwater Basket Weaver, Remote"), config={"configurable": {"thread_id": "scen-4"}})

    brief: MarketBrief = res["brief"]
    assert brief.recommendations.top_skills == []
    assert brief.insights[0].posting_count == 0
    assert brief.hiring_outlook.reason == "No postings could be retrieved, so this is not evidence of scarce talent."
    _assert_all_numbers_in_metrics(brief, res["aggregated_metrics"], len(res["postings"]))
