from pathlib import Path
import shutil
from unittest.mock import patch
import uuid

import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command
import pytest

from scout_agent.cli import _get_pending_interrupt, initial_state
from scout_agent.config import MAX_RETRIES
from scout_agent.graph import build_graph
from scout_agent.nodes.analyse import BatchSkills, PostingSkills, analyse_batches
from scout_agent.nodes.brief import write_brief
from scout_agent.nodes.intake import IntakeAssessment, clarify_user
from scout_agent.nodes.search import _fallback_title_variants, fetch_postings
from scout_agent.schemas import (
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from scout_agent.tools.jobs_api import JobicyProvider, search_jobs


@pytest.fixture
def local_tmp_path(monkeypatch: pytest.MonkeyPatch) -> Path:
    path = Path(".pytest_cache") / f"edge_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("scout_agent.nodes.brief._DEFAULT_OUTPUTS_DIR", path)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _mock_brief(summary: str = "Brief summary.") -> MarketBrief:
    return MarketBrief(
        summary=summary,
        insights=[Insight(finding="Thin sample", confidence="High", posting_count=0)],
        recommendations=Recommendations(
            suggested_title="Target Role",
            salary_band="LLM-ignored band",
            top_skills=[],
        ),
        hiring_outlook=HiringOutlook(label="Favourable", reason="Thin data observed."),
        run_notes=RunNotes(postings_analysed=0),
    )


def test_jobs_api_timeout_and_429_return_error_strings() -> None:
    req = httpx.Request("GET", "https://jobicy.com/api/v2/remote-jobs")

    with patch("httpx.Client.get", side_effect=httpx.ReadTimeout("timed out", request=req)):
        res_timeout = search_jobs.invoke({"title": "python", "location": ""})
    assert isinstance(res_timeout, str)
    assert "timed out" in res_timeout.lower()

    resp_429 = httpx.Response(429, request=req, text="Too Many Requests")
    err_429 = httpx.HTTPStatusError("429", request=req, response=resp_429)
    with patch("httpx.Client.get", side_effect=err_429):
        res_429 = search_jobs.invoke({"title": "python", "location": ""})
    assert isinstance(res_429, str)
    assert "429" in res_429

    resp_204 = httpx.Response(204, request=req, content=b"")
    with patch("httpx.Client.get", return_value=resp_204):
        res_204 = search_jobs.invoke({"title": "python", "location": ""})
    assert isinstance(res_204, str)
    assert "204" in res_204

    resp_html = httpx.Response(200, request=req, content=b"<html>oops</html>")
    with patch("httpx.Client.get", return_value=resp_html):
        res_html = search_jobs.invoke({"title": "python", "location": ""})
    assert isinstance(res_html, str)
    assert "non-JSON" in res_html


def test_graph_handles_empty_results_timeout_and_429_gracefully(local_tmp_path: Path) -> None:
    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Rare Specialist", location="Remote", is_clear=True)

    class FakeSearchLLM:
        def with_structured_output(self, schema):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Previous plan:" in str(messages[1].content):
                return SearchPlan(
                    title_variants=["Rare Specialist", "Specialist"],
                    location="",
                    date_range_days=90,
                    broadening_note="Broadened titles and dropped location.",
                )
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Rare Specialist"], location="Remote")
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "search_jobs", "args": {"title": "Rare Specialist", "location": ""}},
                ],
            )

    class FailingAndEmptyProvider:
        def __init__(self) -> None:
            self.calls = 0

        def search(self, title, location="", page=1, results_per_page=20):
            self.calls += 1
            if self.calls == 1:
                return "Jobicy API timed out after 15.0s."
            if self.calls == 2:
                return "Jobicy API rate limit exceeded (HTTP 429)."
            return []

    class FakeAnalyseLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return BatchSkills(postings=[])

    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return _mock_brief("No active postings found for Rare Specialist.")

    provider = FailingAndEmptyProvider()
    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )

    with patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=provider):
        result = graph.invoke(
            initial_state("Rare Specialist, Remote"),
            config={"configurable": {"thread_id": "edge-empty-errors"}},
        )

    assert provider.calls == MAX_RETRIES + 1
    assert result["brief"] is not None
    assert result["brief"].run_notes.postings_analysed == 0
    assert result["brief"].hiring_outlook.label == "Hard to fill"
    assert any("timed out" in n for n in result["run_notes"])
    assert any("HTTP 429" in n for n in result["run_notes"])
    assert any("Thin data warning" in n for n in result["run_notes"])
    assert list(local_tmp_path.glob("*.json"))


def test_vague_clarifying_answers_stop_after_2_rounds_with_assumption(local_tmp_path: Path) -> None:
    class AlwaysVagueIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(
                role="Engineer",
                location="Texas",
                is_clear=False,
                clarifying_questions=["Which engineering discipline?", "Which city in Texas?"],
            )

    class FakeSearchLLM:
        def with_structured_output(self, schema):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Engineer"], location="Texas")
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Engineer", "location": "Texas"}}],
            )

    class FakeProvider:
        def search(self, title, location="", page=1, results_per_page=20):
            return []

    class FakeAnalyseLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return BatchSkills(postings=[PostingSkills(index=1, skills=["Python"])])

    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return _mock_brief("Best-effort brief for Engineer in Texas.")

    graph = build_graph(
        intake_llm=AlwaysVagueIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )
    cfg = {"configurable": {"thread_id": "edge-vague-2-rounds"}}

    with patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=FakeProvider()):
        r = graph.invoke(initial_state("Engineer, Texas"), config=cfg)
        assert _get_pending_interrupt(graph, cfg, r) is not None

        r = graph.invoke(Command(resume=["Not sure yet", "Maybe Austin"]), config=cfg)
        assert _get_pending_interrupt(graph, cfg, r) is not None
        assert "Q: Which engineering discipline? | A: Not sure yet" in r["clarifying_answers"]

        r = graph.invoke(Command(resume=["Software", "Anywhere in Texas"]), config=cfg)
        assert _get_pending_interrupt(graph, cfg, r) is None

    assert r["clarify_rounds"] == 2
    assert r["brief"] is not None
    assumptions = r["brief"].run_notes.assumptions
    max_round_hits = [a for a in assumptions if "Reached max clarification rounds (2)" in a]
    assert len(max_round_hits) == 1  # deduped


def test_qa_pair_format_in_clarify_user() -> None:
    with patch("scout_agent.nodes.intake.interrupt", return_value=["Software engineer", "Remote"]):
        out = clarify_user(
            {
                "clarifying_questions": ["What discipline?", "What location?"],
                "clarifying_answers": [],
                "clarify_rounds": 0,
            }
        )
    assert out["clarifying_answers"] == [
        "Q: What discipline? | A: Software engineer",
        "Q: What location? | A: Remote",
    ]
    assert out["clarify_rounds"] == 1


def test_jobicy_salary_period_mapping() -> None:
    req = httpx.Request("GET", "https://jobicy.com/api/v2/remote-jobs")
    payload = {
        "jobs": [
            {
                "id": 1,
                "jobTitle": "Hourly Dev",
                "companyName": "A",
                "jobGeo": "USA",
                "jobDescription": "Python",
                "salaryMin": 50,
                "salaryMax": 60,
                "salaryPeriod": "hourly",
                "salaryCurrency": "USD",
            },
            {
                "id": 2,
                "jobTitle": "Monthly Dev",
                "companyName": "B",
                "jobGeo": "Poland",
                "jobDescription": "Python",
                "salaryMin": 5000,
                "salaryMax": 6000,
                "salaryPeriod": "monthly",
                "salaryCurrency": "EUR",
            },
            {
                "id": 3,
                "jobTitle": "Yearly Dev",
                "companyName": "C",
                "jobGeo": "UK",
                "jobDescription": "Python",
                "salaryMin": 90000,
                "salaryMax": 110000,
                "salaryPeriod": "yearly",
                "salaryCurrency": "GBP",
            },
        ]
    }
    resp = httpx.Response(200, request=req, json=payload)
    with patch("httpx.Client.get", return_value=resp):
        postings = JobicyProvider().search("python")

    assert isinstance(postings, list)
    assert [p.salary_period for p in postings] == ["hourly", "monthly", "annual"]
    assert [p.currency for p in postings] == ["USD", "EUR", "GBP"]


def test_location_post_filter_and_zero_match_note() -> None:
    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Data Analyst", "location": "Austin, TX"}}],
            )

    jobicy = JobicyProvider()
    with (
        patch("scout_agent.nodes.search.get_jobs_provider", return_value=jobicy),
        patch(
            "scout_agent.tools.jobs_api.get_jobs_provider",
            return_value=jobicy,
        ),
        patch.object(
            JobicyProvider,
            "search",
            return_value=[
                JobPosting(id="1", title="Data Analyst", company="A", location="USA", description="Based in Austin, TX."),
                JobPosting(id="2", title="Data Analyst", company="B", location="Poland", description="Remote in Warsaw."),
            ],
        ),
    ):
        out = fetch_postings(
            {"search_plan": SearchPlan(title_variants=["Data Analyst"], location="Austin, TX"), "postings": []},
            llm=FakeToolLLM(),
        )
    assert len(out["postings"]) == 1
    assert any("location filtering is approximate: 1 of 2 postings matched" in n for n in out["run_notes"])

    # Zero-match city case
    with (
        patch("scout_agent.nodes.search.get_jobs_provider", return_value=jobicy),
        patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=jobicy),
        patch.object(
            JobicyProvider,
            "search",
            return_value=[JobPosting(id="2", title="Analyst", company="B", location="Poland", description="Warsaw")],
        ),
    ):
        out_zero = fetch_postings(
            {"search_plan": SearchPlan(title_variants=["Data Analyst"], location="Austin, TX"), "postings": []},
            llm=FakeToolLLM(),
        )
    assert len(out_zero["postings"]) == 0
    assert any("Zero Jobicy postings matched" in n for n in out_zero["run_notes"])


def test_dedupe_company_title_and_description_hash_and_concentration_caveat(local_tmp_path: Path) -> None:
    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Engineer", "location": ""}}],
            )

    shared_desc = "Build scalable backend APIs in Python and PostgreSQL for distributed teams. " * 6
    provider_items = [
        # Kept
        JobPosting(id="1", title="Backend Engineer", company="Acme", location="USA", description=shared_desc),
        # Duplicate by (company, title) with different location
        JobPosting(id="2", title="Backend Engineer", company="Acme", location="Remote", description="Different text"),
        # Duplicate by first-300-char description hash with different title/company
        JobPosting(id="3", title="Platform Engineer", company="Beta", location="Remote", description=shared_desc + "Extra"),
    ]

    class MockProv:
        def search(self, title, location="", page=1, results_per_page=20):
            return provider_items

    with (
        patch("scout_agent.nodes.search.get_jobs_provider", return_value=MockProv()),
        patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=MockProv()),
    ):
        out = fetch_postings(
            {"search_plan": SearchPlan(title_variants=["Engineer"], location=""), "postings": []},
            llm=FakeToolLLM(),
        )
    assert len(out["postings"]) == 1

    # Employer concentration > 40% + missing currency salary_band
    postings = [
        JobPosting(id=f"c-{i}", title=f"Eng {i}", company="DominantCorp", location="Remote", description=f"Desc {i}", salary_min=100000, salary_max=120000, salary_period="annual", currency=None)
        for i in range(6)
    ] + [
        JobPosting(id="o-1", title="Eng Other", company="SmallCo", location="Remote", description="Other desc")
    ]

    class FakeAnalyseLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return BatchSkills(postings=[PostingSkills(index=i, skills=["Python"]) for i in range(1, 8)])

    analysed = analyse_batches({"postings": postings}, llm=FakeAnalyseLLM())
    assert any("Employer concentration caveat: DominantCorp" in n for n in analysed["run_notes"])

    class HighConfidenceEmployerBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Market dominated by DominantCorp.",
                insights=[
                    Insight(finding="Top hiring employer concentration is high", confidence="High", posting_count=35),
                ],
                recommendations=Recommendations(
                    suggested_title="Engineer",
                    salary_band="LLM invented $500k",
                    top_skills=["Python"],
                ),
                hiring_outlook=HiringOutlook(label="Competitive", reason="Concentrated hiring."),
                run_notes=RunNotes(postings_analysed=7),
            )

    brief_out = write_brief(
        {
            "role": "Engineer",
            "location": "Remote",
            "postings": postings,
            "aggregated_metrics": analysed["aggregated_metrics"],
            "run_notes": analysed["run_notes"],
        },
        llm=HighConfidenceEmployerBriefLLM(),
        output_dir=local_tmp_path,
    )
    brief: MarketBrief = brief_out["brief"]
    assert brief.insights[0].confidence == "Medium"  # downgraded from High
    assert "currency not stated by source" in brief.recommendations.salary_band


def test_api_budget_guard_caps_calls_per_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from scout_agent.tools.jobs_api import AdzunaProvider

    monkeypatch.setattr("scout_agent.nodes.search.MAX_API_CALLS_PER_RUN", 2)

    class ManyCallsLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": str(i), "name": "search_jobs", "args": {"title": f"Role {i}", "location": "Bangalore"}}
                    for i in range(5)
                ],
            )

    class CountingAdzuna(AdzunaProvider):
        def __init__(self) -> None:
            super().__init__("id", "key", "in")
            self.calls = 0

        def search(self, title, location="", page=1, results_per_page=20):
            self.calls += 1
            return [JobPosting(id=f"p-{self.calls}", title=title, company="Co", location="Bangalore", description=f"Desc {self.calls}")]

    provider = CountingAdzuna()
    with (
        patch("scout_agent.nodes.search.get_jobs_provider", return_value=provider),
        patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=provider),
    ):
        out = fetch_postings(
            {"search_plan": SearchPlan(title_variants=["A", "B", "C", "D", "E"], location="Bangalore"), "postings": [], "api_calls_made": 0},
            llm=ManyCallsLLM(),
        )

    assert provider.calls == 2
    assert out["api_calls_made"] == 2
    assert any("API budget guard reached (2/2 Adzuna calls)" in n for n in out["run_notes"])


def test_fallback_title_variants_no_unrequested_or_stacked_seniority() -> None:
    devops = _fallback_title_variants("DevOps Engineer")
    assert devops == ["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"]
    assert not any("senior" in t.lower() or "lead" in t.lower() for t in devops)

    analyst = _fallback_title_variants("Data Analyst")
    assert analyst == ["Data Analyst", "Business Analyst", "BI Analyst"]

    senior_devops = _fallback_title_variants("Senior DevOps Engineer", {"seniority": "Lead"})
    assert senior_devops == [
        "Senior DevOps Engineer",
        "Senior Site Reliability Engineer",
        "Senior Platform Engineer",
    ]
    # Never stack two seniority words
    for title in senior_devops:
        assert sum(1 for w in title.lower().split() if w in ("senior", "lead", "junior", "staff", "principal")) <= 1


def test_provider_routing_and_24h_cache(local_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scout_agent.tools import jobs_api

    monkeypatch.setattr(jobs_api, "_CACHE_DIR", local_tmp_path / "cache")
    monkeypatch.setattr(jobs_api, "JOBS_PROVIDER", "auto")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_KEY", "key")

    assert isinstance(jobs_api.get_jobs_provider(location="Remote"), JobicyProvider)
    assert isinstance(jobs_api.get_jobs_provider(location="Bangalore"), jobs_api.AdzunaProvider)

    monkeypatch.setattr(jobs_api, "JOBS_PROVIDER", "jobicy")
    assert isinstance(jobs_api.get_jobs_provider(location="Bangalore"), JobicyProvider)

    # 24h cache hit avoids second HTTP call
    req = httpx.Request("GET", "https://jobicy.com/api/v2/remote-jobs")
    resp = httpx.Response(
        200,
        request=req,
        json={"jobs": [{"id": 99, "jobTitle": "Py Dev", "companyName": "Co", "jobGeo": "USA", "jobDescription": "Python"}]},
    )
    with patch("httpx.Client.get", return_value=resp) as mock_get:
        first = JobicyProvider().search("python")
        assert jobs_api.get_last_call_meta()["cache_hit"] is False
        second = JobicyProvider().search("python")
        assert jobs_api.get_last_call_meta()["cache_hit"] is True
        assert mock_get.call_count == 1
        assert len(first) == 1 and len(second) == 1

    # Empty list must NOT be cached
    empty_resp = httpx.Response(200, request=req, json={"jobs": []})
    with patch("httpx.Client.get", return_value=empty_resp) as mock_empty:
        JobicyProvider().search("rareemptyrole")
        JobicyProvider().search("rareemptyrole")
        assert mock_empty.call_count == 2


def test_fetch_postings_direct_fallback_when_no_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from scout_agent.tools.jobs_api import AdzunaProvider

    monkeypatch.setattr("scout_agent.nodes.search.MAX_API_CALLS_PER_RUN", 2)

    class EmptyToolsLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(content="I will search for those.", tool_calls=[])

    class CountingProvider(AdzunaProvider):
        def __init__(self) -> None:
            super().__init__("id", "key", "in")
            self.titles: list[str] = []

        def search(self, title, location="", page=1, results_per_page=20):
            self.titles.append(title)
            return [JobPosting(id=f"fb-{len(self.titles)}", title=title, company="Co", location="Bangalore", description=f"Desc {title}")]

    provider = CountingProvider()
    with (
        patch("scout_agent.nodes.search.get_jobs_provider", return_value=provider),
        patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=provider),
    ):
        out = fetch_postings(
            {"search_plan": SearchPlan(title_variants=["A", "B", "C"], location="Bangalore"), "postings": [], "api_calls_made": 0},
            llm=EmptyToolsLLM(),
        )

    assert provider.titles == ["A", "B"]  # capped at MAX_API_CALLS_PER_RUN=2 for Adzuna
    assert len(out["postings"]) == 2
    assert any("fetch_postings fallback:" in n for n in out["run_notes"])


def test_adzuna_excludes_predicted_salaries() -> None:
    from scout_agent.tools.jobs_api import AdzunaProvider, get_last_call_meta

    req = httpx.Request("GET", "https://api.adzuna.com/v1/api/jobs/in/search/1")
    payload = {
        "results": [
            {
                "id": "1",
                "title": "Data Analyst",
                "company": {"display_name": "Acme"},
                "location": {"display_name": "Bangalore"},
                "description": "SQL",
                "salary_min": 800000,
                "salary_max": 1000000,
                "salary_is_predicted": "1",
            },
            {
                "id": "2",
                "title": "Data Analyst",
                "company": {"display_name": "Beta"},
                "location": {"display_name": "Bangalore"},
                "description": "Python",
                "salary_min": 900000,
                "salary_max": 1200000,
                "salary_is_predicted": "0",
            },
        ]
    }
    resp = httpx.Response(200, request=req, json=payload)
    with patch("httpx.Client.get", return_value=resp):
        postings = AdzunaProvider("id", "key", "in").search("Data Analyst", "Bangalore")

    assert isinstance(postings, list)
    assert postings[0].salary_min is None and postings[0].salary_max is None
    assert postings[1].salary_min == 900000.0 and postings[1].currency == "INR"
    assert get_last_call_meta()["predicted_salaries_excluded"] == 1


def test_jobicy_multi_word_title_falls_back_to_single_keyword() -> None:
    from scout_agent.tools.jobs_api import get_last_call_meta

    req = httpx.Request("GET", "https://jobicy.com/api/v2/remote-jobs")
    empty_resp = httpx.Response(200, request=req, json={"jobs": []})
    kw_resp = httpx.Response(
        200,
        request=req,
        json={
            "jobs": [
                {"id": 1, "jobTitle": "Senior Data Analyst", "companyName": "A", "jobGeo": "USA", "jobDescription": "SQL"},
                {"id": 2, "jobTitle": "Financial Controller", "companyName": "B", "jobGeo": "USA", "jobDescription": "GAAP"},
            ]
        },
    )
    with patch("httpx.Client.get", side_effect=[empty_resp, kw_resp]) as mock_get:
        postings = JobicyProvider().search("Data Analyst")

    assert mock_get.call_count == 2
    assert isinstance(postings, list) and len(postings) == 1
    assert postings[0].title == "Senior Data Analyst"
    assert "keyword 'analyst'" in (get_last_call_meta()["jobicy_keyword_fallback"] or "")


def test_barcelona_spain_uses_jobicy_and_notes_no_city_level_search(monkeypatch: pytest.MonkeyPatch) -> None:
    from scout_agent.tools import jobs_api

    monkeypatch.setattr(jobs_api, "JOBS_PROVIDER", "auto")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_KEY", "key")

    assert jobs_api.location_to_country("Barcelona, Spain") == ""
    prov = jobs_api.get_jobs_provider(country_code="es", location="Barcelona, Spain")
    assert isinstance(prov, JobicyProvider)

    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "search_jobs", "args": {"title": "Data Analyst", "location": "Barcelona, Spain", "country_code": "es"}}
                ],
            )

    with patch.object(
        JobicyProvider,
        "search",
        return_value=[
            JobPosting(id="1", title="Data Analyst", company="Co", location="Spain", description="Based in Barcelona.")
        ],
    ):
        out = fetch_postings(
            {
                "search_plan": SearchPlan(title_variants=["Data Analyst"], location="Barcelona, Spain"),
                "country_code": "es",
                "postings": [],
            },
            llm=FakeToolLLM(),
        )

    assert any("City-level search isn't available" in n for n in out["run_notes"])


def test_title_relevance_filter_keeps_business_data_analyst_and_drops_unrelated() -> None:
    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Data Analyst", "location": "Remote"}}],
            )

    with patch.object(
        JobicyProvider,
        "search",
        return_value=[
            JobPosting(id="1", title="Business Data Analyst", company="Co A", location="Remote", description="SQL"),
            JobPosting(id="2", title="Senior Platform Engineer (Ubuntu)", company="Co B", location="Remote", description="Linux"),
        ],
    ):
        out = fetch_postings(
            {
                "role": "Data Analyst",
                "location": "Remote",
                "search_plan": SearchPlan(title_variants=["Data Analyst"], location="Remote"),
                "postings": [],
            },
            llm=FakeToolLLM(),
        )

    assert [p.title for p in out["postings"]] == ["Business Data Analyst"]
    assert any(
        "Relevance filter kept 1 of 2 postings" in n and "Senior Platform Engineer (Ubuntu)" in n
        for n in out["run_notes"]
    )
