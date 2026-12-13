from unittest.mock import patch

from langchain_core.messages import AIMessage

from scout_agent.cli import initial_state
from scout_agent.config import MAX_RETRIES, MIN_POSTINGS
from scout_agent.graph import build_graph, route_after_fetch, route_after_intake
from scout_agent.nodes.analyse import BatchSkills, PostingSkills
from scout_agent.nodes.intake import IntakeAssessment
from scout_agent.nodes.search import broaden_search, fetch_postings
from scout_agent.schemas import (
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)


def _make_posting(idx: int, location: str = "Remote", title: str | None = None) -> JobPosting:
    return JobPosting(
        id=f"job-{idx}",
        title=title or f"Role {idx}",
        company=f"Company {idx}",
        location=location,
        description=f"Test description for role {idx} in {location}",
    )


def test_route_after_intake_clear_and_vague() -> None:
     # pyrefly: ignore[bad-typed-dict-key]
    assert route_after_intake({"is_clear": True}) == "plan_search"
     # pyrefly: ignore[bad-typed-dict-key]
    assert route_after_intake({"is_clear": False}) == "clarify_user"


def test_route_after_fetch_broadens_when_too_few_and_retries_left() -> None:
    few_postings = [_make_posting(i) for i in range(MIN_POSTINGS - 1)]
     # pyrefly: ignore[bad-typed-dict-key]
    assert route_after_fetch({"postings": few_postings, "retry_count": 0}) == "broaden_search"
     # pyrefly: ignore[bad-typed-dict-key]
    assert route_after_fetch({"postings": few_postings, "retry_count": MAX_RETRIES - 1}) == "broaden_search"


def test_route_after_fetch_proceeds_when_enough_postings() -> None:
    enough_postings = [_make_posting(i) for i in range(MIN_POSTINGS)]
     # pyrefly: ignore[bad-typed-dict-key]
    assert route_after_fetch({"postings": enough_postings, "retry_count": 0}) == "analyse_batches"


def test_route_after_fetch_proceeds_when_retries_exhausted() -> None:
    few_postings = [_make_posting(0)]
    # pyrefly: ignore[bad-typed-dict-key]
    assert route_after_fetch({"postings": few_postings, "retry_count": MAX_RETRIES}) == "analyse_batches"


def test_broaden_search_relaxes_plan_and_increments_retry() -> None:
    class FakeBroadenLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return SearchPlan(
                title_variants=["Data Analyst", "Business Analyst", "BI Analyst"],
                location="",
                date_range_days=60,
                target_count=50,
                broadening_note="Added BI Analyst and dropped city filter.",
            )

    state = {
        "role": "Data Analyst",
        "retry_count": 0,
        "postings": [_make_posting(0)],
        "search_plan": SearchPlan(title_variants=["Data Analyst"], location="Austin, TX"),
    }
    
    # pyrefly: ignore[bad-argument-type]
    out = broaden_search(state, llm=FakeBroadenLLM())
    assert out["retry_count"] == 1
    assert "Expanded city 'Austin, TX' to metro/region 'Texas'" in (out["search_plan"].broadening_note or "")
    assert out["search_plan"].location == "Texas"
    assert any("Broadening search (retry 1/2)" in n for n in out["run_notes"])


def test_fetch_postings_logs_thin_data_warning_when_retries_exhausted() -> None:
    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Niche", "location": ""}}],
            )

    class EmptyProvider:
        def search(self, title, location="", page=1, results_per_page=20):
            return [_make_posting(1, title="Niche")]

    state = {
        "search_plan": SearchPlan(title_variants=["Niche"], location=""),
        "postings": [],
        "retry_count": MAX_RETRIES,
    }
    with patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=EmptyProvider()):
        # pyrefly: ignore[bad-argument-type]
        out = fetch_postings(state, llm=FakeToolLLM())

    assert len(out["postings"]) == 1
    assert any("Thin data warning: retries exhausted" in n for n in out["run_notes"])


def test_graph_stops_after_max_retries_on_thin_results() -> None:
    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Niche Role", location="Small Town", is_clear=True)

    class FakeSearchLLM:
        def with_structured_output(self, schema):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            # Structured call (plan_search or broaden_search)
            if len(messages) == 2 and "Previous plan:" in str(messages[1].content):
                return SearchPlan(
                    title_variants=["Niche Role", "General Role"],
                    location="",
                    date_range_days=60,
                    broadening_note="Dropped location filter.",
                )
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Niche Role"], location="Small Town")
            # Tool-calling call (fetch_postings)
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "search_jobs", "args": {"title": "Niche Role", "location": ""}}],
            )

    class ThinProvider:
        def __init__(self) -> None:
            self.calls = 0

        def search(self, title, location="", page=1, results_per_page=20):
            self.calls += 1
            return [_make_posting(self.calls, location="Small Town", title=f"Niche Role {self.calls}")]

    class FakeAnalyseLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return BatchSkills(postings=[PostingSkills(index=1, skills=["Python"])])

    class FakeBriefLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return MarketBrief(
                summary="Thin market for Niche Role in Small Town.",
                insights=[Insight(finding="Limited volume", confidence="Low", posting_count=3)],
                recommendations=Recommendations(
                    suggested_title="Niche Role",
                    salary_band="Insufficient disclosed pay data",
                    top_skills=["Python"],
                ),
                hiring_outlook=HiringOutlook(label="Hard to fill", reason="Thin data."),
                run_notes=RunNotes(postings_analysed=3),
            )

    provider = ThinProvider()
    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=FakeSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )
    with patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=provider):
        result = graph.invoke(
            initial_state("Niche Role, Small Town"),
            config={"configurable": {"thread_id": "test-retry-cap"}},
        )

    assert provider.calls == MAX_RETRIES + 1  # initial fetch + 2 broaden retries
    assert result["retry_count"] == MAX_RETRIES
    assert len(result["postings"]) == MAX_RETRIES + 1
    assert any("Thin data warning: retries exhausted" in n for n in result["run_notes"])


def test_3_variants_0_results_on_jobicy_still_broadens_and_retries_twice() -> None:
    class FakeIntakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return IntakeAssessment(role="Niche Role", location="Remote", is_clear=True)

    class ThreeVariantSearchLLM:
        def with_structured_output(self, schema, **kwargs):
            return self

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2 and "Previous plan:" in str(messages[1].content):
                return SearchPlan(
                    title_variants=["Niche Role", "Role A", "Role B"],
                    location="Remote",
                    date_range_days=60,
                    broadening_note="Widened variants.",
                )
            if len(messages) == 2 and "Role:" in str(messages[1].content):
                return SearchPlan(title_variants=["Niche Role", "Role A", "Role B", "Extra Ignored"], location="Remote")
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": str(i), "name": "search_jobs", "args": {"title": t, "location": "Remote"}}
                    for i, t in enumerate(["Niche Role", "Role A", "Role B"])
                ],
            )

    class EmptyJobicy:
        def __init__(self) -> None:
            self.calls = 0

        def search(self, title, location="", page=1, results_per_page=20):
            self.calls += 1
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
            return MarketBrief(
                summary="None",
                insights=[],
                recommendations=Recommendations(suggested_title="Niche Role", salary_band="N/A", top_skills=[]),
                hiring_outlook=HiringOutlook(label="Hard to fill", reason="None"),
                run_notes=RunNotes(postings_analysed=0),
            )

    provider = EmptyJobicy()
    graph = build_graph(
        intake_llm=FakeIntakeLLM(),
        search_llm=ThreeVariantSearchLLM(),
        analyse_llm=FakeAnalyseLLM(),
        brief_llm=FakeBriefLLM(),
    )
    with (
        patch("scout_agent.nodes.search.get_jobs_provider", return_value=provider),
        patch("scout_agent.tools.jobs_api.get_jobs_provider", return_value=provider),
    ):
        result = graph.invoke(
            initial_state("Niche Role, Remote"),
            config={"configurable": {"thread_id": "test-jobicy-3-variants-0-results"}},
        )

    # 3 variants * (1 initial + 2 broaden retries) = 9 Jobicy calls; budget guard did not block Jobicy
    assert result["retry_count"] == 2
    assert provider.calls == 9
    assert result["api_calls_made"] == 0
