from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout_agent.cli import _get_pending_interrupt, initial_state
from scout_agent.config import MAX_RETRIES
from scout_agent.graph import build_graph
from scout_agent.nodes.analyse import BatchSkills, SkillCount
from scout_agent.nodes.intake import IntakeAssessment
from scout_agent.schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from scout_agent.tools.jobs_api import JobicyProvider, search_jobs


def _mock_brief(summary: str = "Brief summary.") -> MarketBrief:
    return MarketBrief(
        summary=summary,
        insights=[Insight(finding="Thin sample", confidence="High", posting_count=0)],
        recommendations=Recommendations(
            suggested_title="Target Role",
            salary_band="Insufficient disclosed pay data",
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


def test_graph_handles_empty_results_timeout_and_429_gracefully() -> None:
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
            return BatchSkills(skills=[])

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


def test_vague_clarifying_answers_stop_after_2_rounds_with_assumption() -> None:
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
            return BatchSkills(skills=[SkillCount(skill="Python", posting_count=1)])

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

        # Round 1 vague answer
        r = graph.invoke(Command(resume=["Not sure yet"]), config=cfg)
        assert _get_pending_interrupt(graph, cfg, r) is not None

        # Round 2 vague answer -> cap stops clarification and proceeds to brief
        r = graph.invoke(Command(resume=["Anywhere in Texas"]), config=cfg)
        assert _get_pending_interrupt(graph, cfg, r) is None

    assert r["clarify_rounds"] == 2
    assert any("Reached max clarification rounds (2)" in n for n in r["run_notes"])
    assert r["brief"] is not None
    assert any("Reached max clarification rounds (2)" in a for a in r["brief"].run_notes.assumptions)
