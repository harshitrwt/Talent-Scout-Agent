from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes.intake import clarify_user, intake_and_assess
from .nodes.search import fetch_postings, plan_search
from .state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["plan_search", "clarify_user"]:
    """Conditional Edge 1: route clear requests to planning, vague ones to HITL."""
    if state.get("is_clear"):
        return "plan_search"
    return "clarify_user"


def analyse_batches(state: ScoutState) -> dict[str, Any]:
    """Stub: placeholder for batched LLM market analysis."""
    return {
        "batch_analyses": [{"stub": True, "posting_count": len(state.get("postings", []))}],
        "run_notes": ["[Stub] analyse_batches completed (dummy run)."],
    }


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Stub: placeholder for structured brief generation."""
    role = state.get("role", "Unknown")
    location = state.get("location", "Unknown")
    answers = state.get("clarifying_answers", [])
    summary = f"[Stub Brief] Role: {role} | Location: {location}"
    if answers:
        summary += f" | Clarifications: {answers}"
    return {
        "brief_markdown": summary,
        "run_notes": ["[Stub] write_brief generated dummy markdown."],
    }


def build_graph(checkpointer: Any = None, intake_llm: Any = None, search_llm: Any = None):
    """Assemble and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node(
        "intake_and_assess",
        lambda state: intake_and_assess(state, llm=intake_llm),
    )
    builder.add_node("clarify_user", clarify_user)
    builder.add_node(
        "plan_search",
        lambda state: plan_search(state, llm=search_llm),
    )
    builder.add_node(
        "fetch_postings",
        lambda state: fetch_postings(state, llm=search_llm),
    )
    builder.add_node("analyse_batches", analyse_batches)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_and_assess")
    builder.add_conditional_edges(
        "intake_and_assess",
        route_after_intake,
        {
            "clarify_user": "clarify_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_user", "intake_and_assess")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_edge("fetch_postings", "analyse_batches")
    builder.add_edge("analyse_batches", "write_brief")
    builder.add_edge("write_brief", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)
