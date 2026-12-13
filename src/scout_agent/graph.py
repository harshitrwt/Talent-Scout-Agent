from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .config import MAX_API_CALLS_PER_RUN, MAX_RETRIES, MIN_POSTINGS
from .nodes.analyse import analyse_batches
from .nodes.brief import write_brief
from .nodes.intake import clarify_user, intake_and_assess
from .nodes.search import broaden_search, fetch_postings, plan_search
from .state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["plan_search", "clarify_user"]:
    """Conditional Edge 1: route clear requests to planning, vague ones to HITL."""
    if state.get("is_clear"):
        return "plan_search"
    return "clarify_user"


def route_after_fetch(state: ScoutState) -> Literal["broaden_search", "analyse_batches"]:
    """Conditional Edge 2: broaden if too few postings, retries remain, and API budget remains."""
    postings_count = len(state.get("postings", []))
    retry_count = state.get("retry_count", 0)
    api_calls_made = state.get("api_calls_made", 0)
    if postings_count < MIN_POSTINGS and retry_count < MAX_RETRIES and api_calls_made < MAX_API_CALLS_PER_RUN:
        return "broaden_search"
    return "analyse_batches"


def build_graph(
    checkpointer: Any = None,
    intake_llm: Any = None,
    search_llm: Any = None,
    analyse_llm: Any = None,
    brief_llm: Any = None,
):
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
    builder.add_node(
        "broaden_search",
        lambda state: broaden_search(state, llm=search_llm),
    )
    builder.add_node(
        "analyse_batches",
        lambda state: analyse_batches(state, llm=analyse_llm),
    )
    builder.add_node(
        "write_brief",
        lambda state: write_brief(state, llm=brief_llm),
    )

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
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "analyse_batches": "analyse_batches",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batches", "write_brief")
    builder.add_edge("write_brief", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)
