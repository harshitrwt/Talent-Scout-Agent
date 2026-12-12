import sys
import uuid
from typing import Any

from langgraph.types import Command

from .graph import build_graph


def initial_state(raw_request: str) -> dict[str, Any]:
    """Create a clean initial ScoutState dictionary for a new thread."""
    return {
        "raw_request": raw_request,
        "role": "",
        "location": "",
        "preferences": {},
        "is_clear": False,
        "clarifying_questions": [],
        "clarifying_answers": [],
        "clarify_rounds": 0,
        "search_plan": None,
        "retry_count": 0,
        "postings": [],
        "batch_analyses": [],
        "aggregated_metrics": {},
        "brief": None,
        "brief_markdown": "",
        "run_notes": [],
    }


def _get_pending_interrupt(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> Any | None:
    """Extract pending interrupt payload from result (LangGraph >=0.3) or state snapshot (0.2.x)."""
    if "__interrupt__" in result and result["__interrupt__"]:
        return result["__interrupt__"][0].value

    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def run_cli(raw_request: str | None = None) -> None:
    """Run the Scout graph interactively, handling HITL interrupts via terminal input."""
    request_text = raw_request or input("Enter hiring request (e.g. 'Engineer, Texas'): ").strip()
    if not request_text:
        print("No hiring request provided. Exiting.")
        return

    graph = build_graph()
    thread_id = f"scout-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\nStarting run on thread_id={thread_id}...")
    result = graph.invoke(initial_state(request_text), config=config)

    # Loop while the graph is paused at an interrupt().
    while (interrupt_payload := _get_pending_interrupt(graph, config, result)) is not None:
        questions = interrupt_payload.get("questions", [])

        print("\nThe agent needs clarification before searching:")
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            ans = input(f"  {idx}. {question}\n     > ").strip()
            answers.append(ans)

        result = graph.invoke(Command(resume=answers), config=config)

    print("\n=== Run Complete ===")
    print(result.get("brief_markdown", "(no brief generated)"))
    print("\n=== Run Notes ===")
    for note in result.get("run_notes", []):
        print(f"- {note}")


if __name__ == "__main__":
    arg_request = " ".join(sys.argv[1:]).strip() or None
    run_cli(arg_request)
