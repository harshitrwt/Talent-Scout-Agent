import argparse
import sys
from typing import Any
import uuid

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .graph import build_graph
from .nodes.brief import format_brief_heading
from .schemas import MarketBrief

_CONFIDENCE_COLORS = {
    "High": "bold green",
    "Medium": "bold yellow",
    "Low": "bold red",
}

_OUTLOOK_COLORS = {
    "Favourable": "green",
    "Competitive": "yellow",
    "Hard to fill": "red",
}


def initial_state(raw_request: str) -> dict[str, Any]:
    """Create a clean initial ScoutState dictionary for a new thread."""
    return {
        "raw_request": raw_request,
        "role": "",
        "location": "",
        "country_code": "us",
        "preferences": {},
        "is_clear": False,
        "clarifying_questions": [],
        "clarifying_answers": [],
        "clarify_rounds": 0,
        "search_plan": None,
        "location_scope": "requested",
        "broadened_scope_label": "",
        "requested_location_matches": 0,
        "retry_count": 0,
        "api_calls_made": 0,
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


def render_rich_output(result: dict[str, Any], console: Console | None = None) -> None:
    """Render the final brief once using rich Markdown, Panel, Table, and dim run notes."""
    out = console or Console()
    brief: MarketBrief | None = result.get("brief")
    brief_md: str = result.get("brief_markdown") or "(no brief generated)"

    out.print()
    if brief is None:
        out.print(Markdown(brief_md))
    else:
        heading = format_brief_heading(
            role=result.get("role") or "",
            location=result.get("location") or "",
            location_scope=result.get("location_scope", "requested"),
            scope_label=result.get("broadened_scope_label", ""),
        )

        # 1. Summary
        summary_md = "\n".join([f"# {heading}", "", "## Summary", brief.summary])
        out.print(Markdown(summary_md))

        # 2. Hiring Outlook panel
        outlook_color = _OUTLOOK_COLORS.get(brief.hiring_outlook.label, "cyan")
        out.print(
            Panel(
                f"[{outlook_color} bold]{brief.hiring_outlook.label}[/{outlook_color} bold] — "
                f"{brief.hiring_outlook.reason}",
                title="Hiring Outlook",
                border_style=outlook_color,
            )
        )

        # 3. Key Insights table
        table = Table(title="Key Insights", show_lines=True)
        table.add_column("Confidence", justify="center", no_wrap=True)
        table.add_column("Postings", justify="right", no_wrap=True)
        table.add_column("Finding")

        for ins in brief.insights:
            color = _CONFIDENCE_COLORS.get(ins.confidence, "white")
            table.add_row(
                f"[{color}]{ins.confidence}[/{color}]",
                f"{ins.posting_count:,}",
                ins.finding,
            )
        out.print(table)

        # 4. Recommendations
        recs_md = "\n".join(
            [
                "## Recommendations",
                f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
                f"- **Salary Band:** {brief.recommendations.salary_band}",
                f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills) or 'N/A'}",
            ]
        )
        out.print(Markdown(recs_md))

    # 5. Run Notes
    run_notes = result.get("run_notes", [])
    if run_notes:
        out.print("\n[dim]Run Notes:[/dim]")
        for note in dict.fromkeys(run_notes):
            out.print(f"[dim]  - {note}[/dim]")


def run_cli(raw_request: str | None = None, plain: bool = False) -> None:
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

    if plain:
        print("\n=== Run Complete ===")
        print(result.get("brief_markdown", "(no brief generated)"))
        print("\n=== Run Notes ===")
        for note in result.get("run_notes", []):
            print(f"- {note}")
    else:
        render_rich_output(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", nargs="*", help="Hiring request text (e.g. 'Engineer, Texas')")
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Print plain raw Markdown instead of rich-formatted output.",
    )
    args = parser.parse_args(sys.argv[1:])
    arg_request = " ".join(args.request).strip() or None
    run_cli(arg_request, plain=args.plain)
