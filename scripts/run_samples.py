import argparse
from pathlib import Path
import time
from typing import Any

from langgraph.types import Command

from scout_agent.cli import _get_pending_interrupt, initial_state
from scout_agent.graph import build_graph
from scout_agent.nodes.brief import render_brief_markdown
from scout_agent.schemas import MarketBrief

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SAMPLES_DIR = _REPO_ROOT / "samples"


def _pick_scripted_answer(question: str, index: int) -> str:
    """Map each clarifying question to the matching scripted answer."""
    q = question.lower()
    if any(word in q for word in ("location", "where", "city", "state", "region", "remote", "onsite", "on-site")):
        return "Remote"
    if any(word in q for word in ("seniority", "level", "experience", "junior", "senior")):
        return "Mid-level"
    if any(word in q for word in ("stack", "skill", "language", "tech", "framework")):
        return "General software engineering"
    if any(word in q for word in ("type", "discipline", "role", "specialty", "specialization", "kind", "engineer")):
        return "Software engineer"
    return "Software engineer" if index == 0 else "Remote"


def _run_case(
    name: str,
    raw_request: str,
    folder_name: str,
    scripted: bool = False,
) -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": f"sample-{folder_name}"}}

    print(f"\n=== Running sample: {name} ({raw_request!r}) ===")
    result: dict[str, Any] = graph.invoke(initial_state(raw_request), config=config)

    transcript_lines = [
        f"# Sample Run Transcript: {raw_request}",
        "",
        f"- **Initial Request:** `{raw_request}`",
    ]

    round_num = 0
    while (payload := _get_pending_interrupt(graph, config, result)) is not None:
        round_num += 1
        questions: list[str] = payload.get("questions", [])
        if not scripted:
            raise RuntimeError(f"Unexpected interrupt on clear sample {name}: {questions}")

        answers = [_pick_scripted_answer(q, idx) for idx, q in enumerate(questions)]
        transcript_lines.append(f"\n## Clarification Round {round_num}")
        for q, a in zip(questions, answers):
            transcript_lines.append(f"- **Q:** {q}")
            transcript_lines.append(f"  - **A:** {a}")

        result = graph.invoke(Command(resume=answers), config=config)

    if round_num == 0:
        transcript_lines.append("- **Clarifications:** None (request was clear; skipped HITL pause).")

    brief: MarketBrief | None = result.get("brief")
    if brief is None:
        raise RuntimeError(f"No MarketBrief produced for {name}")

    markdown = result.get("brief_markdown") or render_brief_markdown(
        brief, role=result.get("role", ""), location=result.get("location", "")
    )

    out_dir = _SAMPLES_DIR / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(markdown, encoding="utf-8")
    (out_dir / "transcript.md").write_text("\n".join(transcript_lines) + "\n", encoding="utf-8")

    print(f"Saved brief.json, brief.md, and transcript.md to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample runs in samples/.")
    parser.add_argument(
        "--only",
        choices=("clear", "ambiguous", "all"),
        default="all",
        help="Run only one sample or both (default: all, with a 65s Gemini free-tier cooldown).",
    )
    args = parser.parse_args()

    if args.only in ("clear", "all"):
        _run_case(
            name="Clear Request",
            raw_request="Data Analyst, New York",
            folder_name="clear_data_analyst_new_york",
            scripted=False,
        )

    if args.only == "all":
        print("\nWaiting 65s for Gemini free-tier RPM quota to reset...")
        time.sleep(65)

    if args.only in ("ambiguous", "all"):
        _run_case(
            name="Ambiguous Request",
            raw_request="Engineer",
            folder_name="ambiguous_engineer",
            scripted=True,
        )


if __name__ == "__main__":
    main()
