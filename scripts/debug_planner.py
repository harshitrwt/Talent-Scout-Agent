from langchain_core.messages import HumanMessage, SystemMessage

from scout_agent.config import get_llm
from scout_agent.nodes.search import (
    _BROADEN_SYSTEM_PROMPT,
    _PLAN_SYSTEM_PROMPT,
    _SimpleSearchPlan,
)
from scout_agent.schemas import SearchPlan


def main() -> None:
    llm = get_llm(temperature=0.0)

    plan_msgs = [
        SystemMessage(content=_PLAN_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Role: Data Analyst\n"
                "Location: Remote\n"
                "Preferences: {}\n"
                "Clarifications: []\n"
                "Retry count: 0"
            )
        ),
    ]
    broaden_msgs = [
        SystemMessage(content=_BROADEN_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Current retry: 1 of 2\n"
                "Role: Data Analyst\n"
                "Previous plan: {'title_variants': ['Data Analyst'], 'location': 'Austin, TX', 'date_range_days': 30, 'target_count': 50, 'broadening_note': None}\n"
                "Postings found so far: 3"
            )
        ),
    ]

    for label, schema, msgs in [
        ("plan_search (SearchPlan)", SearchPlan, plan_msgs),
        ("plan_search (_SimpleSearchPlan)", _SimpleSearchPlan, plan_msgs),
        ("broaden_search (_SimpleSearchPlan)", _SimpleSearchPlan, broaden_msgs),
    ]:
        print(f"\n=== {label} ===")
        try:
            res = llm.with_structured_output(schema, include_raw=True).invoke(msgs)
            # pyrefly: ignore[missing-attribute]
            print("parsed:", res.get("parsed"))
            print("parsing_error:", repr(res.get("parsing_error")))
            raw = res.get("raw")
            print("raw.content:", repr(getattr(raw, "content", None))[:200])
            print("raw.tool_calls:", getattr(raw, "tool_calls", None))
        except Exception as exc:
            print("EXCEPTION:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
