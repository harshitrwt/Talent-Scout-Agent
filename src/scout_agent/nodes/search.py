from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import MAX_RETRIES, MIN_POSTINGS, get_llm
from ..schemas import JobPosting, SearchPlan
from ..state import ScoutState
from ..tools.jobs_api import search_jobs

_PLAN_SYSTEM_PROMPT = """You are a talent market research planner.
Given the target role, location, optional preferences, and any user clarifications,
draft a concise SearchPlan:
- title_variants: 2 to 4 realistic job title variants employers use for this role.
- location: normalized city, state, country, or "Remote".
- date_range_days: lookback window (default 30).
- target_count: target number of postings to gather (default 50).

If this is a broadening retry (retry_count > 0), widen the search compared to the previous plan:
- Add broader/adjacent title variants,
- Expand city -> metro/state/country or include remote,
- Increase date_range_days (e.g. 30 -> 60 -> 90),
and explain what changed in broadening_note.
"""

_FETCH_SYSTEM_PROMPT = """You are a job-data collection assistant.
You have access to the `search_jobs` tool.
Given a SearchPlan, emit a `search_jobs` tool call for EACH title variant in `title_variants`
using the plan's location and an appropriate `results_per_page` (up to 50) to reach `target_count`.
Do not answer with prose—emit the tool calls directly.
"""


def _dedupe_key(posting: JobPosting) -> tuple[str, str, str]:
    """Normalized (title, company, location) key for plain-Python deduplication."""
    return (
        posting.title.strip().lower(),
        posting.company.strip().lower(),
        posting.location.strip().lower(),
    )


def plan_search(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Draft (or broaden) a structured SearchPlan using the LLM."""
    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(SearchPlan)

    retry_count = state.get("retry_count", 0)
    prev_plan = state.get("search_plan")
    prompt_parts = [
        f"Role: {state.get('role', '')}",
        f"Location: {state.get('location', '')}",
        f"Preferences: {state.get('preferences', {})}",
        f"Clarifications: {state.get('clarifying_answers', [])}",
        f"Retry count: {retry_count}",
    ]
    if prev_plan is not None:
        prompt_parts.append(f"Previous search plan: {prev_plan.model_dump()}")

    # pyrefly: ignore[bad-assignment]
    plan: SearchPlan = structured_llm.invoke(
        [
            SystemMessage(content=_PLAN_SYSTEM_PROMPT),
            HumanMessage(content="\n".join(prompt_parts)),
        ]
    )

    note = f"Search plan (retry {retry_count}): titles={plan.title_variants}, location='{plan.location}'."
    if plan.broadening_note:
        note += f" Broadening: {plan.broadening_note}"

    return {
        "search_plan": plan,
        "retry_count": retry_count,
        "run_notes": [note],
    }


def fetch_postings(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Bind search_jobs to the LLM, execute emitted tool_calls, and dedupe postings."""
    plan = state.get("search_plan")
    if plan is None:
        return {
            "run_notes": ["fetch_postings skipped: no search_plan in state."],
        }

    model = llm or get_llm(temperature=0.0)
    model_with_tools = model.bind_tools([search_jobs])

    response = model_with_tools.invoke(
        [
            SystemMessage(content=_FETCH_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Execute searches for this SearchPlan:\n"
                    f"title_variants={plan.title_variants}\n"
                    f"location={plan.location!r}\n"
                    f"target_count={plan.target_count}"
                )
            ),
        ]
    )

    existing_postings = list(state.get("postings", []))
    seen = {_dedupe_key(p) for p in existing_postings}
    merged_postings = list(existing_postings)

    tool_calls = getattr(response, "tool_calls", None) or []
    notes: list[str] = []
    added_count = 0

    if not tool_calls:
        notes.append("fetch_postings warning: model emitted no tool calls.")

    for call in tool_calls:
        if call.get("name") != search_jobs.name:
            notes.append(f"Ignored unexpected tool call: {call.get('name')}")
            continue

        args = call.get("args") or {}
        result = search_jobs.invoke(args)

        if isinstance(result, str):
            notes.append(f"search_jobs error for args={args}: {result}")
            continue

        for item in result:
            posting = JobPosting(**item)
            key = _dedupe_key(posting)
            if key not in seen:
                seen.add(key)
                merged_postings.append(posting)
                added_count += 1

    notes.append(
        f"Fetched {len(tool_calls)} tool call(s): added {added_count} new unique postings "
        f"(total={len(merged_postings)})."
    )

    retry_count = state.get("retry_count", 0)
    if len(merged_postings) < MIN_POSTINGS and retry_count >= MAX_RETRIES:
        notes.append(
            f"Thin data warning: retries exhausted ({retry_count}/{MAX_RETRIES}) with "
            f"{len(merged_postings)} postings (< MIN_POSTINGS={MIN_POSTINGS}); "
            "proceeding to analysis with available data."
        )

    return {
        "postings": merged_postings,
        "run_notes": notes,
    }


_BROADEN_SYSTEM_PROMPT = """You are a talent market research planner relaxing a search that returned too few postings.
Given the current SearchPlan and retry number, return a broader SearchPlan:
- Add 1-2 broader or adjacent job title variants (keep existing ones too).
- Relax location: on retry 1 widen city to state/region or drop location to ""; on retry 2 drop location to "" (all locations/remote).
- Widen date_range_days (e.g. 30 -> 60 -> 90).
- Set broadening_note to a concise explanation of what was relaxed.
"""


def broaden_search(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Relax the SearchPlan (titles, location, date range) and increment retry_count."""
    next_retry = state.get("retry_count", 0) + 1
    prev_plan = state.get("search_plan") or SearchPlan(
        title_variants=[state.get("role") or "Engineer"],
        location=state.get("location") or "",
    )

    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(SearchPlan)

    # pyrefly: ignore[bad-assignment]
    relaxed_plan: SearchPlan = structured_llm.invoke(
        [
            SystemMessage(content=_BROADEN_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Current retry: {next_retry} of {MAX_RETRIES}\n"
                    f"Role: {state.get('role', '')}\n"
                    f"Previous plan: {prev_plan.model_dump()}\n"
                    f"Postings found so far: {len(state.get('postings', []))}"
                )
            ),
        ]
    )

    note = (
        f"Broadening search (retry {next_retry}/{MAX_RETRIES}): "
        f"{relaxed_plan.broadening_note or 'relaxed titles/location/date range'} "
        f"-> titles={relaxed_plan.title_variants}, location={relaxed_plan.location!r}, "
        f"date_range_days={relaxed_plan.date_range_days}."
    )

    return {
        "search_plan": relaxed_plan,
        "retry_count": next_retry,
        "run_notes": [note],
    }
