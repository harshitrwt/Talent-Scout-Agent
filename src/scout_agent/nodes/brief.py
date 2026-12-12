import json
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import MIN_POSTINGS, get_confidence_level, get_llm
from ..schemas import (
    HiringOutlook,
    HiringOutlookLabel,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from ..state import ScoutState

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_OUTPUTS_DIR = _REPO_ROOT / "outputs"

_BRIEF_SYSTEM_PROMPT = """You are a senior talent market analyst writing an executive brief for a client.
You will receive ONLY pre-computed metrics (posting counts, recency, top employers, salary stats,
top skills, run notes, and a pre-selected hiring_outlook label).

Strict rules:
1. NEVER invent or estimate any number not present in the provided metrics.
2. Summary: 2-3 crisp sentences describing the market for this role and location.
3. Insights: 3-5 concrete findings, each citing the exact posting_count from the metrics.
4. Recommendations: suggested_title, salary_band (using the computed currency/period or "Not enough disclosed pay data"), and top_skills to lead the job description with.
5. Hiring outlook: use the provided suggested_outlook label and write a concise one-line reason. If total_postings < MIN_POSTINGS (thin data), state clearly in the reason that data was thin.
"""


def derive_hiring_outlook(
    demand: dict[str, Any],
    salary: dict[str, Any],
    top_skills: list[dict[str, Any]],
) -> HiringOutlookLabel:
    """Derive HiringOutlookLabel deterministically from computed metrics.

    Rules:
    - total_postings < MIN_POSTINGS -> 'Hard to fill' (scarce/thin market signal)
    - total_postings >= 40 and (disclosure_rate_pct < 35 or share_last_7d_pct >= 40)
      -> 'Competitive' (high employer demand; pay transparency & ad quality matter)
    - total_postings >= 30 and disclosure_rate_pct >= 35 -> 'Favourable'
    - otherwise -> 'Competitive'
    """
    total = int(demand.get("total_postings", 0))
    share_7d = float(demand.get("share_last_7d_pct", 0.0))
    disclosure = float(salary.get("disclosure_rate_pct", 0.0))

    if total < MIN_POSTINGS:
        return "Hard to fill"
    if total >= 40 and (disclosure < 35.0 or share_7d >= 40.0):
        return "Competitive"
    if total >= 30 and disclosure >= 35.0 and len(top_skills) > 0:
        return "Favourable"
    return "Competitive"


def _enforce_brief_invariants(
    brief: MarketBrief,
    state: ScoutState,
    suggested_label: HiringOutlookLabel,
    extra_assumptions: list[str],
) -> MarketBrief:
    """Override confidence tags, outlook label, and run_notes deterministically from state."""
    fixed_insights = [
        Insight(
            finding=ins.finding,
            confidence=get_confidence_level(ins.posting_count),
            posting_count=ins.posting_count,
        )
        for ins in brief.insights
    ]

    total_postings = len(state.get("postings", []))
    questions = list(state.get("clarifying_questions", []))
    answers = [str(a) for a in state.get("clarifying_answers", [])]
    state_assumptions = [
        note for note in state.get("run_notes", []) if note.startswith("Assumption:") or "Thin data" in note
    ]
    merged_assumptions = list(dict.fromkeys([*brief.run_notes.assumptions, *state_assumptions, *extra_assumptions]))

    reason = brief.hiring_outlook.reason.strip()
    if total_postings < MIN_POSTINGS and "thin" not in reason.lower():
        reason = f"{reason} (Note: thin data with {total_postings} postings.)"

    return MarketBrief(
        summary=brief.summary,
        insights=fixed_insights,
        recommendations=brief.recommendations,
        hiring_outlook=HiringOutlook(label=suggested_label, reason=reason),
        run_notes=RunNotes(
            questions_asked=questions,
            answers_given=answers,
            postings_analysed=total_postings,
            assumptions=merged_assumptions,
        ),
    )


def _build_fallback_brief(
    state: ScoutState,
    metrics: dict[str, Any],
    suggested_label: HiringOutlookLabel,
    error_reason: str,
) -> MarketBrief:
    """Deterministic minimal brief used if LLM structured output fails twice."""
    demand = metrics.get("demand", {})
    salary = metrics.get("salary", {})
    top_skills = metrics.get("top_skills", [])

    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    total = int(demand.get("total_postings", len(state.get("postings", []))))

    top_skill_names = [s["skill"] for s in top_skills[:5]]
    salary_band = "Insufficient disclosed pay data"
    if salary.get("median") is not None:
        cur = salary.get("currency") or ""
        salary_band = (
            f"{cur} {salary['p25']:,.0f}–{salary['p75']:,.0f} "
            f"(median {salary['median']:,.0f}, {salary.get('period', 'annual')})"
        ).strip()

    insights = [
        Insight(
            finding=f"Found {total} unique postings ({demand.get('share_last_7d_pct', 0.0)}% posted in the last 7 days).",
            confidence=get_confidence_level(total),
            posting_count=total,
        )
    ]
    if salary.get("sample_count", 0) > 0:
        sc = int(salary["sample_count"])
        insights.append(
            Insight(
                finding=f"{salary.get('disclosure_rate_pct', 0.0)}% of postings disclosed pay; median is {salary_band}.",
                confidence=get_confidence_level(sc),
                posting_count=sc,
            )
        )
    if top_skills:
        top_s = top_skills[0]
        cnt = int(top_s["posting_count"])
        insights.append(
            Insight(
                finding=f"Top requested skill is {top_s['skill']} (mentioned in {cnt} postings).",
                confidence=get_confidence_level(cnt),
                posting_count=cnt,
            )
        )

    reason = (
        f"Thin data ({total} postings < {MIN_POSTINGS}); treat findings as directional."
        if total < MIN_POSTINGS
        else f"Based on {total} postings and {salary.get('disclosure_rate_pct', 0.0)}% pay disclosure."
    )

    fallback = MarketBrief(
        summary=(
            f"Analysed {total} postings for {role} in {location}. "
            f"Generated via deterministic fallback after structured-output retry failed."
        ),
        insights=insights,
        recommendations=Recommendations(
            suggested_title=role,
            salary_band=salary_band,
            top_skills=top_skill_names,
        ),
        hiring_outlook=HiringOutlook(label=suggested_label, reason=reason),
        run_notes=RunNotes(
            questions_asked=[],
            answers_given=[],
            postings_analysed=total,
            assumptions=[],
        ),
    )
    return _enforce_brief_invariants(
        fallback,
        state,
        suggested_label,
        extra_assumptions=[f"Fallback brief used because LLM output failed: {error_reason}"],
    )


def render_brief_markdown(brief: MarketBrief, role: str = "", location: str = "") -> str:
    """Render a MarketBrief deterministically to readable Markdown (no LLM)."""
    heading = "Talent Market Brief"
    if role or location:
        heading += f": {role} — {location}".strip(" —")

    lines = [
        f"# {heading}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"**{brief.hiring_outlook.label}** — {brief.hiring_outlook.reason}",
        "",
        "## Key Insights",
    ]
    for ins in brief.insights:
        lines.append(f"- **[{ins.confidence} | {ins.posting_count} postings]** {ins.finding}")

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
            f"- **Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills) or 'N/A'}",
            "",
            "## Run Notes",
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
        ]
    )
    if brief.run_notes.questions_asked:
        lines.append(f"- **Questions Asked:** {'; '.join(brief.run_notes.questions_asked)}")
    if brief.run_notes.answers_given:
        lines.append(f"- **Answers Given:** {'; '.join(brief.run_notes.answers_given)}")
    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for assumption in brief.run_notes.assumptions:
            lines.append(f"  - {assumption}")

    return "\n".join(lines) + "\n"


def save_brief_outputs(
    brief: MarketBrief,
    markdown: str,
    role: str,
    location: str,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Save brief JSON and Markdown files into outputs/ and return their paths."""
    target_dir = output_dir or _DEFAULT_OUTPUTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_slug = f"{role}_{location}".strip("_") or "market_brief"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_slug).strip("_").lower()

    json_path = target_dir / f"{slug}.json"
    md_path = target_dir / f"{slug}.md"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def write_brief(
    state: ScoutState,
    llm: Any = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate, validate, render, and save the final structured MarketBrief."""
    metrics = state.get("aggregated_metrics") or {}
    demand = metrics.get("demand", {})
    salary = metrics.get("salary", {})
    top_skills = metrics.get("top_skills", [])

    suggested_label = derive_hiring_outlook(demand, salary, top_skills)
    role = state.get("role") or "Unknown Role"
    location = state.get("location") or "Unknown Location"

    payload = {
        "role": role,
        "location": location,
        "preferences": state.get("preferences", {}),
        "min_postings_threshold": MIN_POSTINGS,
        "suggested_hiring_outlook": suggested_label,
        "demand": demand,
        "salary": salary,
        "top_skills": top_skills,
        "run_notes": state.get("run_notes", []),
    }

    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(MarketBrief)
    messages = [
        SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content=f"Computed market metrics:\n{json.dumps(payload, indent=2)}"),
    ]

    parsed: MarketBrief | None = None
    last_err: Exception | None = None
    for _ in range(2):
        try:
            raw_result = structured_llm.invoke(messages)
            parsed = (
                raw_result
                if isinstance(raw_result, MarketBrief)
                else MarketBrief.model_validate(raw_result)
            )
            break
        except Exception as exc:
            last_err = exc

    notes: list[str] = []
    if parsed is None:
        brief = _build_fallback_brief(state, metrics, suggested_label, str(last_err))
        notes.append(f"write_brief used deterministic fallback after retry failed: {last_err}")
    else:
        brief = _enforce_brief_invariants(parsed, state, suggested_label, extra_assumptions=[])

    markdown = render_brief_markdown(brief, role=role, location=location)
    json_path, md_path = save_brief_outputs(
        brief, markdown, role=role, location=location, output_dir=output_dir
    )
    notes.append(f"Saved brief outputs to {json_path.name} and {md_path.name}.")

    return {
        "brief": brief,
        "brief_markdown": markdown,
        "run_notes": notes,
    }
