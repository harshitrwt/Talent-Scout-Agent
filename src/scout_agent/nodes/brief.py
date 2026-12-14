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
from ..utils.llm import invoke_with_retry

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_OUTPUTS_DIR = _REPO_ROOT / "outputs"

_BRIEF_SYSTEM_PROMPT = """You are a senior talent market analyst writing an executive brief for a client.
You will receive ONLY pre-computed metrics (posting counts, recency, top employers, salary stats,
top skills, run notes, and a pre-selected hiring_outlook label).

Strict rules:
1. NEVER invent or estimate any number not present in the provided metrics.
2. Summary: 2-3 crisp sentences describing the market for this role and location.
3. Insights: 3-5 concrete findings — one finding per insight, with its exact count. Every insight MUST name specific skills, employers, or salary numbers with their exact counts from the metrics (e.g. "Python appears in 18 postings"). NEVER use vague phrases like "across multiple postings", "several employers", or "various skills".
4. Recommendations: suggested_title, salary_band (using the computed currency/period or "Not enough disclosed pay data"), and top_skills to lead the job description with.
5. Hiring outlook: use the provided suggested_outlook label and write a concise one-line reason. If total_postings < MIN_POSTINGS (thin data), state clearly in the reason that data was thin.
6. If an employer_concentration_warning is present, mention it as a caveat (never as a High-confidence market-wide insight).
"""


def derive_hiring_outlook(
    demand: dict[str, Any],
    salary: dict[str, Any],
    top_skills: list[dict[str, Any]],
    requested_matches: int | None = None,
    location_scope: str = "requested",
) -> HiringOutlookLabel:
    """Derive HiringOutlookLabel deterministically from computed metrics.

    Rules:
    - total_postings < MIN_POSTINGS (or broadened globally with < MIN_POSTINGS local matches)
      -> 'Hard to fill' (scarce/thin local market signal)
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
    if location_scope == "broadened_global" and requested_matches is not None and requested_matches < MIN_POSTINGS:
        return "Hard to fill"
    if total >= 40 and (disclosure < 35.0 or share_7d >= 40.0):
        return "Competitive"
    if total >= 30 and disclosure >= 35.0 and len(top_skills) > 0:
        return "Favourable"
    return "Competitive"


_VAGUE_INSIGHT_PHRASES = (
    "across multiple postings",
    "several employers",
    "various skills",
    "among top employer requirements",
    "many postings",
    "numerous postings",
)


def _has_vague_phrase(text: str) -> bool:
    low = text.lower()
    return any(phrase in low for phrase in _VAGUE_INSIGHT_PHRASES)


def _is_remote_location(location: str) -> bool:
    low = location.strip().lower()
    return "remote" in low or low in ("anywhere", "global", "worldwide")


def _build_outlook_reason(
    label: HiringOutlookLabel,
    demand: dict[str, Any],
    salary: dict[str, Any],
    location: str,
    matched_count: int,
    total_postings: int,
    location_scope: str,
    scope_label: str,
) -> str:
    """Generate hiring_outlook.reason deterministically from computed metrics."""
    if total_postings == 0:
        return "No postings could be retrieved, so this is not evidence of scarce talent."
    share_7d = demand.get("share_last_7d_pct", 0.0)
    disclosure = salary.get("disclosure_rate_pct", 0.0)
    if _is_remote_location(location):
        if total_postings < MIN_POSTINGS:
            return (
                f"{total_postings} remote postings ({share_7d}% in the last 7 days, {disclosure}% pay disclosure); "
                f"fewer than {MIN_POSTINGS}, so this is directional and not evidence of talent scarcity."
            )
    elif total_postings < MIN_POSTINGS or matched_count < MIN_POSTINGS:
        return (
            f"Only {matched_count} of {total_postings} postings matched {location}; "
            "limited local data, so this is directional and not evidence of talent scarcity."
        )
    if location_scope == "broadened_global" and not _is_remote_location(location):
        return (
            f"Scope broadened to {scope_label} ({matched_count} of {total_postings} postings matched {location}); "
            f"{share_7d}% posted in the last 7 days and {disclosure}% disclose pay."
        )
    if label == "Favourable":
        return (
            f"{total_postings} postings with {disclosure}% pay disclosure and "
            f"{share_7d}% posted in the last 7 days indicate favourable hiring conditions."
        )
    return (
        f"{total_postings} postings ({share_7d}% in the last 7 days, {disclosure}% pay disclosure) "
        "indicate a competitive market."
    )


def _templated_summary(
    role: str,
    location: str,
    total_postings: int,
    matched_count: int,
    salary: dict[str, Any],
    location_scope: str,
    scope_label: str,
) -> str:
    """Deterministic fallback summary grounded strictly in computed metrics."""
    band = _format_salary_band(salary)
    disclosure = salary.get("disclosure_rate_pct", 0.0)
    if _is_remote_location(location):
        return (
            f"Analysed {total_postings} remote postings for {role}. "
            f"Pay is disclosed in {disclosure}% of postings ({band})."
        )
    if location_scope == "broadened_global":
        return (
            f"Only {matched_count} of {total_postings} postings matched {location}; "
            f"the rest are {scope_label} roles. Pay is disclosed in {disclosure}% of postings ({band})."
        )
    return (
        f"Analysed {total_postings} postings for {role} in {location}. "
        f"Pay is disclosed in {disclosure}% of postings ({band})."
    )


def format_brief_heading(
    role: str = "",
    location: str = "",
    location_scope: str = "requested",
    scope_label: str = "",
) -> str:
    """Shared heading formatter used by both Markdown renderer and Rich CLI."""
    heading = "Talent Market Brief"
    clean_role = role.strip().title() if role else ""
    clean_loc = location.strip()
    if clean_role or clean_loc:
        heading += f": {clean_role} — {clean_loc}".strip(" —")
    if _is_remote_location(clean_loc):
        heading += " (remote/global)"
    elif location_scope == "broadened_global":
        label = scope_label or "global/remote"
        heading += f" (broadened: {label} results)"
    return heading
def _format_salary_band(salary: dict[str, Any]) -> str:
    """Build recommendations.salary_band deterministically from computed salary stats."""
    if salary.get("median") is None:
        return "Insufficient disclosed pay data"
    p25 = float(salary["p25"])
    p75 = float(salary["p75"])
    median = float(salary["median"])
    period = salary.get("period") or "annual"
    currency = salary.get("currency")
    sample_count = int(salary.get("sample_count", 0))
    has_currency = bool(currency and str(currency).lower() != "unspecified")

    if sample_count == 1 or p25 == p75:
        base = f"{currency} {median:,.0f}" if has_currency else f"{median:,.0f}"
        if sample_count == 1:
            return (
                f"{base} (single posting)"
                if has_currency
                else f"{base} (single posting; currency not stated by source)"
            )
        suffix = f" ({period})" if has_currency else f" ({period}; currency not stated by source)"
        band = f"{base}{suffix}"
    else:
        if not has_currency:
            band = f"{p25:,.0f}–{p75:,.0f} (median {median:,.0f}, {period}; currency not stated by source)"
        else:
            band = f"{currency} {p25:,.0f}–{p75:,.0f} (median {median:,.0f}, {period})"

    if 0 < sample_count < 5:
        band += f" — based on {sample_count} postings"
    return band


def _collect_allowed_numbers(metrics: dict[str, Any], total_postings: int) -> set[float]:
    """Collect all valid numbers from computed metrics and derived totals."""
    allowed: set[float] = {float(total_postings), float(MIN_POSTINGS), 7.0, 30.0}
    demand = metrics.get("demand", {})
    salary = metrics.get("salary", {})
    top_skills = metrics.get("top_skills", [])

    for key in ("total_postings", "posted_last_7d", "posted_last_30d", "share_last_7d_pct", "share_last_30d_pct"):
        val = demand.get(key)
        if isinstance(val, (int, float)):
            allowed.add(float(val))
            allowed.add(float(round(val)))
    for emp in demand.get("top_employers", []):
        cnt = emp.get("count")
        if isinstance(cnt, (int, float)):
            allowed.add(float(cnt))

    for key in ("disclosed_count", "disclosure_rate_pct", "sample_count", "median", "p25", "p75"):
        val = salary.get(key)
        if isinstance(val, (int, float)):
            allowed.add(float(val))
            allowed.add(float(round(val)))

    for sk in top_skills:
        cnt = sk.get("posting_count")
        if isinstance(cnt, (int, float)):
            allowed.add(float(cnt))

    return allowed


def _finding_numbers_supported(finding: str, allowed: set[float]) -> bool:
    """Return True if every number in finding matches a computed metric."""
    raw_nums = re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", finding)
    for raw in raw_nums:
        val = float(raw.replace(",", ""))
        if not any(abs(val - a) <= 1.0 for a in allowed):
            return False
    return True


def _templated_insights(metrics: dict[str, Any], total_postings: int) -> list[Insight]:
    """Deterministic fallback insights built strictly from computed metrics."""
    demand = metrics.get("demand", {})
    salary = metrics.get("salary", {})
    top_skills = metrics.get("top_skills", [])
    templates: list[Insight] = []

    if top_skills:
        sk = top_skills[0]
        cnt = int(sk["posting_count"])
        templates.append(
            Insight(
                finding=f"{sk['skill']} is the top requested skill, appearing in {cnt} postings.",
                confidence=get_confidence_level(cnt),
                posting_count=cnt,
            )
        )
    if salary.get("sample_count", 0) > 0:
        sc = int(salary["sample_count"])
        templates.append(
            Insight(
                finding=f"Pay is disclosed in {salary.get('disclosure_rate_pct', 0.0)}% of postings ({sc} in {salary.get('currency') or 'primary'}).",
                confidence=get_confidence_level(sc),
                posting_count=sc,
            )
        )
    if demand.get("top_employers"):
        emp = demand["top_employers"][0]
        cnt = int(emp["count"])
        templates.append(
            Insight(
                finding=f"{emp['company']} leads hiring volume with {cnt} postings.",
                confidence=get_confidence_level(cnt),
                posting_count=cnt,
            )
        )
    templates.append(
        Insight(
            finding=f"Analysed {total_postings} unique postings ({demand.get('posted_last_30d', 0)} posted in the last 30 days).",
            confidence=get_confidence_level(total_postings),
            posting_count=total_postings,
        )
    )
    return templates


def _enforce_brief_invariants(
    brief: MarketBrief,
    state: ScoutState,
    suggested_label: HiringOutlookLabel,
    extra_assumptions: list[str],
) -> MarketBrief:
    """Override confidence tags, salary_band, outlook label, and run_notes deterministically."""
    metrics = state.get("aggregated_metrics") or {}
    demand = metrics.get("demand", {})
    salary = metrics.get("salary", {})
    conc_warning = demand.get("employer_concentration_warning")

    total_postings = len(state.get("postings", []))
    allowed_numbers = _collect_allowed_numbers(metrics, total_postings)
    verified_count_set: set[int] = {total_postings}
    for key in ("total_postings", "posted_last_7d", "posted_last_30d"):
        v = demand.get(key)
        if isinstance(v, (int, float)):
            verified_count_set.add(int(v))
    for emp in demand.get("top_employers", []):
        if isinstance(emp.get("count"), (int, float)):
            verified_count_set.add(int(emp["count"]))
    for key in ("disclosed_count", "sample_count"):
        v = salary.get(key)
        if isinstance(v, (int, float)):
            verified_count_set.add(int(v))
    for sk in metrics.get("top_skills", []):
        if isinstance(sk.get("posting_count"), (int, float)):
            verified_count_set.add(int(sk["posting_count"]))

    fallback_pool = _templated_insights(metrics, total_postings)
    fallback_idx = 0

    fixed_insights: list[Insight] = []
    for ins in brief.insights:
        if not _finding_numbers_supported(ins.finding, allowed_numbers) or _has_vague_phrase(ins.finding):
            replacement = fallback_pool[fallback_idx % len(fallback_pool)]
            fallback_idx += 1
            fixed_insights.append(replacement)
            continue

        mentioned_verified = [
            int(raw.replace(",", ""))
            for raw in re.findall(
                r"(?<![\d,.$£€₹])\b(\d+(?:,\d{3})*)\b(?!\s*(?:%|percent|days?))",
                ins.finding,
                re.IGNORECASE,
            )
            if int(raw.replace(",", "")) in verified_count_set
        ]
        posting_count = min(mentioned_verified) if mentioned_verified else ins.posting_count
        conf = get_confidence_level(posting_count)
        if conc_warning and conf == "High" and any(
            w in ins.finding.lower() for w in ("employer", "concentration", "dominated", "top hiring")
        ):
            conf = "Medium"
        fixed_insights.append(
            Insight(
                finding=ins.finding,
                confidence=conf,
                posting_count=posting_count,
            )
        )
    answers = [str(a) for a in state.get("clarifying_answers", [])]
    qa_questions = [
        a.split("| A:")[0].replace("Q:", "", 1).strip()
        for a in answers
        if "| A:" in a
    ]
    questions = list(dict.fromkeys([*qa_questions, *state.get("clarifying_questions", [])]))
    state_assumptions = [
        note
        for note in state.get("run_notes", [])
        if note.startswith("Assumption:")
        or note.startswith("Excluded ")
        or "Thin data" in note
        or "concentration caveat" in note.lower()
        or "No valid salary data" in note
        or "City-level search isn't available" in note
        or "Jobicy is remote-focused" in note
    ]
    if conc_warning:
        state_assumptions.append(conc_warning)

    def _clean_assumption(text: str) -> str:
        t = text.strip()
        return t[len("Assumption:"):].strip() if t.lower().startswith("assumption:") else t

    # Drop any LLM-written assumptions; keep only code-generated notes from state/extra_assumptions.
    merged_assumptions = list(
        dict.fromkeys(
            _clean_assumption(a)
            for a in [*state_assumptions, *extra_assumptions]
            if _clean_assumption(a)
        )
    )

    location = str(state.get("location") or "requested location")
    role = str(state.get("role") or "Target Role").strip().title()
    location_scope = str(state.get("location_scope") or "requested")
    scope_label = str(state.get("broadened_scope_label") or "remote/global").strip()
    matched_count = state.get("requested_location_matches")
    if matched_count is None:
        matched_count = total_postings

    reason = _build_outlook_reason(
        suggested_label,
        demand,
        salary,
        location,
        matched_count,
        total_postings,
        location_scope,
        scope_label,
    )

    summary = brief.summary.strip()
    summary = re.sub(r"\bhealthy pool\b", f"broadened {scope_label} pool", summary, flags=re.IGNORECASE)
    summary_unsupported = not _finding_numbers_supported(summary, allowed_numbers) or _has_vague_phrase(summary)
    false_place_claim = False
    if _is_remote_location(location) or location_scope == "broadened_global" or matched_count < MIN_POSTINGS:
        if re.search(r"\bin\s+(?:the\s+)?[A-Z][a-zA-Z]+", summary):
            false_place_claim = True

    if summary_unsupported or false_place_claim:
        summary = _templated_summary(
            role,
            location,
            total_postings,
            matched_count,
            salary,
            location_scope,
            scope_label,
        )
    elif location_scope == "broadened_global" and not _is_remote_location(location):
        prefix = f"Only {matched_count} of {total_postings} postings matched {location}; the rest are {scope_label} roles."
        if not summary.startswith(prefix):
            summary = f"{prefix} {summary}"

    top_skills_metrics = metrics.get("top_skills", [])
    min_skill_count = max(2, round(0.05 * total_postings)) if total_postings > 0 else 1
    filtered_skills = [
        s["skill"] for s in top_skills_metrics if int(s.get("posting_count", 0)) >= min_skill_count
    ]
    if not filtered_skills and top_skills_metrics:
        filtered_skills = [s["skill"] for s in top_skills_metrics if int(s.get("posting_count", 0)) >= 1]
    final_top_skills = filtered_skills[:5]

    suggested_title = (
        brief.recommendations.suggested_title.strip().title()
        if brief.recommendations.suggested_title.strip()
        else str(state.get("role") or "Target Role").strip().title()
    )
    fixed_recommendations = Recommendations(
        suggested_title=suggested_title,
        salary_band=_format_salary_band(salary),
        top_skills=final_top_skills,
    )

    return MarketBrief(
        summary=summary,
        insights=fixed_insights,
        recommendations=fixed_recommendations,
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
    salary_band = _format_salary_band(salary)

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

    reason = _build_outlook_reason(
        suggested_label,
        demand,
        salary,
        location,
        total,
        total,
        str(state.get("location_scope") or "requested"),
        str(state.get("broadened_scope_label") or "remote/global"),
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


def render_brief_markdown(
    brief: MarketBrief,
    role: str = "",
    location: str = "",
    location_scope: str = "requested",
    scope_label: str = "",
) -> str:
    """Render a MarketBrief deterministically to readable Markdown (no LLM)."""
    heading = format_brief_heading(
        role=role,
        location=location,
        location_scope=location_scope,
        scope_label=scope_label,
    )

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


def _build_zero_postings_brief(state: ScoutState) -> MarketBrief:
    """Deterministic brief when 0 postings were retrieved (skips LLM)."""
    role = str(state.get("role") or "Target Role").strip().title()
    location = str(state.get("location") or "Target Location").strip()
    answers = [str(a) for a in state.get("clarifying_answers", [])]
    qa_questions = [
        a.split("| A:")[0].replace("Q:", "", 1).strip()
        for a in answers
        if "| A:" in a
    ]
    questions = list(dict.fromkeys([*qa_questions, *state.get("clarifying_questions", [])]))
    assumptions = [
        note[len("Assumption:"):].strip() if note.lower().startswith("assumption:") else note
        for note in state.get("run_notes", [])
        if note.startswith("Assumption:") or "Thin data" in note or "error" in note.lower()
    ]

    return MarketBrief(
        summary=(
            f"No postings were retrieved for {role} in {location}. "
            if not _is_remote_location(location)
            else f"No remote/global postings were retrieved for {role}. "
        ) + "No compensation or skill recommendations can be derived from this run.",
        insights=[
            Insight(
                finding=f"0 postings were retrieved for {role} in {location}.",
                confidence="Low",
                posting_count=0,
            )
        ],
        recommendations=Recommendations(
            suggested_title=role,
            salary_band="Insufficient disclosed pay data",
            top_skills=[],
        ),
        hiring_outlook=HiringOutlook(
            label="Hard to fill",
            reason="No postings could be retrieved, so this is not evidence of scarce talent.",
        ),
        run_notes=RunNotes(
            questions_asked=questions,
            answers_given=answers,
            postings_analysed=0,
            assumptions=list(dict.fromkeys(assumptions)),
        ),
    )


def write_brief(
    state: ScoutState,
    llm: Any = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate, validate, render, and save the final structured MarketBrief."""
    postings = state.get("postings", [])
    metrics = state.get("aggregated_metrics") or {}
    demand = metrics.get("demand", {})
    salary = metrics.get("salary", {})
    top_skills = metrics.get("top_skills", [])

    location_scope = state.get("location_scope", "requested")
    matched_count = state.get("requested_location_matches")
    suggested_label = derive_hiring_outlook(
        demand,
        salary,
        top_skills,
        requested_matches=matched_count,
        location_scope=location_scope,
    )
    role = str(state.get("role") or "Unknown Role").strip().title()
    location = str(state.get("location") or "Unknown Location").strip()

    notes: list[str] = []
    if len(postings) == 0:
        brief = _build_zero_postings_brief(state)
        notes.append("write_brief skipped LLM (0 postings retrieved; built deterministic brief).")
    else:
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

        def _call_brief() -> MarketBrief:
            raw_result = structured_llm.invoke(messages)
            return (
                raw_result
                if isinstance(raw_result, MarketBrief)
                else MarketBrief.model_validate(raw_result)
            )

        parsed, last_err = invoke_with_retry(_call_brief, retries=1, backoff=0.0)

        if parsed is None:
            brief = _build_fallback_brief(state, metrics, suggested_label, str(last_err))
            notes.append(f"write_brief used deterministic fallback after retry failed: {last_err}")
        else:
            brief = _enforce_brief_invariants(parsed, state, suggested_label, extra_assumptions=[])

    markdown = render_brief_markdown(
        brief,
        role=role,
        location=location,
        location_scope=location_scope,
        scope_label=str(state.get("broadened_scope_label") or ""),
    )
    json_path, md_path = save_brief_outputs(
        brief, markdown, role=role, location=location, output_dir=output_dir
    )
    notes.append(f"Saved brief outputs to {json_path.name} and {md_path.name}.")

    return {
        "brief": brief,
        "brief_markdown": markdown,
        "run_notes": notes,
    }
