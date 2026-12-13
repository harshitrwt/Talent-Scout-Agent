from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from ..config import MAX_CLARIFY_ROUNDS, get_llm
from ..state import ScoutState
from ..tools.jobs_api import ADZUNA_SUPPORTED_COUNTRIES, location_to_country
from ..utils.llm import invoke_with_retry

_BROAD_ROLES = {"engineer", "developer", "manager", "analyst", "designer", "intern", "lead", "consultant"}
_BROAD_REGIONS = {"texas", "california", "india", "usa", "us", "uk", "canada", "australia", "europe"}


class IntakeAssessment(BaseModel):
    """Structured output for evaluating whether a hiring request is clear."""

    role: str = Field(description="Extracted or best-effort job role from the request.")
    location: str = Field(description="Extracted or best-effort location from the request.")
    country_code: str | None = Field(
        default=None,
        description="Two-letter lowercase ISO country code if known (e.g. 'us', 'in', 'gb', 'ca', 'au').",
    )
    seniority: str | None = Field(
        default=None,
        description="Optional seniority level if mentioned (e.g. Junior, Senior, Lead).",
    )
    work_mode: str | None = Field(
        default=None,
        description="Optional work mode if mentioned (e.g. remote, hybrid, on-site).",
    )
    currency: str | None = Field(
        default=None,
        description="Optional preferred salary currency if mentioned (e.g. USD, INR).",
    )
    is_clear: bool = Field(
        description=(
            "True if both the specific role specialization and target location "
            "(city or explicit remote scope) are clear enough to search accurately; "
            "False if ambiguous."
        )
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )


def _heuristic_intake(raw_request: str, answers: list[str]) -> IntakeAssessment:
    """Fallback heuristic parser for 'Role, Location' when the LLM fails."""
    parts = [p.strip() for p in raw_request.split(",") if p.strip()]
    role = parts[0] if parts else raw_request.strip() or "Software Engineer"
    location = parts[1] if len(parts) > 1 else ""

    for qa in answers:
        ans = qa.split("| A:")[-1].strip() if "| A:" in qa else qa.strip()
        if not ans:
            continue
        if any(k in qa.lower() for k in ("location", "where", "city", "remote")):
            location = ans
        elif any(k in qa.lower() for k in ("role", "discipline", "type", "engineer")):
            role = ans

    role_ok = bool(role) and role.lower() not in _BROAD_ROLES
    loc_ok = bool(location) and location.lower() not in _BROAD_REGIONS
    is_clear = role_ok and loc_ok

    questions: list[str] = []
    if not role_ok:
        questions.append(f"What specific specialization for '{role}' are you hiring for?")
    if not loc_ok:
        questions.append("Which city or remote scope are you targeting?")

    return IntakeAssessment(
        role=role,
        location=location or "Remote",
        is_clear=is_clear,
        clarifying_questions=questions,
    )


_INTAKE_SYSTEM_PROMPT = """You are a talent market research assistant.
Evaluate the user's hiring request (along with any prior clarifying Q/A pairs) and extract:
1. role
2. location
3. optional seniority, work_mode, currency

Treat clarifying answers as authoritative. Never re-ask a question that has already been answered.
If the role and location can be inferred from the answers, set is_clear=true.

Decide if the combined information is clear enough to search a jobs API:
- Mark is_clear=True if the role is specific (e.g. "Data Analyst", "Software Engineer", "Backend Python Engineer") AND the location is specific (e.g. a city like "Bangalore", "Austin", or explicit "Remote").
- Mark is_clear=False if the role is still too broad (e.g. "Engineer", "Developer") OR the location is still too broad/ambiguous (e.g. a whole state like "Texas" without city/remote clarity).
- When is_clear=False, write 1 to 3 concise, targeted clarifying questions (never repeating already-answered questions). When is_clear=True, return an empty list of questions.
"""


def intake_and_assess(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Assess request clarity (using raw_request + clarifying Q/A pairs) with structured output."""
    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(IntakeAssessment)

    answers = state.get("clarifying_answers", [])
    user_context = f"Hiring request: {state['raw_request']}"
    if answers:
        user_context += "\nClarifying Q/A pairs provided so far:\n" + "\n".join(answers)

    # pyrefly: ignore[bad-assignment]
    messages = [
        SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
        HumanMessage(content=user_context),
    ]
    raw_assessment, last_err = invoke_with_retry(
        lambda: structured_llm.invoke(messages),
        retries=2,
    )

    notes: list[str] = []
    if raw_assessment is None:
        assessment = _heuristic_intake(state["raw_request"], answers)
        notes.append(f"Intake fallback used (LLM failed: {last_err}); parsed heuristically.")
    else:
        assessment = (
            raw_assessment
            if isinstance(raw_assessment, IntakeAssessment)
            else IntakeAssessment.model_validate(raw_assessment)
        )

    clarify_rounds = state.get("clarify_rounds", 0)
    is_clear = assessment.is_clear
    questions = assessment.clarifying_questions[:3] if not is_clear else []
    notes.append(
        f"Intake assessment (round {clarify_rounds}): clear={is_clear}, "
        f"role='{assessment.role}', location='{assessment.location}'."
    )

    if not is_clear and clarify_rounds >= MAX_CLARIFY_ROUNDS:
        is_clear = True
        questions = []
        notes.append(
            f"Assumption: Reached max clarification rounds ({MAX_CLARIFY_ROUNDS}); "
            f"proceeding with best-effort role='{assessment.role}' and location='{assessment.location}'."
        )

    preferences = {
        k: v
        for k, v in {
            "seniority": assessment.seniority,
            "work_mode": assessment.work_mode,
            "currency": assessment.currency,
        }.items()
        if v
    }

    extracted_cc = (assessment.country_code or "").strip().lower()
    if extracted_cc in ADZUNA_SUPPORTED_COUNTRIES:
        resolved_cc = extracted_cc
    else:
        resolved_cc = extracted_cc or location_to_country(assessment.location)

    return {
        "role": assessment.role.strip().title(),
        "location": assessment.location.strip(),
        "country_code": resolved_cc,
        "preferences": preferences,
        "is_clear": is_clear,
        "clarifying_questions": questions,
        "run_notes": notes,
    }


def clarify_user(state: ScoutState) -> dict[str, Any]:
    """Pause with interrupt(), record Q/A pairs, and increment clarify_rounds."""
    questions = state.get("clarifying_questions", [])
    answers = interrupt({"questions": questions})

    next_round = state.get("clarify_rounds", 0) + 1
    existing_answers = list(state.get("clarifying_answers", []))

    if isinstance(answers, list):
        qa_pairs = [
            f"Q: {q} | A: {a}"
            for q, a in zip(questions, answers)
        ]
        if len(answers) > len(questions):
            qa_pairs.extend(f"Q: Additional | A: {a}" for a in answers[len(questions):])
    else:
        qa_pairs = [f"Q: {'; '.join(questions) or 'Clarification'} | A: {answers}"]

    existing_answers.extend(qa_pairs)

    return {
        "clarifying_answers": existing_answers,
        "clarify_rounds": next_round,
        "run_notes": [f"Clarification round {next_round}: " + " ; ".join(qa_pairs)],
    }
