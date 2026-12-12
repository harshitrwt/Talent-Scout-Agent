from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from ..config import MAX_CLARIFY_ROUNDS, get_llm
from ..state import ScoutState


class IntakeAssessment(BaseModel):
    """Structured output for evaluating whether a hiring request is clear."""

    role: str = Field(description="Extracted or best-effort job role from the request.")
    location: str = Field(description="Extracted or best-effort location from the request.")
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


_INTAKE_SYSTEM_PROMPT = """You are a talent market research assistant.
Evaluate the user's hiring request (along with any prior clarifying answers) and extract:
1. role
2. location
3. optional seniority, work_mode, currency

Decide if the combined information is clear enough to search a jobs API:
- Mark is_clear=True if the role is specific (e.g. "Data Analyst", "Backend Python Engineer") AND the location is specific (e.g. a city like "Bangalore", "Austin", or explicit "Remote").
- Mark is_clear=False if the role is still too broad (e.g. "Engineer", "Developer") OR the location is still too broad/ambiguous (e.g. a whole state like "Texas" without city/remote clarity).
- When is_clear=False, write 1 to 3 concise, targeted clarifying questions. When is_clear=True, return an empty list of questions.
"""


def intake_and_assess(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Assess request clarity (using raw_request + clarifying_answers) with structured output."""
    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(IntakeAssessment)

    answers = state.get("clarifying_answers", [])
    user_context = f"Hiring request: {state['raw_request']}"
    if answers:
        user_context += f"\nClarifying answers provided so far: {'; '.join(answers)}"

    # pyrefly: ignore[bad-assignment]
    assessment: IntakeAssessment = structured_llm.invoke(
        [
            SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=user_context),
        ]
    )

    clarify_rounds = state.get("clarify_rounds", 0)
    is_clear = assessment.is_clear
    questions = assessment.clarifying_questions[:3] if not is_clear else []
    notes = [
        f"Intake assessment (round {clarify_rounds}): clear={is_clear}, "
        f"role='{assessment.role}', location='{assessment.location}'."
    ]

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

    return {
        "role": assessment.role,
        "location": assessment.location,
        "preferences": preferences,
        "is_clear": is_clear,
        "clarifying_questions": questions,
        "run_notes": notes,
    }


def clarify_user(state: ScoutState) -> dict[str, Any]:
    """Pause with interrupt(), record user answers, and increment clarify_rounds."""
    questions = state.get("clarifying_questions", [])
    answers = interrupt({"questions": questions})

    next_round = state.get("clarify_rounds", 0) + 1
    formatted = answers if isinstance(answers, str) else "; ".join(str(a) for a in answers)
    existing_answers = list(state.get("clarifying_answers", []))
    existing_answers.append(f"Round {next_round}: {formatted}")

    return {
        "clarifying_answers": existing_answers,
        "clarify_rounds": next_round,
        "run_notes": [f"Clarification round {next_round} asked: {questions} | Answered: {formatted}"],
    }
