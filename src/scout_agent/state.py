import operator
from typing import Annotated, Any, Optional, TypedDict

from .schemas import JobPosting, MarketBrief, SearchPlan


class ScoutState(TypedDict, total=False):
    """Typed LangGraph state passed and updated across all nodes."""

    # Original hiring request text from the user (kept intact for auditability).
    raw_request: str
    # Normalized target job title extracted at intake.
    role: str
    # Normalized target location (city, state, or country) for search.
    location: str
    # Optional constraints such as seniority, remote/on-site, and currency.
    preferences: dict[str, Any]

    # Routing flag for Conditional Edge 1: True skips HITL pause, False triggers interrupt().
    is_clear: bool
    # 1-3 targeted clarifying questions surfaced when is_clear is False.
    clarifying_questions: list[str]
    # User's responses collected across clarification rounds via Command(resume=...).
    clarifying_answers: list[str]
    # Number of HITL clarification rounds completed (capped at 2).
    clarify_rounds: int

    # Active search plan (title variants, location, date range, target count).
    search_plan: Optional[SearchPlan]
    # Number of search-broadening retries used (capped at 2 by Conditional Edge 2).
    retry_count: int
    # Deduplicated, normalized job postings gathered from the jobs API.
    postings: list[JobPosting]

    # Per-batch LLM extraction outputs, combined via reducer for >200-posting support.
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]
    # Aggregated deterministic demand, salary, and merged top-10 skills for brief writing.
    aggregated_metrics: dict[str, Any]

    # Final Pydantic-validated market brief (JSON source of truth).
    brief: Optional[MarketBrief]
    # Human-readable Markdown rendered from the validated MarketBrief.
    brief_markdown: str

    # Append-only log of questions, API fallbacks, broadening steps, and assumptions.
    run_notes: Annotated[list[str], operator.add]
