import html
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ..config import BATCH_SIZE, get_llm
from ..schemas import JobPosting
from ..state import ScoutState
from ..utils.aggregation import (
    compute_demand_metrics,
    compute_salary_metrics,
    merge_skill_batches,
    normalize_skill,
)
from ..utils.llm import invoke_with_retry


class PostingSkills(BaseModel):
    """Skills extracted for a single posting in a batch."""

    index: int = Field(description="1-based index of the posting in this batch.")
    skills: list[str] = Field(
        default_factory=list,
        description="Technical and domain skills requested in this posting.",
    )


class BatchSkills(BaseModel):
    """Structured output for per-posting skill extraction across one batch."""

    postings: list[PostingSkills] = Field(
        default_factory=list,
        description="Per-posting extracted skills for each posting in the batch.",
    )


_SKILLS_SYSTEM_PROMPT = """You are a talent market skill extractor.
Given a numbered batch of job postings, extract the technical and domain skills requested in EACH posting.
Rules:
- Return one entry per posting in `postings`: {index, skills[]}.
- Do NOT compute counts or totals; only list the skill names found in each posting.
- Prefer canonical skill names (e.g. PostgreSQL, JavaScript, Kubernetes, Python, SQL).
- Return only skills genuinely present in each posting.
"""


def _chunk_postings(postings: list[JobPosting], batch_size: int) -> list[list[JobPosting]]:
    """Split postings into fixed-size batches to stay within context limits."""
    return [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]


def _clean_description(raw: str, max_chars: int = 2500) -> str:
    """Strip HTML tags and entities, collapse whitespace, and truncate to max_chars."""
    no_tags = re.sub(r"<[^>]+>", " ", html.unescape(raw))
    collapsed = re.sub(r"\s+", " ", html.unescape(no_tags)).strip()
    return collapsed[:max_chars]


def _format_batch(batch: list[JobPosting]) -> str:
    """Format a batch of postings compactly for the skill-extraction LLM."""
    lines: list[str] = []
    for idx, p in enumerate(batch, start=1):
        desc = _clean_description(p.description, max_chars=2500)
        lines.append(f"[{idx}] {p.title} ({p.company}): {desc}")
    return "\n".join(lines)


def _invoke_batch_skills(model: Any, messages: list[Any]) -> BatchSkills:
    try:
        structured = model.with_structured_output(BatchSkills, method="json_mode")
    except TypeError:
        structured = model.with_structured_output(BatchSkills)
    raw_result = structured.invoke(messages)
    return (
        raw_result
        if isinstance(raw_result, BatchSkills)
        else BatchSkills.model_validate(raw_result)
    )


def analyse_batches(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Run deterministic demand/salary aggregation and batched per-posting skill extraction."""
    postings = state.get("postings", [])
    notes: list[str] = []

    # 1. Deterministic demand & salary metrics (plain Python)
    demand = compute_demand_metrics(postings)
    if demand.get("employer_concentration_warning"):
        notes.append(demand["employer_concentration_warning"])
    salary, salary_notes = compute_salary_metrics(postings)
    notes.extend(salary_notes)

    if not postings:
        notes.append("Analyse skipped skill extraction: 0 postings available.")
        return {
            "batch_analyses": [],
            "aggregated_metrics": {
                "demand": demand,
                "salary": salary,
                "top_skills": [],
            },
            "run_notes": notes,
        }

    # 2. Batched LLM per-posting skill extraction (counts computed in Python)
    model = llm or get_llm(temperature=0.0)
    batches = _chunk_postings(postings, BATCH_SIZE)
    batch_records: list[dict[str, Any]] = []
    batch_skill_maps: list[dict[str, int]] = []

    for batch_idx, batch in enumerate(batches, start=1):
        messages = [
            SystemMessage(content=_SKILLS_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Batch {batch_idx}/{len(batches)} ({len(batch)} postings):\n"
                    f"{_format_batch(batch)}"
                )
            ),
        ]

        parsed, last_err = invoke_with_retry(
            lambda: _invoke_batch_skills(model, messages),
            retries=1,
            backoff=0.0,
        )

        if parsed is None:
            notes.append(
                f"Skipped skill batch {batch_idx}/{len(batches)} after retry failed: {last_err}"
            )
            continue

        # Count each normalized skill at most once per posting index
        per_posting_seen: dict[int, set[str]] = {}
        for entry in parsed.postings:
            if not (1 <= entry.index <= len(batch)):
                continue
            bucket = per_posting_seen.setdefault(entry.index, set())
            for raw_skill in entry.skills:
                canonical = normalize_skill(raw_skill)
                if canonical:
                    bucket.add(canonical)

        skill_map: dict[str, int] = {}
        for skills_set in per_posting_seen.values():
            for skill in skills_set:
                skill_map[skill] = skill_map.get(skill, 0) + 1

        batch_skill_maps.append(skill_map)
        batch_records.append(
            {
                "batch_index": batch_idx,
                "posting_count": len(batch),
                "skills": skill_map,
            }
        )

    top_skills = merge_skill_batches(batch_skill_maps, top_n=10)
    notes.append(
        f"Analysed {len(postings)} postings in {len(batches)} batch(es) "
        f"(succeeded={len(batch_records)}, top_skills={len(top_skills)})."
    )

    return {
        "batch_analyses": batch_records,
        "aggregated_metrics": {
            "demand": demand,
            "salary": salary,
            "top_skills": top_skills,
        },
        "run_notes": notes,
    }
