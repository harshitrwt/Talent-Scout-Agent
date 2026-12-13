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


class SkillCount(BaseModel):
    """A normalized skill and how many postings in the batch mention it."""

    skill: str = Field(description="Canonical skill name (e.g. PostgreSQL, JavaScript, Kubernetes).")
    posting_count: int = Field(ge=1, description="Number of postings in this batch mentioning the skill.")


class BatchSkills(BaseModel):
    """Structured output for skill extraction across one batch of postings."""

    skills: list[SkillCount] = Field(
        default_factory=list,
        description="Distinct skills requested in the batch, each counted at most once per posting.",
    )


_SKILLS_SYSTEM_PROMPT = """You are a talent market skill extractor.
Given a batch of job postings, extract the technical and domain skills employers request.
Rules:
- Count each skill AT MOST ONCE per posting (so posting_count <= number of postings in this batch).
- Merge spelling variants into one canonical name (e.g. Postgres/PostgreSQL -> PostgreSQL, JS/JavaScript -> JavaScript, k8s/Kubernetes -> Kubernetes).
- Return only skills genuinely present in the postings.
"""


def _chunk_postings(postings: list[JobPosting], batch_size: int) -> list[list[JobPosting]]:
    """Split postings into fixed-size batches to stay within context limits."""
    return [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]


def _format_batch(batch: list[JobPosting]) -> str:
    """Format a batch of postings compactly for the skill-extraction LLM."""
    lines: list[str] = []
    for idx, p in enumerate(batch, start=1):
        desc = p.description[:1200].replace("\n", " ").strip()
        lines.append(f"[{idx}] {p.title} ({p.company}): {desc}")
    return "\n".join(lines)


def analyse_batches(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Run deterministic demand/salary aggregation and batched LLM skill extraction."""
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

    # 2. Batched LLM skill extraction (with 1 retry on malformed output, then skip)
    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(BatchSkills)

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

        def _call_batch() -> BatchSkills:
            raw_result = structured_llm.invoke(messages)
            return (
                raw_result
                if isinstance(raw_result, BatchSkills)
                else BatchSkills.model_validate(raw_result)
            )

        parsed, last_err = invoke_with_retry(_call_batch, retries=1, backoff=0.0)

        if parsed is None:
            notes.append(
                f"Skipped skill batch {batch_idx}/{len(batches)} after retry failed: {last_err}"
            )
            continue

        skill_map: dict[str, int] = {}
        for item in parsed.skills:
            canonical = normalize_skill(item.skill)
            if not canonical:
                continue
            # Guard: a skill cannot appear in more postings than exist in the batch.
            capped_count = min(item.posting_count, len(batch))
            skill_map[canonical] = skill_map.get(canonical, 0) + capped_count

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
