# Talent Market Scout Agent — Architecture & Design Write-Up (Draft)

## 1. Architecture (Graph, State, and Why)
The agent is built as an explicit LangGraph `StateGraph(ScoutState)` with two conditional routing boundaries and deterministic Python separation for all numeric work:
- **Graph topology:** `intake_and_assess` ↔ `clarify_user` (Conditional Edge 1: `route_after_intake`) → `plan_search` → `fetch_postings` ↔ `broaden_search` (Conditional Edge 2: `route_after_fetch`) → `analyse_batches` → `write_brief`.
- **Typed `ScoutState`:** Stores raw input (`raw_request`), normalized search targets (`role`, `location`, `preferences`), HITL state (`is_clear`, `clarifying_questions`, `clarifying_answers`, `clarify_rounds`), search state (`search_plan`, `retry_count`, `postings`), analysis state (`batch_analyses` with `operator.add`, `aggregated_metrics`), and outputs (`brief`, `brief_markdown`, `run_notes` with `operator.add`).
- **Why this split:** LLMs are used strictly where language reasoning helps (ambiguity detection, query planning/tool calling, skill extraction, and executive prose), while deduplication, recency shares, salary annualization, percentiles, confidence tags, and Markdown rendering run in plain Python (`utils/aggregation.py` and `nodes/brief.py`). Every number in the brief traces deterministically back to deduplicated `JobPosting` records.

## 2. Human-in-the-Loop (Pause & Resume)
- **Where it pauses:** When `intake_and_assess` sets `is_clear=False` (e.g., `"Engineer"` without a discipline or location), `route_after_intake` routes to `clarify_user`, which calls `interrupt({"questions": ...})`.
- **How resume works:** `MemorySaver` snapshots `ScoutState` and the pending interrupt task under `thread_id`. When the caller submits `Command(resume=answers)`, LangGraph reloads the checkpoint, `interrupt()` returns `answers`, `clarify_user` increments `clarify_rounds`, and execution loops back to `intake_and_assess` to re-assess `raw_request + clarifying_answers`.
- **Bounded termination:** `clarify_rounds` is capped at `2`. If the user's answers remain vague after 2 rounds, `intake_and_assess` forces `is_clear=True`, logs an assumption in `run_notes`, and proceeds with best-effort values.

## 3. Failure Modes (Honest Assessment)
- **Remote-heavy data (Jobicy):** Using Jobicy as the zero-key default skews results toward remote tech roles and provides coarser location matching for specific cities.
- **Sparse salaries:** Many postings omit `salary_min`/`salary_max`, which can leave compensation bands thin or empty on niche searches.
- **No currency conversion:** Mixed currencies (e.g., USD + EUR + PLN) are not FX-converted; the agent keeps only the dominant currency and notes excluded postings.
- **LLM skill misses / truncation:** `analyse_batches` truncates long descriptions to 1,200 characters per posting to fit 50-posting batches cleanly, so skills buried at the very bottom of a long job ad can occasionally be missed.

## 4. What's Next
- **Parallel batching with `Send`:** Fan out `analyse_batches` across batches in parallel using LangGraph's `Send` API for faster 200+ posting runs.
- **Persistent checkpointer & web UI:** Swap `MemorySaver` for `SqliteSaver`/`PostgresSaver` behind a minimal FastAPI/Streamlit UI that renders `interrupt()` questions interactively.
- **Multi-provider aggregation:** Query both a city-level API (Adzuna/The Muse) and a remote API (Jobicy) in `fetch_postings` for fuller geographic and salary coverage.
