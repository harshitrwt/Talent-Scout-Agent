# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief: open posting volume, normalized compensation bands, top requested skills, and a hiring outlook.

## What It Does
1. **Intake & Ambiguity Check:** Extracts role, location, and optional preferences. If ambiguous, pauses with `interrupt()` to ask 1–3 clarifying questions and loops back to re-assess (capped at 2 rounds).
2. **Search Planning & Tool Calling:** Generates title variants and calls a swappable jobs API (`@tool search_jobs`), deduplicating postings by `(title, company, location)`.
3. **Bounded Broadening:** If fewer than `MIN_POSTINGS` are found, relaxes the search plan and retries up to `MAX_RETRIES = 2` times before continuing with a thin-data note.
4. **Deterministic Aggregation + Batched Skill Extraction:** Computes demand, recency, and salary percentiles in plain Python (`utils/aggregation.py`) and extracts/merges skills in `BATCH_SIZE = 50` batches so 200+ postings stay within context limits.
5. **Structured Brief Output:** Produces a Pydantic-validated `MarketBrief` (saved as JSON and deterministically rendered Markdown in `outputs/`) with code-enforced confidence tags (`High` 30+, `Medium` 10–29, `Low` <10).

## Architecture

```mermaid
flowchart TD
    S([START]) --> IA[intake_and_assess]
    IA -->|is_clear = False| CU["clarify_user (interrupt)"]
    CU -->|Command resume| IA
    IA -->|is_clear = True or cap=2| PS[plan_search]
    PS --> FP[fetch_postings]
    FP -->|"len(postings) < MIN_POSTINGS and retry < 2"| BS[broaden_search]
    BS --> FP
    FP -->|"enough postings or retries = 2"| AB[analyse_batches]
    AB --> WB[write_brief]
    WB --> E([END])
```

## Setup

```powershell
git clone <your-repo-url>
cd scoutagent
pip install -e .
copy .env.example .env
```

Edit `.env` and add your LLM key (`GOOGLE_API_KEY` for Gemini, or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`).

### Environment Variables (`.env.example`)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `google` | `google`, `openai`, or `anthropic` |
| `LLM_MODEL` | `gemini-2.0-flash` | Model name for the selected provider |
| `GOOGLE_API_KEY` | — | Gemini API key (never commit `.env`) |
| `JOBS_PROVIDER` | `jobicy` | `jobicy` (free, no key) or `adzuna` |
| `ADZUNA_APP_ID` | — | Optional Adzuna App ID (used when `JOBS_PROVIDER=adzuna`) |
| `ADZUNA_APP_KEY` | — | Optional Adzuna App Key (used when `JOBS_PROVIDER=adzuna`) |
| `ADZUNA_COUNTRY` | `us` | Adzuna country code (`us`, `gb`, `in`, etc.) |
| `MIN_POSTINGS` | `15` | Minimum postings threshold before broadening |

## Running the CLI, Samples, and Tests

- **Interactive CLI (ambiguous request triggers terminal Q&A):**
  ```powershell
  python -m scout_agent.cli "Engineer"
  ```
- **Clear request (skips pause):**
  ```powershell
  python -m scout_agent.cli "Data Analyst, Remote"
  ```
- **Generate the two sample runs in `samples/`:**
  ```powershell
  python scripts/run_samples.py
  ```
- **Run unit & edge-case tests (all mocked, no API calls):**
  ```powershell
  python -m pytest -v
  ```

## Known Limitations
- **Remote-heavy default data:** Jobicy's free public API focuses on remote roles and has coarse geographic filtering compared to city-level boards.
- **Sparse salary disclosure:** Many public postings omit pay; salary bands only reflect postings that disclose compensation.
- **No FX conversion:** Mixed currencies are not converted; the agent selects the dominant currency, excludes others, and records the assumption in `run_notes`.
- **In-memory checkpointer:** `MemorySaver` keeps thread state in memory for a single process; production deployments should swap in `SqliteSaver` or `PostgresSaver`.
