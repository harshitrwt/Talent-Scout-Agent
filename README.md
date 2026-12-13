# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief: open posting volume, normalized compensation bands, top requested skills, and a hiring outlook.

## What It Does
1. **Intake & Ambiguity Check:** Extracts role, location, `country_code`, and optional preferences. If ambiguous, pauses with `interrupt()`, stores `"Q: ... | A: ..."` pairs, and loops back to re-assess (capped at `2` rounds). Falls back to a deterministic `"Role, Location"` heuristic if the LLM fails after retries.
2. **Search Planning & Tool Calling:** Uses `json_mode` structured output (with adjacent-title fallback) and binds `@tool search_jobs` to the LLM. If the model emits no tool calls or fails, `fetch_postings` calls `search_jobs` directly.
3. **Auto Provider Routing, Country Mapping & 24h Cache:**
   - `JOBS_PROVIDER=auto` routes `"Remote"`/`"Anywhere"` to **Jobicy** (free, no key) and specific cities/states/countries to **Adzuna** when `ADZUNA_APP_ID`/`ADZUNA_APP_KEY` are set (otherwise Jobicy with an approximate location post-filter and honest note).
   - Maps cities/countries to Adzuna's 12 supported ISO 3166-1 alpha-2 codes (`at`, `au`, `br`, `ca`, `de`, `fr`, `gb`, `in`, `nz`, `pl`, `us`, `za`), fills missing currency from country, and excludes predicted Adzuna salaries (`salary_is_predicted=1`).
   - Caches raw normalized responses on disk in `.cache/jobs_api/` for **24 hours** (cache hits consume `0` API budget) and enforces **`MAX_API_CALLS_PER_RUN=4`**.
4. **3-Layer Deduplication & Metro-First Broadening:** Deduplicates by `(title, company, location)`, `(company, title)`, and SHA-256 of the first 300 description characters. On thin results (`< MIN_POSTINGS`), expands known cities to metro/region first (e.g., `Noida` → `Delhi NCR`, `Bangalore` → `Karnataka`) before widening country/global scope, capping retries at `MAX_RETRIES=2`.
5. **Deterministic Aggregation & Verified Briefs:** Computes demand, recency, >40% employer concentration caveats, and annual salary stats in plain Python (`utils/aggregation.py`), extracts skills in `BATCH_SIZE=50` batches, verifies every number in LLM insights against computed metrics, enforces confidence tags (`High` 30+, `Medium` 10–29, `Low` <10), and saves JSON + Markdown to `outputs/`.

## Architecture

```mermaid
flowchart TD
    S([START]) --> IA[intake_and_assess]
    IA -->|is_clear = False| CU["clarify_user (interrupt)"]
    CU -->|Command resume| IA
    IA -->|is_clear = True or cap=2| PS[plan_search]
    PS --> FP[fetch_postings]
    FP -->|"len(postings) < MIN_POSTINGS and retry < 2 and budget left"| BS[broaden_search]
    BS --> FP
    FP -->|"enough postings or retries/budget exhausted"| AB[analyse_batches]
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
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model name for the selected provider |
| `GOOGLE_API_KEY` | — | Gemini API key (never commit `.env`) |
| `JOBS_PROVIDER` | `auto` | `auto`, `jobicy`, or `adzuna` |
| `ADZUNA_APP_ID` | — | Optional Adzuna App ID |
| `ADZUNA_APP_KEY` | — | Optional Adzuna App Key |
| `ADZUNA_COUNTRY` | `us` | Fallback Adzuna country code |
| `MIN_POSTINGS` | `15` | Minimum postings threshold before broadening |
| `MAX_API_CALLS_PER_RUN` | `4` | Hard cap on live jobs API calls per run |

## Running the CLI, Samples, and Tests

- **Rich CLI (default: Summary, Hiring Outlook panel, Key Insights table, Recommendations, dim Run Notes):**
  ```powershell
  python -m scout_agent.cli "Engineer"
  ```
- **Plain Markdown CLI:**
  ```powershell
  python -m scout_agent.cli "Data Analyst, Remote" --plain
  ```
- **Generate the two sample runs in `samples/`:**
  ```powershell
  python scripts/run_samples.py
  ```
- **Run unit & edge-case tests (isolated from `.env` and `.cache/`, 0 live API calls):**
  ```powershell
  python -m pytest -v
  ```

## Known Limitations
- **Remote-heavy fallback data:** When Adzuna keys are absent (or overridden to Jobicy), Jobicy returns remote-focused listings with approximate city/state post-filtering.
- **Sparse & predicted salaries:** Public postings often omit pay, and Adzuna `salary_is_predicted=1` estimates are excluded so salary bands reflect only disclosed pay.
- **No FX conversion:** Mixed currencies are not converted; the agent keeps the dominant currency, excludes others, and records the assumption in `run_notes`.
- **In-memory checkpointer:** `MemorySaver` keeps thread state in memory for a single process; production deployments should swap in `SqliteSaver` or `PostgresSaver`.
