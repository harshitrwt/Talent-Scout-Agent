# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief: open posting volume, normalized compensation bands, top requested skills, and a hiring outlook.

## Contents
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Environment Variables](#environment-variables)
- [Running the Agent & Tests](#running-the-agent--tests)
- [Sample Runs](#sample-runs)
- [Known Limitations](#known-limitations)

---

## How It Works
1. **Intake & Ambiguity Check (`nodes/intake.py`):** Extracts `role`, `location`, `country_code`, and optional preferences. If ambiguous, pauses via `interrupt()`, records `"Q: ... | A: ..."` pairs, and loops back to re-assess (capped at `MAX_CLARIFY_ROUNDS=2`). Falls back to a `"Role, Location"` heuristic if the LLM fails after retries.
2. **Search Planning & Tool Calling (`nodes/search.py`, `tools/jobs_api.py`):** Drafts up to `3` title variants with `json_mode` structured output (plus an adjacent-title fallback) and binds `@tool search_jobs` to the LLM. If the model emits no tool calls, `fetch_postings` calls `search_jobs` directly.
3. **Auto Provider Routing, 24h Cache & Budget Guard:**
   - `JOBS_PROVIDER=auto` routes `"Remote"`/`"Anywhere"` requests to **Jobicy** (free, no key) and specific cities/states/countries to **Adzuna** when `ADZUNA_APP_ID`/`ADZUNA_APP_KEY` are set (otherwise Jobicy with an approximate location post-filter).
   - Maps cities/countries to Adzuna's 12 supported ISO 3166-1 alpha-2 codes (`at`, `au`, `br`, `ca`, `de`, `fr`, `gb`, `in`, `nz`, `pl`, `us`, `za`), derives missing currency from country, and excludes predicted Adzuna salaries (`salary_is_predicted=1`).
   - Caches non-empty responses in `.cache/jobs_api/` for **24 hours** (cache hits consume `0` API budget) and caps live Adzuna calls at `MAX_API_CALLS_PER_RUN=6`.
4. **Filtering, 3-Layer Deduplication & Metro-First Broadening:** Filters by `date_range_days` and title relevance, then deduplicates by `(title, company, location)`, `(company, title)`, and SHA-256 of the first 300 description characters. On `< MIN_POSTINGS`, expands known cities to metro/region first (e.g. `Noida` → `Delhi NCR`, `Bangalore` → `Karnataka`) before widening country/global scope (`MAX_RETRIES=2`).
5. **Deterministic Aggregation & Verified Brief (`utils/aggregation.py`, `nodes/analyse.py`, `nodes/brief.py`):** Computes demand, recency, `0.25x`–`4x` median salary outlier filtering, >40% employer concentration caveats, and annual salary bands in plain Python; extracts per-posting skills in `BATCH_SIZE=100` batches; verifies every number in LLM insights/summaries against computed metrics; enforces confidence tags (`High` 30+, `Medium` 10–29, `Low` <10); and saves JSON + Markdown to `outputs/`.

---

## Architecture

```mermaid
flowchart TD
    S([START]) --> IA[intake_and_assess]
    IA -->|is_clear = False| CU["clarify_user (interrupt)"]
    CU -->|Command resume| IA
    IA -->|is_clear = True or cap = 2| PS[plan_search]
    PS --> FP[fetch_postings]
    FP -->|"len(postings) < MIN_POSTINGS and retry < 2 and budget left"| BS[broaden_search]
    BS --> FP
    FP -->|"enough postings or retries/budget exhausted"| AB[analyse_batches]
    AB --> WB[write_brief]
    WB --> E([END])
```


## Quick Start

**1. Clone the repository**
```bash
git clone https://github.com/harshitrwt/Talent-Scout-Agent.git
cd Talent-Scout-Agent
```

**2. Create a virtual environment (recommended) & install**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```
*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

**3. Configure `.env`**
```powershell
copy .env.example .env
```
Open `.env` and add your LLM key (`GOOGLE_API_KEY` for Gemini, or set `LLM_PROVIDER` to `openai`/`anthropic`).

---

## Environment Variables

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
| `MAX_API_CALLS_PER_RUN` | `6` | Hard cap on live Adzuna API calls per run |

---

## Running the Agent & Tests

- **Interactive CLI (Rich layout: Summary → Hiring Outlook → Key Insights → Recommendations → Run Notes):**
  ```powershell
  python -m scout_agent.cli "Engineer"
  ```
- **Clear request (skips clarification pause):**
  ```powershell
  python -m scout_agent.cli "Data Analyst, Remote"
  ```
- **Plain Markdown output (no Rich formatting):**
  ```powershell
  python -m scout_agent.cli "Data Analyst, Remote" --plain
  ```
- **Regenerate the two sample runs in `samples/`:**
  ```powershell
  python scripts/run_samples.py
  ```
- **Run the full test suite (all mocked, isolated from `.env` and `.cache/`, 0 live API calls):**
  ```powershell
  python -m pytest -v
  ```

---

## Sample Runs
- **Clear request:** [`samples/clear_data_analyst_new_york/`](samples/clear_data_analyst_new_york/) (`brief.json`, `brief.md`, `transcript.md`)
- **Ambiguous request (HITL pause & resume):** [`samples/ambiguous_engineer/`](samples/ambiguous_engineer/) (`brief.json`, `brief.md`, `transcript.md`)

---

## Known Limitations
- **Remote-heavy fallback data:** When Adzuna keys are absent (or for countries outside Adzuna's 12 supported markets), Jobicy returns remote-focused listings with approximate city/state post-filtering.
- **Sparse & predicted salaries:** Public postings often omit pay, and Adzuna `salary_is_predicted=1` estimates are excluded so salary bands reflect only disclosed pay.
- **No FX conversion:** Mixed currencies are not converted; the agent keeps the dominant currency, excludes others, and records the assumption in `run_notes`.
- **In-memory checkpointer:** `MemorySaver` stores thread state in memory for a single process; production deployments should swap in `SqliteSaver` or `PostgresSaver`.
