# Talent Market Scout: Write-up

## What it does
You give the agent a hiring request like "Data Analyst, New York". It asks for anything it needs, fetches real job postings, and writes a short market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role is to hire. The brief comes out as JSON and Markdown, and every number in it is meant to trace back to real postings.

## Architecture
The agent is a LangGraph `StateGraph` with a typed state (`ScoutState`). Every node reads from the same state and returns only the fields it changes.

The main state fields:
- **Request:** `raw_request`, `role`, `location`, `preferences`
- **Clarification:** `is_clear`, `clarifying_questions`, `clarifying_answers`, `clarify_rounds`
- **Search:** `search_plan`, `retry_count`, `postings`
- **Analysis and output:** `batch_analyses`, `aggregated_metrics`, `brief`, `brief_markdown`
- **Audit trail:** `run_notes`. This and `batch_analyses` use `operator.add`, so each node appends instead of overwriting.
- A few bookkeeping fields for country code, location scope and the API call count.

The graph runs: `intake_and_assess` → (`clarify_user` if the request is vague, and back to intake) → `plan_search` → `fetch_postings` → (`broaden_search` if there are too few postings, and back to fetch) → `analyse_batches` → `write_brief`.

There are two routing decisions, both written as conditional edges:
1. **Is the request clear?** If not, pause and ask.
2. **Are there enough postings?** If fewer than 15 and retries remain, broaden the search. After 2 retries it continues with what it has and says so in the brief.

The jobs API is a LangChain `@tool` (`search_jobs`) bound to the model with `bind_tools`, so the model decides which title variants to search. Behind the tool is a swappable provider interface: **Adzuna** for city, state and country searches, and **Jobicy** for remote roles (it is free and needs no key as much as i got to know about it). Routing is automatic, and countries Adzuna doesn't support fall back to Jobicy with a note in the brief.

## Who does what: LLM vs Python
I split the work.
- **The LLM** judges whether a request is vague, plans title variants, decides the tool calls, extracts skills per posting, and writes the summary.
- **Python** does everything numeric: dedupe (company + title, and a description hash), relevance filtering by job title, date and location filtering, converting hourly or monthly pay to annual, median and 25th to 75th percentile, dropping salary outliers, pay disclosure rate, recency shares, skill counts (once per posting, spelling variants merged), confidence tags and the Markdown renderer.

The brief is a Pydantic model produced with structured output. Afterwards, code enforces it, confidence comes from each insight's own posting count (30+ High, 10-29 Medium, under 10 Low), the salary band is built from computed numbers, top skills come from the computed counts, and the hiring outlook reason is generated from fixed rules. If the LLM writes a number that isn't in the metrics, that insight is replaced with a templated one. With zero postings, the brief is built without calling the LLM at all.

## Human-in-the-loop
When intake decides the request is ambiguous (for example "Engineer"), `clarify_user` calls `interrupt()` with 1 to 3 questions. The `MemorySaver` checkpointer saves the state under a `thread_id`. The CLI collects answers and calls the graph again with `Command(resume=answers)` on the same thread, so the graph continues exactly where it stopped. The answers are stored as question and answer pairs and sent back through intake, which re-checks the request. After 2 rounds it stops asking, proceeds with best-effort values and records an assumption, so it can never loop forever.

## Handling messy data and failures
- **API errors:** the jobs tool returns a clear error message instead of raising (timeouts, rate limits, bad responses), and the run continues. Empty or failed responses are never cached.
- **Too few postings:** the search is broadened in steps (more titles, a wider date range, city to region, then no location). The brief labels this as broadened, and the summary says how many postings actually matched the requested place.
- **Salaries:** mixed hourly, monthly and annual values are converted to annual. Only the dominant currency is used, with no conversion. Obvious outliers are dropped. Adzuna's estimated salaries are treated as not disclosed.
- **LLM problems:** structured-output calls are retried with backoff (the free Gemini tier hits rate limits), and there are deterministic fallbacks for planning, tool calls and the final brief.
- **Budget:** Adzuna calls are capped per run and API responses are cached for 24 hours, so testing doesn't burn the free quota.

## Failure modes (what it gets wrong)
- Jobicy only lists remote jobs, so city-level searches in countries Adzuna doesn't cover return little local data. The brief says so, but it is a real limit.
- Both APIs match keywords loosely. The title relevance filter removes most unrelated postings, but some irrelevant ones still slip through, and a few relevant ones with unusual titles get dropped.
- Location matching is approximate string matching.
- No currency conversion, so a mixed-currency market is analysed in one currency only.
- Thin data is labelled "Hard to fill", which can confuse "few postings found" with "scarce talent". The reason sentence says this, but the label can't.
- The hiring outlook rules use only posting volume, recency and pay disclosure. There is no talent-supply data, so it is a heuristic.
- Confidence is counted per claim, so in small samples most insights are tagged Low. That is deliberate but can look pessimistic.
- Skill extraction depends on the LLM and on truncated descriptions, so niche skills can be missed.
- A live run is capped by the call budget, so the 200+ postings batching path was tested with mocked data, not live.

## Testing
I wrote tests with a mocked LLM and mocked APIs, so they use no quota. They cover both routing decisions, the clarification loop and its 2-round cap, salary normalisation, skill merging, confidence boundaries, batching 250 postings, the retry and fallback paths, API timeouts and rate limits, caching, and four end-to-end scenarios (a normal market, a remote request, a niche role and zero postings).

## What's next
- A second pause where the user approves or edits the search plan before fetching.
- Parallel batch analysis with LangGraph's `Send` API.
- A persistent checkpointer (SQLite) and a small web UI for the pause.
- Currency conversion and more job sources, so one search covers cities and remote roles together.
- Remembering user preferences such as currency across runs with a LangGraph Store.

## How I built it
I used an AI coding assistant to write much of the code. I directed it step by step, reviewed the output against the assessment, ran it on real requests, and used the results to fix problems (wrong locations, duplicate employers, irrelevant titles, invented numbers).