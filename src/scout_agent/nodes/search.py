from datetime import datetime, timedelta, timezone
import hashlib
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from ..config import MAX_API_CALLS_PER_RUN, MAX_RETRIES, MIN_POSTINGS, get_llm
from ..schemas import JobPosting, SearchPlan
from ..state import ScoutState
from ..tools.jobs_api import (
    ADZUNA_SUPPORTED_COUNTRIES,
    AdzunaProvider,
    JobicyProvider,
    get_jobs_provider,
    get_last_call_meta,
    location_to_country,
    search_jobs,
)
from ..utils.llm import invoke_with_retry


class _SimpleSearchPlan(BaseModel):
    """LLM-friendly schema (no ge/Optional constraints) converted to SearchPlan."""

    title_variants: list[str]
    location: str
    date_range_days: int
    target_count: int
    broadening_note: str


def _to_search_plan(simple: _SimpleSearchPlan) -> SearchPlan:
    return SearchPlan(
        title_variants=[t.strip() for t in simple.title_variants if t.strip()] or ["Engineer"],
        location=simple.location.strip(),
        date_range_days=max(1, int(simple.date_range_days)),
        target_count=max(1, int(simple.target_count)),
        broadening_note=simple.broadening_note.strip() or None,
    )


_SENIORITY_WORDS = ("junior", "mid", "senior", "lead", "staff", "principal", "intern")
_TITLE_STOPWORDS = {"and", "or", "the", "of", "for", "in", "at", "to", "a", "an", "with", "on"}


def _normalize_title_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens from a job title or role string."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _is_title_relevant(posting_title: str, role: str, title_variants: list[str]) -> bool:
    """Keep posting if title matches full role phrase, all core role tokens, or a title variant."""
    norm_tokens = _normalize_title_tokens(posting_title)
    if not norm_tokens:
        return False
    norm_phrase = " ".join(norm_tokens)

    role_tokens = _normalize_title_tokens(role)
    if role_tokens:
        full_role_phrase = " ".join(role_tokens)
        if full_role_phrase in norm_phrase:
            return True
        core_tokens = [
            t for t in role_tokens if t not in _SENIORITY_WORDS and t not in _TITLE_STOPWORDS
        ]
        if core_tokens and all(t in norm_tokens for t in core_tokens):
            return True

    for variant in title_variants:
        v_phrase = " ".join(_normalize_title_tokens(variant))
        if v_phrase and v_phrase in norm_phrase:
            return True

    return False

_ADJACENT_TITLES: dict[str, list[str]] = {
    "devops engineer": ["Site Reliability Engineer", "Platform Engineer"],
    "data analyst": ["Business Analyst", "BI Analyst"],
    "software engineer": ["Backend Engineer", "Full Stack Engineer"],
    "backend engineer": ["Software Engineer", "API Engineer"],
    "frontend engineer": ["UI Engineer", "Full Stack Engineer"],
    "data scientist": ["Machine Learning Engineer", "Applied Scientist"],
    "product manager": ["Technical Product Manager", "Product Owner"],
    "network engineer": ["Systems Engineer", "Infrastructure Engineer"],
}


def _strip_seniority(title: str) -> tuple[str | None, str]:
    """Split an optional leading seniority word from the base role title."""
    parts = title.strip().split()
    if parts and parts[0].lower() in _SENIORITY_WORDS:
        return parts[0], " ".join(parts[1:])
    return None, title.strip()


def _fallback_title_variants(role: str, preferences: dict[str, Any] | None = None) -> list[str]:
    """Generate 2-3 adjacent title variants without adding or stacking unrequested seniority."""
    base_input = role.strip() or "Software Engineer"
    role_seniority, core_role = _strip_seniority(base_input)
    pref_seniority = str((preferences or {}).get("seniority") or "").strip()
    requested_seniority = role_seniority or (
        pref_seniority if pref_seniority.lower() in _SENIORITY_WORDS else None
    )

    candidates = [base_input]
    adjacent = _ADJACENT_TITLES.get(core_role.lower(), [])
    if not adjacent:
        for key, vals in _ADJACENT_TITLES.items():
            if key in core_role.lower():
                adjacent = vals
                break

    if adjacent:
        for adj in adjacent:
            _, adj_core = _strip_seniority(adj)
            if requested_seniority and not any(w in adj.lower() for w in _SENIORITY_WORDS):
                candidates.append(f"{requested_seniority} {adj_core}")
            else:
                candidates.append(adj_core)
    else:
        if requested_seniority and role_seniority is None:
            candidates.append(f"{requested_seniority} {core_role}")
        candidates.append(f"{core_role} Specialist")

    return list(dict.fromkeys(candidates))[:3]

_BROAD_LOCATIONS = {
    "",
    "remote",
    "anywhere",
    "global",
    "worldwide",
    "usa",
    "us",
    "united states",
    "uk",
    "united kingdom",
    "europe",
    "canada",
    "australia",
    "india",
    "germany",
    "france",
    "poland",
    "spain",
    "brazil",
    "mexico",
    "japan",
    "latam",
}


_METRO_EXPANSIONS: dict[str, str] = {
    "noida": "Delhi NCR",
    "gurgaon": "Delhi NCR",
    "gurugram": "Delhi NCR",
    "ghaziabad": "Delhi NCR",
    "faridabad": "Delhi NCR",
    "delhi": "Delhi NCR",
    "new delhi": "Delhi NCR",
    "bangalore": "Karnataka",
    "bengaluru": "Karnataka",
    "mumbai": "Maharashtra",
    "pune": "Maharashtra",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu",
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
    "san francisco": "California",
    "new york": "New York State",
    "london": "Greater London",
}

_COUNTRY_SCOPE_LABELS: dict[str, str] = {
    "in": "India-wide",
    "us": "US-wide",
    "gb": "UK-wide",
    "ca": "Canada-wide",
    "au": "Australia-wide",
    "de": "Germany-wide",
    "fr": "France-wide",
    "pl": "Poland-wide",
    "br": "Brazil-wide",
    "nz": "New Zealand-wide",
    "za": "South Africa-wide",
    "at": "Austria-wide",
}


def _expand_to_metro(location: str) -> str | None:
    """Return metro/state expansion for known cities if different from input."""
    text = location.strip().lower()
    for token in (t.strip() for t in text.split(",")):
        if token in _METRO_EXPANSIONS:
            metro = _METRO_EXPANSIONS[token]
            if metro.lower() != text:
                return metro
    return None


def _broadened_scope_label(country_code: str, provider_is_adzuna: bool) -> str:
    """Derive scope label from actual provider and country code."""
    if provider_is_adzuna:
        return _COUNTRY_SCOPE_LABELS.get(country_code.lower(), "country-wide")
    return "remote/global"


def _is_specific_location(location: str) -> bool:
    """Return True when location targets a specific city or state rather than remote/country."""
    text = location.strip().lower()
    if "remote" in text:
        return False
    return text not in _BROAD_LOCATIONS


def _matches_location(posting: JobPosting, target_location: str) -> bool:
    """Match a city/state target against posting.location or posting.description."""
    tokens = [t.strip().lower() for t in target_location.split(",") if len(t.strip()) >= 2]
    if not tokens:
        return True
    haystack = f"{posting.location} {posting.description}".lower()
    # Require the primary city/state token (first part) to appear in location or description.
    return tokens[0] in haystack


def _within_date_range(posting: JobPosting, date_range_days: int, now: datetime | None = None) -> bool:
    """Return True if posted_at is within date_range_days (or if posted_at is missing)."""
    if not posting.posted_at:
        return True
    raw = posting.posted_at.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return True
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=date_range_days)
    return dt.astimezone(timezone.utc) >= cutoff

_PLAN_SYSTEM_PROMPT = """You are a talent market research planner.
Given the target role, location, optional preferences, and any user clarifications,
draft a concise SearchPlan:
- title_variants: 2 to 4 realistic job title variants employers use for this role.
- location: normalized city, state, country, or "Remote".
- date_range_days: lookback window (default 30).
- target_count: target number of postings to gather (default 50).

If this is a broadening retry (retry_count > 0), widen the search compared to the previous plan:
- Add broader/adjacent title variants,
- Expand city -> metro/state/country or include remote,
- Increase date_range_days (e.g. 30 -> 60 -> 90),
and explain what changed in broadening_note.
"""

_FETCH_SYSTEM_PROMPT = """You are a job-data collection assistant.
You have access to the `search_jobs` tool.
Given a SearchPlan, emit a `search_jobs` tool call for EACH title variant in `title_variants`
using the plan's location and an appropriate `results_per_page` (up to 50) to reach `target_count`.
Do not answer with prose—emit the tool calls directly.
"""


def _dedupe_keys(posting: JobPosting) -> tuple[tuple[str, str, str], tuple[str, str], str | None]:
    """Return (title, company, location), (company, title), and description-prefix hash keys."""
    title = re.sub(r"\s+", " ", posting.title.strip().lower())
    company = re.sub(r"\s+", " ", posting.company.strip().lower())
    location = re.sub(r"\s+", " ", posting.location.strip().lower())
    desc_norm = re.sub(r"\s+", " ", posting.description.strip().lower())[:300]
    desc_hash = hashlib.sha256(desc_norm.encode("utf-8")).hexdigest() if desc_norm else None
    return (title, company, location), (company, title), desc_hash


def _invoke_search_plan(model: Any, messages: list[Any]) -> SearchPlan | None:
    """Invoke structured output with json_mode when supported, falling back to default."""
    try:
        structured = model.with_structured_output(_SimpleSearchPlan, method="json_mode")
    except TypeError:
        structured = model.with_structured_output(_SimpleSearchPlan)

    raw_result = structured.invoke(messages)
    if raw_result is None:
        return None
    if isinstance(raw_result, SearchPlan):
        return raw_result
    if isinstance(raw_result, _SimpleSearchPlan):
        return _to_search_plan(raw_result)
    return _to_search_plan(_SimpleSearchPlan.model_validate(raw_result))


def plan_search(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Draft (or broaden) a structured SearchPlan using the LLM."""
    model = llm or get_llm(temperature=0.0)

    retry_count = state.get("retry_count", 0)
    prev_plan = state.get("search_plan")
    prompt_parts = [
        f"Role: {state.get('role', '')}",
        f"Location: {state.get('location', '')}",
        f"Preferences: {state.get('preferences', {})}",
        f"Clarifications: {state.get('clarifying_answers', [])}",
        f"Retry count: {retry_count}",
    ]
    if prev_plan is not None:
        prompt_parts.append(f"Previous search plan: {prev_plan.model_dump()}")

    role = str(state.get("role") or "Target Role")
    location = str(state.get("location") or "Remote")

    messages = [
        SystemMessage(content=_PLAN_SYSTEM_PROMPT),
        HumanMessage(content="\n".join(prompt_parts)),
    ]
    plan, last_err = invoke_with_retry(lambda: _invoke_search_plan(model, messages), retries=2)

    notes: list[str] = []
    if plan is None:
        plan = SearchPlan(
            title_variants=_fallback_title_variants(role, state.get("preferences")),
            location=location,
            date_range_days=30,
            target_count=50,
        )
        notes.append(
            f"Search plan fallback used (LLM returned None/{last_err}); "
            f"using titles={plan.title_variants}, location='{plan.location}'."
        )
    else:
        plan = SearchPlan(
            title_variants=plan.title_variants[:3],
            location=plan.location,
            date_range_days=plan.date_range_days,
            target_count=plan.target_count,
            broadening_note=plan.broadening_note,
        )
        note = f"Search plan (retry {retry_count}): titles={plan.title_variants}, location='{plan.location}'."
        if retry_count > 0 and plan.broadening_note:
            note += f" Broadening: {plan.broadening_note}"
        notes.append(note)

    return {
        "search_plan": plan,
        "retry_count": retry_count,
        "run_notes": notes,
    }


def fetch_postings(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Bind search_jobs to the LLM, execute emitted tool_calls, and dedupe postings."""
    plan = state.get("search_plan")
    if plan is None:
        return {
            "run_notes": ["fetch_postings skipped: no search_plan in state."],
        }

    model = llm or get_llm(temperature=0.0)
    model_with_tools = model.bind_tools([search_jobs])
    country_code = state.get("country_code") or ""
    fetch_messages = [
        SystemMessage(content=_FETCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Execute searches for this SearchPlan:\n"
                f"title_variants={plan.title_variants}\n"
                f"location={plan.location!r}\n"
                f"country_code={country_code!r}\n"
                f"target_count={plan.target_count}"
            )
        ),
    ]
    response, fetch_err = invoke_with_retry(
        lambda: model_with_tools.invoke(fetch_messages),
        retries=2,
        backoff=0.0,
    )

    existing_postings = list(state.get("postings", []))
    seen_tcl: set[tuple[str, str, str]] = set()
    seen_ct: set[tuple[str, str]] = set()
    seen_desc: set[str] = set()
    for p in existing_postings:
        tcl, ct, dh = _dedupe_keys(p)
        seen_tcl.add(tcl)
        seen_ct.add(ct)
        if dh is not None:
            seen_desc.add(dh)
    merged_postings = list(existing_postings)

    tool_calls = getattr(response, "tool_calls", None) or [] if response is not None else []
    notes: list[str] = []
    added_count = 0
    api_calls_made = state.get("api_calls_made", 0)
    executed_calls = 0

    if not tool_calls:
        reason = f"model call failed ({fetch_err})" if response is None else "model emitted no tool calls"
        notes.append(
            f"fetch_postings fallback: {reason}; calling search_jobs directly for {plan.title_variants}."
        )
        tool_calls = [
            {
                "name": search_jobs.name,
                "args": {
                    "title": variant,
                    "location": plan.location,
                    "results_per_page": min(50, plan.target_count),
                    "country_code": country_code,
                },
            }
            for variant in plan.title_variants
        ]

    for call in tool_calls:
        if call.get("name") != search_jobs.name:
            notes.append(f"Ignored unexpected tool call: {call.get('name')}")
            continue

        args = dict(call.get("args") or {})
        if country_code and not args.get("country_code"):
            args["country_code"] = country_code

        target_provider = get_jobs_provider(
            country_code=str(args.get("country_code") or country_code or "") or None,
            location=str(args.get("location") or plan.location),
        )
        is_metered_adzuna = isinstance(target_provider, AdzunaProvider)

        if is_metered_adzuna and api_calls_made >= MAX_API_CALLS_PER_RUN:
            notes.append(
                f"API budget guard reached ({api_calls_made}/{MAX_API_CALLS_PER_RUN} Adzuna calls); "
                "skipped remaining tool calls."
            )
            break

        result = search_jobs.invoke(args)
        meta = get_last_call_meta()
        executed_calls += 1
        if meta.get("cache_hit"):
            notes.append(f"Cache hit (24h TTL) for {meta.get('provider')} args={args}; 0 API quota used.")
        elif is_metered_adzuna:
            api_calls_made += 1
        if meta.get("predicted_salaries_excluded", 0) > 0:
            notes.append(
                f"Adzuna excluded {meta['predicted_salaries_excluded']} predicted salary(ies) "
                "(salary_is_predicted=1 treated as not disclosed)."
            )
        if meta.get("jobicy_keyword_fallback"):
            notes.append(str(meta["jobicy_keyword_fallback"]))

        if isinstance(result, str):
            notes.append(
                f"Search call ({meta.get('provider')}, status={meta.get('status_code')}) error for args={args}: {result}"
            )
            continue

        parsed_batch = [JobPosting(**item) for item in result]
        raw_count = meta.get("raw_count") or len(parsed_batch)
        after_date = [p for p in parsed_batch if _within_date_range(p, plan.date_range_days)]

        active_provider = get_jobs_provider(
            country_code=country_code or None,
            location=plan.location,
        )
        effective_cc = (country_code or location_to_country(plan.location)).strip().lower()
        if isinstance(active_provider, JobicyProvider) and _is_specific_location(plan.location):
            total_before = len(after_date)
            after_loc = [p for p in after_date if _matches_location(p, plan.location)]
            if effective_cc and effective_cc not in ADZUNA_SUPPORTED_COUNTRIES:
                notes.append(
                    f"City-level search isn't available for '{plan.location}' "
                    f"(country '{effective_cc}' is not supported by Adzuna); "
                    f"using Jobicy with approximate filter ({len(after_loc)} of {total_before} matched)."
                )
            else:
                notes.append(
                    f"Jobicy is remote-focused (Adzuna keys unavailable or overridden); "
                    f"location filtering is approximate: {len(after_loc)} of {total_before} postings matched '{plan.location}'."
                )
            if len(after_date) > 0 and len(after_loc) == 0:
                notes.append(
                    f"Zero Jobicy postings matched specific location '{plan.location}'; "
                    "not silently dropping the location filter."
                )
        else:
            after_loc = after_date

        target_role = str(state.get("role") or (plan.title_variants[0] if plan.title_variants else ""))
        kept_relevant: list[JobPosting] = []
        dropped_titles: list[str] = []
        for posting in after_loc:
            if _is_title_relevant(posting.title, target_role, plan.title_variants):
                kept_relevant.append(posting)
            else:
                dropped_titles.append(posting.title)

        if after_loc:
            examples = ", ".join(repr(t) for t in dropped_titles[:3]) if dropped_titles else "none"
            notes.append(
                f"Relevance filter kept {len(kept_relevant)} of {len(after_loc)} postings "
                f"(examples dropped: {examples})."
            )

        added_this_call = 0
        for posting in kept_relevant:
            tcl, ct, dh = _dedupe_keys(posting)
            if tcl in seen_tcl or ct in seen_ct or (dh is not None and dh in seen_desc):
                continue
            seen_tcl.add(tcl)
            seen_ct.add(ct)
            if dh is not None:
                seen_desc.add(dh)
            merged_postings.append(posting)
            added_count += 1
            added_this_call += 1

        diag = (
            f"Search call ({meta.get('provider')}, status={meta.get('status_code')}, "
            f"raw={raw_count}, after_date={len(after_date)}, "
            f"after_location={len(after_loc)}, after_dedupe={added_this_call})"
        )
        if meta.get("api_message"):
            diag += f" | message={meta['api_message']!r}"
        notes.append(diag)

    notes.append(
        f"Fetched {executed_calls} tool call(s): added {added_count} new unique postings "
        f"(total={len(merged_postings)}; jobs API calls={api_calls_made}/{MAX_API_CALLS_PER_RUN})."
    )

    retry_count = state.get("retry_count", 0)
    if len(merged_postings) < MIN_POSTINGS and (retry_count >= MAX_RETRIES or api_calls_made >= MAX_API_CALLS_PER_RUN):
        reason = "retries exhausted" if retry_count >= MAX_RETRIES else "API budget exhausted"
        notes.append(
            f"Thin data warning: {reason} ({retry_count}/{MAX_RETRIES} retries, "
            f"{api_calls_made}/{MAX_API_CALLS_PER_RUN} API calls) with "
            f"{len(merged_postings)} postings (< MIN_POSTINGS={MIN_POSTINGS}); "
            "proceeding to analysis with available data."
        )

    requested_location = state.get("location", "")
    if _is_specific_location(requested_location):
        requested_matches = sum(1 for p in merged_postings if _matches_location(p, requested_location))
    else:
        requested_matches = len(merged_postings)

    return {
        "postings": merged_postings,
        "requested_location_matches": requested_matches,
        "location_scope": state.get("location_scope", "requested"),
        "api_calls_made": api_calls_made,
        "run_notes": notes,
    }


_BROADEN_SYSTEM_PROMPT = """You are a talent market research planner relaxing a search that returned too few postings.
Given the current SearchPlan and retry number, return a broader SearchPlan:
- Add 1-2 broader or adjacent job title variants (keep existing ones too).
- Relax location: on retry 1 widen city to state/region or drop location to ""; on retry 2 drop location to "" (all locations/remote).
- Widen date_range_days (e.g. 30 -> 60 -> 90).
- Set broadening_note to a concise explanation of what was relaxed.
"""


def broaden_search(state: ScoutState, llm: Any = None) -> dict[str, Any]:
    """Relax the SearchPlan (titles, location, date range) and increment retry_count."""
    next_retry = state.get("retry_count", 0) + 1
    prev_plan = state.get("search_plan") or SearchPlan(
        title_variants=[state.get("role") or "Engineer"],
        location=state.get("location") or "",
    )

    model = llm or get_llm(temperature=0.0)

    messages = [
        SystemMessage(content=_BROADEN_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Current retry: {next_retry} of {MAX_RETRIES}\n"
                f"Role: {state.get('role', '')}\n"
                f"Previous plan: {prev_plan.model_dump()}\n"
                f"Postings found so far: {len(state.get('postings', []))}"
            )
        ),
    ]
    relaxed_plan, _ = invoke_with_retry(lambda: _invoke_search_plan(model, messages), retries=2)

    if relaxed_plan is None:
        relaxed_plan = SearchPlan(
            title_variants=list(
                dict.fromkeys(
                    [
                        *prev_plan.title_variants,
                        *_fallback_title_variants(str(state.get("role") or "Engineer"), state.get("preferences")),
                    ]
                )
            )[:4],
            location="",
            date_range_days=min(90, prev_plan.date_range_days + 30),
            target_count=prev_plan.target_count,
            broadening_note="Fallback broadening: added title variants, dropped location filter, and widened date range.",
        )

    requested_location = str(state.get("location") or prev_plan.location or "")
    metro_target = _expand_to_metro(prev_plan.location)

    # Metro-expansion step before dropping location entirely
    req_low = requested_location.strip().lower()
    is_remote_req = "remote" in req_low or req_low in ("anywhere", "global", "worldwide")
    if is_remote_req:
        location_scope = "requested"
        scope_label = ""
        level_note = "Remote/global request; keeping location_scope='requested'."
    elif next_retry == 1 and metro_target and _is_specific_location(prev_plan.location):
        relaxed_plan = SearchPlan(
            title_variants=relaxed_plan.title_variants,
            location=metro_target,
            date_range_days=relaxed_plan.date_range_days,
            target_count=relaxed_plan.target_count,
            broadening_note=f"Expanded city '{prev_plan.location}' to metro/region '{metro_target}'.",
        )
        location_scope = "broadened_global"
        scope_label = metro_target
        level_note = f"Location broadened (level=metro): '{prev_plan.location}' -> '{metro_target}'."
    else:
        dropped_location = (
            not relaxed_plan.location.strip()
            or (_is_specific_location(requested_location) and not _is_specific_location(relaxed_plan.location))
        )
        location_scope = (
            "broadened_global"
            if dropped_location or state.get("location_scope") == "broadened_global"
            else "requested"
        )
        from ..tools.jobs_api import AdzunaProvider

        prov = get_jobs_provider(country_code=state.get("country_code") or None)
        is_adzuna = isinstance(prov, AdzunaProvider)
        scope_label = (
            _broadened_scope_label(str(state.get("country_code") or "us"), is_adzuna)
            if location_scope == "broadened_global"
            else ""
        )
        level_note = (
            f"Location broadened (level=wide): scope='{scope_label}'."
            if location_scope == "broadened_global"
            else "Location kept at requested level."
        )

    note = (
        f"Broadening search (retry {next_retry}/{MAX_RETRIES}): "
        f"{relaxed_plan.broadening_note or 'relaxed titles/location/date range'} "
        f"-> titles={relaxed_plan.title_variants}, location={relaxed_plan.location!r}, "
        f"date_range_days={relaxed_plan.date_range_days}. {level_note}"
    )

    return {
        "search_plan": relaxed_plan,
        "location_scope": location_scope,
        "broadened_scope_label": scope_label,
        "retry_count": next_retry,
        "run_notes": [note],
    }
