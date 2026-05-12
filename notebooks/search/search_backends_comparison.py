# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # Search backends comparison
#
# Side-by-side evaluation of three web-search options for the planner's
# evidence-gathering step. For each query we record:
#
# - **latency** (wall-clock seconds)
# - **number of URLs** returned / cited
# - **top URLs** with titles
# - **answer text** (for LLM-synthesised backends) or **snippets** (for raw SERP)
#
# ## Backends compared
#
# | # | Backend                  | What it is                                                                                            |
# |---|--------------------------|-------------------------------------------------------------------------------------------------------|
# | 1 | **Current implementation** | `FirecrawlSearch` — Firecrawl `/v2/search` (`VENTURESCOPE_PLANNER_SEARCH_BACKEND=firecrawl`). One call returns SERP + LLM-ready markdown for each hit. The planner sees clean per-page content and runs an observer LLM separately to extract the number. |
# | 2 | **OpenAI web_search**    | `client.responses.create(model=..., tools=[{"type":"web_search"}])` — model decides when to search, returns synthesised answer + URL citations.                                            |
# | 3 | **Google ADK google_search** | `Agent(model="gemini-...", tools=[google_search])` run via `InMemoryRunner` — Gemini's grounded search tool exposed through ADK. Fallback: direct `google.genai` grounding tool (same backend, fewer deps). |
#
# ## Five characteristic queries
#
# Picked to mirror what the planner actually issues: factual numeric facts
# scoped by **location + currency + recency** (per `planner/prompts.py` rules).

# %%
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# %%
project_root = next(
    base for base in [Path.cwd(), *Path.cwd().parents]
    if (base / "src/venturescope").exists()
)
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

load_dotenv(project_root / ".env")

print(f"project root: {project_root}")
print(f"OPENAI_API_KEY:    {'set' if os.getenv('OPENAI_API_KEY') else 'MISSING'}")
print(f"FIRECRAWL_API_KEY: {'set' if os.getenv('FIRECRAWL_API_KEY') else 'MISSING'}")
print(f"GOOGLE_API_KEY:    {'set' if os.getenv('GOOGLE_API_KEY') else 'MISSING'}")

# %% [markdown]
# ## Queries
#
# Each row encodes the three things the planner cares about:
# *what is being asked*, *where*, *which currency / unit*.

# %%
QUERIES: list[dict[str, str]] = [
    {
        "id": "serbia_corp_tax",
        "field": "tax_rate.corporate_income",
        "query": "Serbia corporate income tax rate 2025 percent",
        "location": "Serbia",
    },
    {
        "id": "serbia_backend_salary",
        "field": "opex_salaries_monthly",
        "query": "average backend developer monthly salary Serbia 2025 EUR net",
        "location": "Serbia",
    },
    {
        "id": "trainer_salary",
        "field": "opex_salaries_monthly",
        "query": "average personal trainer monthly salary United States 2025 USD",
        "location": "United States",
    },
    {
        "id": "novi_sad_commercial_rent",
        "field": "opex_rent_monthly",
        "query": "commercial real estate rent per square meter Novi Sad Serbia 2025 EUR",
        "location": "Serbia",
    },
    {
        "id": "saas_churn",
        "field": "customer_dynamics.monthly_churn_rate",
        "query": "B2C SaaS subscription monthly churn rate benchmark 2025",
        "location": "United States",
    },
]

for q in QUERIES:
    print(f"[{q['id']:18}] {q['field']:42} | {q['query']}")

# %% [markdown]
# ## Common result shape
#
# Every backend produces a `BackendResult` so the comparison stays apples-to-apples.

# %%
@dataclass
class BackendResult:
    backend: str
    query_id: str
    latency_s: float
    urls: list[str] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)
    answer: str | None = None
    raw_snippets: list[str] = field(default_factory=list)
    error: str | None = None

    def top_url(self) -> str:
        return self.urls[0] if self.urls else ""

    def answer_preview(self, n: int = 240) -> str:
        if self.error:
            return f"[error] {self.error}"
        if self.answer:
            text = " ".join(self.answer.split())
            return text[:n] + ("…" if len(text) > n else "")
        if self.raw_snippets:
            text = " ".join(self.raw_snippets[0].split())
            return text[:n] + ("…" if len(text) > n else "")
        return ""


# %% [markdown]
# ## Backend 1 — current implementation (`FirecrawlSearch`)
#
# This is what `planner/agent.py::_build_search` instantiates when
# `VENTURESCOPE_PLANNER_SEARCH_BACKEND=firecrawl` (the production setting).
# Firecrawl's `/v2/search` returns SERP results **plus** LLM-ready markdown
# for every hit in a single call — replacing the older
# `LightpandaSearch(serp=...)` + per-hit lightpanda render pipeline.
#
# The **planner does not synthesise an answer here** — it just produces
# structured `SearchHit` records (URL + title + page markdown) that the
# observer LLM later reads in `prompts.py::observer_prompt`. For a fair
# comparison we surface the per-hit markdown as `raw_snippets` and leave
# `answer=None`.
#
# Requires `FIRECRAWL_API_KEY` (free tier: 1000 credits/month).

# %%
def run_current_impl(query: str, location: str | None) -> BackendResult:
    from venturescope.planner.search import FirecrawlSearch

    engine = FirecrawlSearch()
    t0 = time.perf_counter()
    result = engine.search(query, location=location)
    dt = time.perf_counter() - t0
    return BackendResult(
        backend="current(firecrawl)",
        query_id="",
        latency_s=dt,
        urls=[h.url for h in result.hits],
        titles=[h.title for h in result.hits],
        answer=None,
        raw_snippets=[h.content[:400] for h in result.hits],
    )


# %% [markdown]
# ## Backend 2 — OpenAI Responses API `web_search` tool
#
# The model decides when to fire the search, then writes a synthesised
# answer with inline `url_citation` annotations. We extract:
#
# - `output_text` → `answer`
# - `annotations` of type `url_citation` → in-text inline citations
# - `web_search_call.action.sources` → **all** URLs the tool consulted
#   (requires `include=["web_search_call.action.sources"]`)
#
# **Speed knobs** (the first run was 56–122 s with default `gpt-5` + `medium`):
# - `model="gpt-5-mini"` — mini variant, ~2–3× faster than full reasoning model.
# - `search_context_size="low"` — minimum context fed back to the model.
# - `reasoning={"effort": "low"}` — least reasoning depth that still works
#   with `web_search` (note: `minimal` is **not supported** with web_search
#   on `gpt-5`; on `gpt-5.5` it is).
# - `max_output_tokens=400` — cap synthesis length.
#
# Doc: https://developers.openai.com/api/docs/guides/tools-web-search

# %%
OPENAI_WEBSEARCH_MODEL = "gpt-5-mini"
OPENAI_SEARCH_CONTEXT = "low"
OPENAI_REASONING_EFFORT = "low"
OPENAI_MAX_OUTPUT_TOKENS = 400


def run_openai_websearch(query: str, location: str | None) -> BackendResult:
    from openai import OpenAI

    client = OpenAI()
    prompt = (
        f"Find up-to-date factual information for: {query}. "
        f"Quote a single representative number with units and cite the sources."
    )
    t0 = time.perf_counter()
    response = client.responses.create(
        model=OPENAI_WEBSEARCH_MODEL,
        tools=[{"type": "web_search", "search_context_size": OPENAI_SEARCH_CONTEXT}],
        input=prompt,
        reasoning={"effort": OPENAI_REASONING_EFFORT},
        include=["web_search_call.action.sources"],
        max_output_tokens=OPENAI_MAX_OUTPUT_TOKENS,
    )
    dt = time.perf_counter() - t0

    answer = response.output_text or ""
    urls: list[str] = []
    titles: list[str] = []

    # 1. Inline citations from message annotations.
    for item in response.output:
        if getattr(item, "type", None) != "message":
            continue
        for content in getattr(item, "content", []):
            for ann in getattr(content, "annotations", []) or []:
                if getattr(ann, "type", None) == "url_citation":
                    u = getattr(ann, "url", None)
                    if u and u not in urls:
                        urls.append(u)
                        titles.append(getattr(ann, "title", "") or "")

    # 2. All consulted sources from web_search_call.action.sources
    #    (the inline citations are a subset of these).
    for item in response.output:
        if getattr(item, "type", None) != "web_search_call":
            continue
        action = getattr(item, "action", None)
        sources = getattr(action, "sources", None) if action else None
        for src in sources or []:
            u = src.get("url") if isinstance(src, dict) else getattr(src, "url", None)
            t = src.get("title", "") if isinstance(src, dict) else getattr(src, "title", "")
            if u and u not in urls:
                urls.append(u)
                titles.append(t or "")

    return BackendResult(
        backend="openai_websearch",
        query_id="",
        latency_s=dt,
        urls=urls,
        titles=titles,
        answer=answer,
    )


# %% [markdown]
# ## Backend 3 — Google ADK `google_search`
#
# Primary path: `google.adk.agents.Agent(tools=[google_search])` driven by
# `InMemoryRunner`. ADK is not in `pyproject.toml`, so install on demand:
#
# ```bash
# poetry run pip install google-adk
# ```
#
# **Fallback path** (used if `google.adk` is not importable): direct
# `google.genai` SDK with the `google_search` grounding tool. ADK's
# `google_search` is a thin wrapper over this same Gemini grounding
# capability — the response shape (`grounding_metadata.grounding_chunks`)
# is identical.

# %%
def run_google_adk(query: str, location: str | None) -> BackendResult:
    prompt = (
        f"Find up-to-date factual information for: {query}. "
        f"Quote a single representative number with units and cite the sources."
    )

    # ---- Primary: google-adk ----
    try:
        import asyncio

        from google.adk.agents import Agent  # type: ignore[import-not-found]
        from google.adk.runners import InMemoryRunner  # type: ignore[import-not-found]
        from google.adk.tools import google_search  # type: ignore[import-not-found]
        from google.genai import types as genai_types  # type: ignore[import-not-found]

        agent = Agent(
            name="search_agent",
            model="gemini-2.5-flash",
            instruction="Use Google Search to answer with cited sources.",
            tools=[google_search],
        )
        runner = InMemoryRunner(agent=agent, app_name="venturescope_compare")

        async def _run() -> tuple[str, list[str], list[str]]:
            session = await runner.session_service.create_session(
                app_name="venturescope_compare", user_id="nb"
            )
            answer_parts: list[str] = []
            urls: list[str] = []
            titles: list[str] = []
            content = genai_types.Content(
                role="user", parts=[genai_types.Part(text=prompt)]
            )
            async for event in runner.run_async(
                user_id="nb", session_id=session.id, new_message=content
            ):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if getattr(part, "text", None):
                            answer_parts.append(part.text)
                gm = getattr(event, "grounding_metadata", None)
                chunks = getattr(gm, "grounding_chunks", None) if gm else None
                for chunk in chunks or []:
                    web = getattr(chunk, "web", None)
                    if web and web.uri and web.uri not in urls:
                        urls.append(web.uri)
                        titles.append(getattr(web, "title", "") or "")
            return "".join(answer_parts), urls, titles

        t0 = time.perf_counter()
        answer, urls, titles = asyncio.run(_run())
        dt = time.perf_counter() - t0
        return BackendResult(
            backend="google_adk",
            query_id="",
            latency_s=dt,
            urls=urls,
            titles=titles,
            answer=answer,
        )
    except ImportError:
        # `google` exists as a namespace pkg from some other google-* dep,
        # but `google.adk` is missing → ImportError (not ModuleNotFoundError).
        pass  # fall through to google-genai

    # ---- Fallback: google-genai with grounding tool ----
    try:
        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]
    except ImportError:
        return BackendResult(
            backend="google_adk(fallback=genai)",
            query_id="",
            latency_s=0.0,
            error="Neither `google-adk` nor `google-genai` is installed. "
                  "Run: poetry run pip install google-genai  "
                  "(or: poetry run pip install google-adk)",
        )

    client = genai.Client()
    grounding_tool = types.Tool(google_search=types.GoogleSearch())
    config = types.GenerateContentConfig(tools=[grounding_tool])

    t0 = time.perf_counter()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=config,
    )
    dt = time.perf_counter() - t0

    answer = response.text or ""
    urls: list[str] = []
    titles: list[str] = []
    for cand in response.candidates or []:
        gm = getattr(cand, "grounding_metadata", None)
        if not gm:
            continue
        for chunk in getattr(gm, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            if web and web.uri and web.uri not in urls:
                urls.append(web.uri)
                titles.append(getattr(web, "title", "") or "")
    return BackendResult(
        backend="google_adk(fallback=genai)",
        query_id="",
        latency_s=dt,
        urls=urls,
        titles=titles,
        answer=answer,
    )


# %% [markdown]
# ## Run all backends against all queries
#
# Each backend may fail independently (missing key, network, install).
# Errors are recorded but do not stop the loop.

# %%
def run_all() -> list[BackendResult]:
    backends = [
        ("current", run_current_impl),
        ("openai_websearch", run_openai_websearch),
        ("google_adk", run_google_adk),
    ]
    results: list[BackendResult] = []
    for q in QUERIES:
        for name, fn in backends:
            print(f"  [{q['id']:18}] {name} ...", end=" ", flush=True)
            try:
                r = fn(q["query"], q["location"])
                r.query_id = q["id"]
                if not r.backend:
                    r.backend = name
                print(f"OK  {r.latency_s:5.1f}s  {len(r.urls):2d} urls")
            except Exception as exc:
                r = BackendResult(
                    backend=name,
                    query_id=q["id"],
                    latency_s=0.0,
                    error=f"{type(exc).__name__}: {exc}",
                )
                print(f"FAIL  {type(exc).__name__}: {exc}")
            results.append(r)
    return results


results = run_all()
print(f"\nTotal results: {len(results)}")

# %% [markdown]
# ## Summary table
#
# One row per (query, backend). `answer_preview` shows synthesised text for
# OpenAI / ADK, or the top snippet for the current SERP-based backend.

# %%
import pandas as pd

rows = []
for r in results:
    rows.append({
        "query_id": r.query_id,
        "backend": r.backend,
        "latency_s": round(r.latency_s, 2),
        "n_urls": len(r.urls),
        "top_url": r.top_url()[:80],
        "answer_preview": r.answer_preview(180),
    })
df = pd.DataFrame(rows)
df

# %% [markdown]
# ## Latency comparison (per query × backend)

# %%
import altair as alt

latency_chart = (
    alt.Chart(df)
    .mark_bar()
    .encode(
        x=alt.X("backend:N", title=None),
        y=alt.Y("latency_s:Q", title="Latency (s)"),
        color=alt.Color("backend:N", legend=None),
        column=alt.Column("query_id:N", title="query"),
        tooltip=["backend", "latency_s", "n_urls"],
    )
    .properties(width=110, height=180)
)
latency_chart

# %% [markdown]
# ## URLs returned (per query × backend)

# %%
urls_chart = (
    alt.Chart(df)
    .mark_bar()
    .encode(
        x=alt.X("backend:N", title=None),
        y=alt.Y("n_urls:Q", title="# URLs"),
        color=alt.Color("backend:N", legend=None),
        column=alt.Column("query_id:N", title="query"),
        tooltip=["backend", "n_urls", "latency_s"],
    )
    .properties(width=110, height=180)
)
urls_chart

# %% [markdown]
# ## Side-by-side per query
#
# For every query, the answer / snippets and citation URLs from each
# backend, rendered as markdown so you can read them directly.

# %%
from IPython.display import Markdown, display


def _render_query(query_id: str) -> None:
    q = next(q for q in QUERIES if q["id"] == query_id)
    md = [f"### `{query_id}`  —  {q['field']}", "", f"> {q['query']}", ""]
    for r in [x for x in results if x.query_id == query_id]:
        md.append(f"#### {r.backend} — {r.latency_s:.1f}s, {len(r.urls)} urls")
        if r.error:
            md.append(f"**ERROR:** `{r.error}`")
            md.append("")
            continue
        if r.answer:
            md.append("**Answer:**")
            md.append("")
            md.append(r.answer.strip())
            md.append("")
        if r.raw_snippets and not r.answer:
            md.append("**Top snippets:**")
            md.append("")
            for i, sn in enumerate(r.raw_snippets[:3], 1):
                md.append(f"{i}. {sn.strip()[:400]}")
            md.append("")
        if r.urls:
            md.append("**Sources:**")
            for url, title in zip(r.urls[:6], r.titles[:6]):
                label = title or url
                md.append(f"- [{label}]({url})")
            md.append("")
    display(Markdown("\n".join(md)))


for q in QUERIES:
    _render_query(q["id"])

# %% [markdown]
# ## What to look at
#
# - **Latency** — the current backend pays for SERP + N page renders;
#   OpenAI / ADK pay for SERP + LLM synthesis. Per-query difference shows
#   where the time goes.
# - **URL coverage** — does the backend bring back the same kinds of
#   sources (industry reports, vendor pages, government statistics)?
# - **Answer quality** — for the LLM-synthesised backends, does the answer
#   give a single number with units, or hedge? The planner's observer LLM
#   needs concrete numbers, so a hedging answer is often *worse* than raw
#   snippets containing the number verbatim.
# - **Citation discipline** — are the citation URLs the same as the
#   sources actually used in the answer?
#
# ## Caveats
#
# - The current backend's `content` is the raw page markdown; the answer
#   is produced *later* by the planner's observer LLM (`prompts.py::observer_prompt`).
#   For an end-to-end comparison, you'd want to feed those snippets through
#   the observer LLM too — left as a follow-up.
# - OpenAI's `web_search` tool returns at most a handful of inline citations;
#   the full list of URLs visited is in `web_search_call.action.sources`
#   when `include=["web_search_call.action.sources"]` is passed.
# - ADK's `grounding_metadata` is sometimes only attached to the final
#   event; older ADK versions may emit it elsewhere (see
#   github.com/google/adk-python issue #1693).

# %% [markdown]
# ## End-to-end: feed every backend's output through the **same** observer LLM
#
# In production the planner uses a separate observer prompt
# (`planner/prompts.py::observer_prompt`) to extract one `FieldEvidence`
# (value + unit + source URL + confidence) from a `SearchResult`.
#
# The previous comparison was unfair: `current(firecrawl)` returns raw page
# markdown (no answer), while OpenAI / ADK return a synthesised answer.
# Here we send **every** backend's payload through the same lightweight
# observer. The output is a structured row per (query, backend) so you can
# compare the *number that would actually land in the BusinessDocument*.

# %%
from pydantic import BaseModel, Field as PydField


class ObservedEvidence(BaseModel):
    value: float = PydField(..., description="Single representative number, in target currency.")
    unit: str = PydField(..., description="Unit string, e.g. 'USD/month' or 'percent'.")
    source_url: str = PydField("", description="Primary source URL (verbatim).")
    confidence: str = PydField("medium", description="One of: low | medium | high.")
    note: str = PydField("", description="One-line caveat (currency mismatch, range, etc.).")


def _observer_input(r: BackendResult, query: str) -> str:
    """Build the observer's user message from any backend's output."""
    blocks: list[str] = [f"Query: {query}", ""]
    if r.answer:
        blocks.append("=== Synthesised answer (from backend) ===")
        blocks.append(r.answer.strip())
        blocks.append("")
    if r.raw_snippets:
        blocks.append("=== Raw search hits (snippets / page markdown) ===")
        for i, sn in enumerate(r.raw_snippets[:5], 1):
            url = r.urls[i - 1] if i - 1 < len(r.urls) else ""
            title = r.titles[i - 1] if i - 1 < len(r.titles) else ""
            blocks.append(f"[{i}] {title} | {url}")
            blocks.append(sn.strip()[:1500])
            blocks.append("")
    if not r.answer and not r.raw_snippets and r.urls:
        blocks.append("=== URLs only (no content) ===")
        for u, t in zip(r.urls, r.titles):
            blocks.append(f"- {t} | {u}")
    return "\n".join(blocks)


_OBSERVER_SYSTEM = (
    "You are an evidence extractor for a business feasibility planner. "
    "Read the search payload and return a single ObservedEvidence row.\n"
    "Rules:\n"
    "- value: ONE representative number. If a range is given, use the midpoint.\n"
    "- unit: include currency when relevant (e.g. 'USD/month', 'EUR/m^2', 'percent').\n"
    "- source_url: copy the primary supporting URL verbatim.\n"
    "- confidence: high if a clear authoritative source, medium if reasonable, "
    "low if missing/conflicting.\n"
    "- If nothing usable is found, set value=0, confidence='low', note='no data'.\n"
    "Return ONLY the structured object."
)


def run_observer(r: BackendResult, query: str) -> ObservedEvidence | None:
    if r.error:
        return None
    from openai import OpenAI
    from openai.lib._parsing._responses import type_to_text_format_param

    client = OpenAI()
    response = client.responses.create(
        model="gpt-5.4",
        input=[
            {"role": "system", "content": _OBSERVER_SYSTEM},
            {"role": "user", "content": _observer_input(r, query)},
        ],
        text={"format": type_to_text_format_param(ObservedEvidence)},
        max_output_tokens=400,
        temperature=0.0,
    )
    payload = response.output_text or ""
    if not payload.strip():
        return None
    return ObservedEvidence.model_validate_json(payload)


# %% [markdown]
# Run the observer for every (query, backend) pair.

# %%
extracted_rows: list[dict[str, Any]] = []
for r in results:
    q = next(q for q in QUERIES if q["id"] == r.query_id)
    print(f"  observer: [{r.query_id:18}] {r.backend:30} ...", end=" ", flush=True)
    if r.error:
        extracted_rows.append({
            "query_id": r.query_id,
            "backend": r.backend,
            "value": None,
            "unit": "",
            "source_url": "",
            "confidence": "",
            "note": f"backend error: {r.error}",
        })
        print("skipped (backend error)")
        continue
    try:
        ev = run_observer(r, q["query"])
        if ev is None:
            extracted_rows.append({
                "query_id": r.query_id,
                "backend": r.backend,
                "value": None,
                "unit": "",
                "source_url": "",
                "confidence": "",
                "note": "observer returned empty",
            })
            print("EMPTY")
            continue
        extracted_rows.append({
            "query_id": r.query_id,
            "backend": r.backend,
            "value": ev.value,
            "unit": ev.unit,
            "source_url": ev.source_url[:80],
            "confidence": ev.confidence,
            "note": ev.note[:120],
        })
        print(f"{ev.value} {ev.unit} ({ev.confidence})")
    except Exception as exc:
        extracted_rows.append({
            "query_id": r.query_id,
            "backend": r.backend,
            "value": None,
            "unit": "",
            "source_url": "",
            "confidence": "",
            "note": f"observer error: {type(exc).__name__}: {exc}",
        })
        print(f"FAIL {type(exc).__name__}")

ev_df = pd.DataFrame(extracted_rows)
ev_df

# %% [markdown]
# ### Numeric agreement matrix
#
# For every query, do all backends agree on the order of magnitude? Pivot
# extracted values side-by-side.

# %%
agreement = ev_df.pivot_table(
    index="query_id", columns="backend", values="value", aggfunc="first"
)
agreement

# %% [markdown]
# ### Confidence per backend

# %%
conf = ev_df.pivot_table(
    index="query_id", columns="backend", values="confidence", aggfunc="first"
)
conf

# %%
# Save raw results for offline inspection.
out_path = project_root / "notebooks/search/last_run.json"
out_path.write_text(
    json.dumps(
        [
            {
                "backend": r.backend,
                "query_id": r.query_id,
                "latency_s": r.latency_s,
                "urls": r.urls,
                "titles": r.titles,
                "answer": r.answer,
                "raw_snippets": r.raw_snippets,
                "error": r.error,
            }
            for r in results
        ],
        ensure_ascii=False,
        indent=2,
    )
)
print(f"saved → {out_path}")
