# Checkpoint Report — Cycle Planner

*VentureScope / VentureCalc · component report for the May 14 checkpoint*

This report covers one component of the project: the **cycle planner** — the
iterative research-and-extraction loop that fills a business document once a
business profile has been identified. Sections follow the checkpoint template
(status / data / architecture / evaluation / results / open questions).

---

## 1. Description and current status

The planner is the part of the system that turns a short, free-text business
idea into a fully populated business document (raw financial inputs only — it
does not compute derived metrics).

It runs as a **nested LangGraph subgraph**: an LLM agent repeatedly decides the
next action (search the web, ask the user, reflect, run the calculator, or
finish), gathers evidence one field at a time, validates it, and merges it into
the schema.

**Status: implemented and working end-to-end.** The full loop runs in
production. Highlights of the current build:

- Web search is **wired**, not stubbed — five backends are available
  (`lightpanda`, `brave`, `serper`, `firecrawl`, `google_adk`).
- A `calculate` node invokes the deterministic calculator inside the loop, so
  the planner can self-check whether collected inputs actually produce a valid
  financial model before finishing.
- A four-category per-parameter acquisition policy (web-aggregate /
  web-component / user / user+benchmark) replaced an earlier coarse
  web/user/either heuristic.

---

## 2. Data

The planner is not a dataset-driven component; its "data" is three live inputs
combined at runtime:

| Input | Source | Format / storage |
|---|---|---|
| **Profile specs** | Static profile definitions, one per business profile (6 total) | JSON: critical parameters, question order, terminology, field-acquisition recipes. Checked into the repo. |
| **Web evidence** | Live web search via the configured backend (`google_adk` uses Gemini grounding + optional crawl) | Fetched per query as search-hit objects (title, url, content, date); never persisted as a corpus — only the extracted value + source URLs survive. |
| **User answers** | The user, in response to `ask_user` interrupts | Free text, parsed by an LLM call into a structured field-evidence record (value, unit, confidence, source). |

**Preprocessing.** Composite parameters (e.g. initial capex, monthly salaries)
are decomposed into 2–3 named sub-components — lazily, when the planner first
targets the field, then cached for the session. Web hit content is cleaned of
markup and anti-information before the observer LLM reads it.

**Storage.** All planner runtime state (`idea`, `schema`, `attempts`,
`decision`, `dynamic_decompositions`, `iterations`, `status`) lives in the
**LangGraph Postgres checkpointer** under a namespaced thread id
`{conversation_id}:planner`, kept strictly separate from the outer conversation
thread. The planner never writes to SQL tables directly.

---

## 3. Pipeline architecture

The planner takes a detected business profile and a free-text idea as input and
produces a filled business document as output. Control passes to the planner
subgraph once a profile is known.

**Planner subgraph shape:**

```
START → plan
plan  → search | reflect | ask_user | calculate | finish   (LLM-chosen action)
search   → observe → plan        (or → plan directly on empty result)
ask_user → observe_user → plan   (ask_user interrupts the graph for user input)
calculate → plan
reflect  → plan
finish   → END
```

**Node responsibilities:**

- **`plan`** — the decision-maker. Builds a prompt from the idea, current
  schema, attempt history, notes, terminology and critical parameters; asks the
  LLM for a structured decision. Hosts policy guards: capex sanity,
  currency-mismatch detection, calculation-attempt limits, redirecting
  premature `ask_user` on web-sourceable fields.
- **`search` / `observe`** — runs one web query (with LLM query refinement),
  then extracts structured field evidence from the hits.
- **`ask_user` / `observe_user`** — interrupts the graph with a question, then
  parses the returned answer into field evidence.
- **`calculate`** — runs the deterministic calculator on the current schema;
  capped at 5 attempts per session.
- **`reflect`** — writes plain-text strategy notes fed back into later prompts.
- **`finish`** — terminates `done` (enough collected) or `aborted` (hit
  `max_iters` with gaps remaining).

**Evidence validation** before any merge: low-confidence rejection, numeric-zero
rejection, foreign-currency rejection for monetary fields, and capex-relative
sanity bounds. Merged values update the target parameter and re-validate the
whole business document. Failed merges are recorded as `no_data` attempts; a
same-field re-ask after a failed attempt surfaces a soft-retry banner.

**Configuration** is isolated in the planner's own settings object:
`llm_model=gpt-5.4`, `llm_timeout_s=30`, `max_iters=50`,
`max_attempts_per_field=3`, `max_calculation_attempts=5`. Deliberately
decoupled from the app-wide LLM settings.

### Responsibility-zone boundaries worth noting

A few intersections with neighbouring modules are deliberate but easy to
misread, so they are called out here:

- **Planner state vs. outer conversation state.** The planner owns its own
  checkpointer thread (`{conversation_id}:planner`); the outer conversation
  graph owns the user-facing thread. They are never merged — only a small,
  explicit payload (idea, prior schema, updated schema, target field, status)
  crosses the boundary each turn. Reconstructing one from the other is an
  anti-pattern.
- **Planner vs. calculator over the business document.** Both touch the same
  document, but the planner only writes *raw input parameters*; it never writes
  computed metrics. The `calculate` node calls the calculator purely as a
  read-only validity check inside the loop.
- **The "requires components" rule** is enforced in two places — the planner's
  decomposition logic and the calculator's validation. They must agree; the
  profile JSON is intended as the single source of truth for which paths must
  be decomposed.

---

## 4. Evaluation approach

**Unit / integration coverage — in place.** 105 planner tests across 10 files:
node decision logic, evidence merge, confidence/currency/sanity rejection,
restart safety and checkpointer persistence, soft-retry behaviour,
decomposition, query building, and the `google_adk` search backend. Tests use a
fake LLM client with structured response queues and a real Postgres
checkpointer fixture where restart behaviour matters.

**Search backend selection — tested.** All five search backends were exercised
against the same set of queries. `google_adk` (Gemini grounding) produced the
best search results — most relevant hits and the most usable source URLs — and
is the backend the planner is run with.

**Quality metrics — planned, not yet built.** The intended approach:

- A small **golden set** of business ideas with hand-labelled expected schema
  values per profile.
- **Field-fill accuracy** — fraction of critical parameters filled with a value
  within tolerance of the golden value.
- **Completion rate** — fraction of sessions that reach `done` (vs `aborted`)
  within `max_iters`.
- **Ask-user load** — average number of user questions per completed session
  (lower is better; measures how much the search path offloads the user).
- **Source quality** — fraction of web-sourced values carrying a real,
  click-through-able provenance URL.

---

## 5. Preliminary results / what has been tested so far

- The full plan → search → ask_user → calculate → finish loop runs end-to-end
  in production against the subscription/recurring profile.
- All 105 planner unit/integration tests pass in CI (lint + type-check + tests
  on every merge request).
- All five search backends were compared; `google_adk` was selected on result
  quality (see section 4).
- No quantitative quality metrics yet — see open questions.

---

## 6. Open questions and blockers

**Blocker**

- **No planner-specific evaluation harness yet.** This is the main gap before
  the final submission: we need a golden set and the accuracy / completion /
  ask-user-load / source-quality metrics described in section 4. Until it
  exists, planner quality is verified only structurally (unit tests), not
  quantitatively.

**Potential directions of improvement**

- **Search provenance.** With the `google_adk` backend, some web-sourced values
  trace back to a synthesis placeholder URL rather than a primary source.
  Surfacing grounding URLs as first-class sources would make every web finding
  click-through verifiable.
- **Transient-failure robustness.** Retry + API-key rotation on 503s would make
  Gemini throttling near-invisible to the user.
- **Aggregate accounting.** Tightening the requires-components rule so an
  aggregate can never be silently populated by a single sub-component value.
- **Multi-profile depth.** The four-category acquisition policy and the
  calculator are currently built out for the subscription/recurring profile;
  extending both to the remaining profiles would broaden coverage.
