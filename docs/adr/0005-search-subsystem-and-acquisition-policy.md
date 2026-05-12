# ADR 0005: Search Subsystem Rework and Per-Parameter Acquisition Policy

## Status

Proposed

## Context

Production logs analysis (2026-05-12) revealed three structural problems with
the planner's web-research subsystem:

1. **Synthetic provenance** — `GoogleAdkSearch` constructs a single hit per
   query with `url=https://gemini.google.com/` (the `ADK_SYNTHESIS_URL`
   placeholder). The observer extracts numerical values from Gemini's
   *paraphrase* of search results rather than from any real page, and the
   resulting `Parameter.source_ref` points at this fake URL. End users cannot
   click through to verify any web-sourced fact. Today every
   `medium-confidence` web finding is functionally Gemini's training-data
   recall, not a primary source.

2. **Single-attempt 503 collapse** — 7 of 16 searches in one observed session
   returned `503 UNAVAILABLE` from `gemini-2.5-flash`. The current code treats
   503 as a permanent failure (`return SearchResult(hits=[])`); the planner
   then falls back to `ask_user`. Today's `_is_google_auth_or_quota_error`
   covers only `401/403/429`, so 503 never triggers key rotation either.

3. **Aggregate/component confusion** — the planner emits component-shaped
   queries (e.g. "courier parcel rates Serbia EUR" for
   `variable_cost_per_unit`) but writes the result straight into the
   `Parameter.value` of the aggregate field. The calculator's
   `_REQUIRES_COMPONENTS` check rejects this for `source=USER` but accepts it
   for `source=WEB` (only a warning is emitted), so aggregates end up
   populated by a single sub-component value masquerading as a total
   (e.g. `capex_initial = 1030 EUR` from `"initial coffee equipment setup
   cost"`).

In parallel, the field-source heuristic in
`planner/schema_adapter.py:field_source()` is too coarse for the subscription
profile: it splits paths only into `web` / `either` / `user`, missing the case
where a field is fundamentally a user decision but a market benchmark should
still be shown alongside the question (e.g. `price_per_unit`).

This ADR resolves all three problems together because they interact:
better source attribution (1) is only useful if 503s don't kill attempts (2),
and stricter aggregate handling (3) is only enforceable if the planner can
search reliably and write to the right slot.

## Decision

### A. Search backend: ADK with grounded crawling

1. **Backend stays `google_adk`** with `crawl=True` (currently `False` in
   prod). The runtime variable `VENTURESCOPE_PLANNER_SEARCH_ADK_CRAWL` is set
   to `true`. Firecrawl and Lightpanda remain as alternative backends but are
   not the default.

2. **Synthesis remains as context, not as source.** Gemini's grounded
   synthesis paragraph continues to be one of the hits passed to the observer,
   but its role is solely orientation. The observer is instructed (and
   permitted) to read it to understand which grounding URL is relevant. The
   synthesis hit retains its placeholder `url=ADK_SYNTHESIS_URL`; this URL is
   never written to user-visible provenance.

3. **Grounding URLs become first-class sources.** For each query, ADK returns
   `grounded.urls` (the pages Gemini consulted). With `crawl=True` each URL is
   fetched via the existing `url_context` agent and emitted as an additional
   `SearchHit` with `url=<real URL>`. The observer reads these.

4. **`Parameter.source_refs: list[str]`** is added to `AtomicParameter`
   alongside the existing `source_ref: str | None`. New code writes the full
   list of grounding URLs (filtered to exclude `ADK_SYNTHESIS_URL`) into
   `source_refs`. `source_ref` (singular) is populated with the first URL of
   that list for backwards compatibility. Existing schema snapshots are not
   migrated.

5. **No post-extraction validation.** We do NOT scrape the `source_ref` URL
   to verify the claimed value appears on the page. The user is responsible
   for verifying by clicking through; the system surfaces the URLs and trusts
   the observer's interpretation. (This was explicitly considered and
   rejected as added complexity for ambiguous benefit.)

### B. Retry and transient-error policy

1. **Single search attempt per `(target_field, target_component)` pair.**
   No automatic reformulation. If the first attempt produces `0 hits` or
   `low_confidence`, the planner falls back to `ask_user`. (The two-attempt
   reformulation idea was considered and rejected: with `crawl=True` and the
   per-field policy below, first-attempt success rate is high enough that
   reformulation adds cost without proportional benefit.)

2. **503 / UNAVAILABLE handling (new):**
   - First `503` on the active key → sleep 2s, retry **once** on the same key.
   - Still `503` → rotate to fallback `GOOGLE_API_KEY_FALLBACK` (if present),
     retry **once** on the new key.
   - Still `503` → return `SearchResult(hits=[])` (planner sees `0 hits` →
     `ask_user`).
   - This is implemented by extending `_is_google_auth_or_quota_error` with
     a separate `_is_transient_unavailable` predicate and gating the retry+
     rotate dance accordingly. **The existing `401/403/429` rotation
     remains unchanged.**

3. **No reformulation-on-failure prompt rule.** The planner is allowed at
   most one search per field/component combination.

### C. Per-parameter acquisition classification

Each subscription-profile parameter is assigned one of four categories on
two orthogonal axes (source and structure). The 18 calculator inputs for
`subscription_recurring` fall as follows:

| # | Parameter | Category | Structure |
|---|---|---|---|
| 1 | `revenue_streams[0].price_per_unit` | **U+ref** | `agg` |
| 2 | `revenue_streams[0].units_per_month_initial` | **U** | `agg` |
| 3 | `revenue_streams[0].variable_cost_per_unit` | **W-comp** | `comp` |
| 4 | `revenue_streams[0].organic_new_subscribers_per_month` | **U+ref** | `agg` |
| 5 | `customer_dynamics.acquisition_cost_per_customer` (CAC) | **W-agg** | `agg` |
| 6 | `customer_dynamics.monthly_churn_rate` | **W-agg** | `agg` |
| 7 | `core.opex_salaries_monthly` | **U** | `comp` |
| 8 | `core.opex_rent_utilities_monthly` | **W-agg** | `agg` |
| 9 | `core.opex_software_tools_monthly` | **W-agg** | `agg` |
| 10 | `core.opex_marketing_monthly` | **W-comp** | `comp` |
| 11 | `core.opex_other_monthly` | **W-comp** | `comp` |
| 12 | `core.founding_capital` | **U** | `agg` |
| 13 | `core.capex_initial` | **W-comp** | `comp` |
| 14 | `core.launch_horizon_months` | **U** | `agg` |
| 15 | `core.target_runway_months` | **U** | `agg` |
| 16 | `core.team_size` | **U** | `agg` |
| 17 | `core.avg_salary_monthly` | **U+ref** | `agg` |
| 18 | `core.effective_tax_rate` | **W-agg** | `agg` |

Category semantics:

- **W-agg** (5 fields) — single web search returns one aggregate value, no
  decomposition. Used for industry benchmarks and statutory values.
- **W-comp** (4 fields) — never query the aggregate as a whole; planner emits
  searches per named component (`target_component` set on the decision) and
  the result writes into `Parameter.components[*]`. Even **one** real,
  itemized component is sufficient (e.g. `capex_initial.components =
  [{key: "coffee_machine", value: 1030}]` is valid); the planner just may not
  write an unitemized single-value aggregate.
- **U** (6 fields) — `ask_user` only. Web search is not run. These are
  founder decisions, business plans, or private financial state where a
  market benchmark would be misleading.
- **U+ref** (3 fields) — `ask_user` with a web-sourced benchmark inlined in
  the question text. Final value comes from the user; the benchmark URL is
  preserved in `source_refs` for transparency.

Tally: 5×W-agg + 4×W-comp + 6×U + 3×U+ref = 18.

### D. Profile changes (`subscription_recurring.json`)

Two `field_acquisition` entries are removed because they no longer match the
classification:

1. Remove `customer_dynamics.acquisition_cost_per_customer` — was
   `mode: weighted_average`. CAC is now W-agg (single benchmark, no
   per-channel decomposition). Without an entry in `field_acquisition`, the
   field is treated as a direct value.
2. Remove `revenue_streams[0].units_per_month_initial` — was
   `mode: component_sum, source_preference: [USER]`. Reclassified as U/agg
   (single user-provided number, no decomposition).

The remaining five `field_acquisition` entries
(`variable_cost_per_unit`, `opex_salaries_monthly`, `opex_marketing_monthly`,
`opex_other_monthly`, `capex_initial`) stay; they correspond exactly to the
five fields tagged W-comp (4) plus the U/comp field
`opex_salaries_monthly` (1).

### E. Calculator change (`calculators/subscription_recurring.py`)

The validation rule at `_validate_parameter_quality` is tightened:

```python
# BEFORE
if (
    requires_components
    and numeric_value > 0
    and not parameter.components
    and parameter.source in {SourceType.USER, SourceType.DEFAULT}
):
    errors.append(f"{path} is an unexplained aggregate and requires components.")

# AFTER
if (
    requires_components
    and numeric_value > 0
    and not parameter.components
):
    errors.append(f"{path} is an unexplained aggregate and requires components.")
```

Effect: for the 4 W-comp fields (`variable_cost_per_unit`,
`opex_marketing_monthly`, `opex_other_monthly`, `capex_initial`) a
non-empty `components` list is now required regardless of source. **One
component is enough.** The previous WEB/DOCUMENT warning at line 588 becomes
unreachable for required-components paths and can be deleted (or left as
dead code for non-required paths).

Backward compatibility: existing schema snapshots in the database may
contain WEB-sourced aggregates without components — these would now fail
the calculator. Acceptable because: (a) snapshots are read-only history,
(b) the calculator is only re-run on live conversations, (c) we accept
forcing the planner to re-decompose on re-entry.

### F. Planner prompt changes (`planner/prompts.py`)

The planner system prompt gains four blocks:

1. **Per-field category table.** A compact block listing each field in
   `subscription_recurring` with its category (W-agg / W-comp / U / U+ref).
   This replaces the existing `source="web|either|user"` heuristic listing.

2. **Canonical financial glossary** for query construction:
   - `acquisition_cost_per_customer` → "customer acquisition cost (CAC)" /
     "CAC benchmark" / "marketing cost per customer". Never "cost per
     acquisition", "inside sales cost", "lead cost".
   - `variable_cost_per_unit` components → "wholesale price per <unit>",
     "marginal cost per <unit>", "per-delivery fulfilment cost",
     "COGS per <unit>". For B2B businesses, avoid retail postal/courier rates.
   - `capex_initial` components → name the specific asset ("commercial coffee
     machine", "delivery van", "office buildout") with region and currency.
   - `opex_other_monthly` components → name the specific recurring service.
   - `opex_marketing_monthly` components → per-channel spend.

3. **W-comp rule.** When the target_field is in the W-comp set, the planner's
   `search` decision MUST set `target_component` and the `search_query` MUST
   be about that component, never about the aggregate. Even when the planner
   plans only one component, it must be a real, itemized one (no `target_
   component="total"` or similar sentinel).

4. **U+ref rule.** When the target_field is in the U+ref set, the planner
   MUST first emit a search for a market benchmark (component-free search on
   the aggregate is allowed here because U+ref aggregates are not in
   `_REQUIRES_COMPONENTS`), then on the next turn emit an `ask_user`
   decision whose `user_question` includes the benchmark inline (e.g.
   "Какая будет твоя цена за подписку? Рынок Сербии — ~80 EUR/мес"). The
   benchmark's grounding URLs propagate into `Parameter.source_refs`.

No retry-on-failure / reformulation rules. One attempt per
(field, component); failure → `ask_user`.

## Consequences

### Positive

- **Verifiable provenance.** Every web-sourced value carries one or more
  real URLs in `Parameter.source_refs`. The fake `gemini.google.com/`
  placeholder no longer ends up on user-facing parameters.
- **Robust under Gemini throttling.** 503 spikes (today 44% of attempts on
  one observed session) become near-invisible: one retry on primary, then
  key rotation, then graceful fallback.
- **Sound aggregate accounting.** The 4 W-comp fields can no longer be
  populated by a single sub-component value masquerading as a total. The
  calculator enforces structural integrity uniformly across sources.
- **Clear contract per parameter.** The 4-category model removes ambiguity
  in the prompt: each field has one assigned acquisition path, and the
  glossary prevents canonical-term drift across runs.
- **Smaller ask_user load on average.** With crawl=True succeeding and 503
  retries catching transient failures, the planner reaches a calculator
  without prompting the user as many times as in today's logs.

### Negative

- **More ADK API calls per session.** `crawl=True` issues `1 + N` Gemini
  calls per search (one synthesis + N URL-context extractions). Combined
  with U+ref benchmarks (3 extra searches per subscription session, max)
  this roughly doubles the ADK quota footprint per conversation. Mitigated
  by key rotation and by the existing per-iteration limits.
- **More latency per search.** `crawl=True` adds 1–3 seconds per query
  (sequential URL fetches). 503 retries add up to 4 seconds of backoff in
  the worst case. Acceptable for an offline-style feasibility flow.
- **U+ref is new code surface.** Implementing the "benchmark before ask"
  flow requires changes in `planner/agent.py` (a benchmark-search node or
  pre-step before `ask_user`) and in the message composition path. Risk of
  regressing the simpler U flow if not isolated.
- **Historical schema snapshots become invalid.** A `capex_initial` with
  `value > 0` and empty `components` written before this ADR would now fail
  the calculator on re-validation. Accepted: re-entering such a
  conversation will trigger re-decomposition.
- **CAC loses per-channel decomposition.** Treating CAC as W-agg discards
  the per-channel breakdown the profile previously hinted at
  (`weighted_average`). Justified by feasibility-stage scope; can be
  revisited later if the calculator grows a channel-mix model.

## Implementation notes

- **Code touchpoints:**
  - `src/venturescope/planner/search.py` — `_is_transient_unavailable` helper,
    retry+rotation loop, drop `ADK_SYNTHESIS_URL` from per-hit attribution
    (keep as synthesis-context hit only).
  - `src/venturescope/planner/agent.py` — pre-`ask_user` benchmark hop for
    U+ref fields; ensure `Parameter.source_refs` is populated end-to-end.
  - `src/venturescope/planner/prompts.py` — new category-table block,
    glossary block, W-comp rule, U+ref rule.
  - `src/venturescope/contracts/parameters.py` — add
    `AtomicParameter.source_refs: list[str]`. Keep `source_ref: str | None`
    for backward read compatibility.
  - `src/venturescope/calculators/subscription_recurring.py` — drop the
    `source in {USER, DEFAULT}` clause in the requires-components check.
  - `src/venturescope/schema/profiles/subscription_recurring.json` — remove
    two `field_acquisition` entries (CAC, `units_per_month_initial`).
  - `.env` (prod) — set `VENTURESCOPE_PLANNER_SEARCH_ADK_CRAWL=true`.

- **No retry/reformulation infrastructure** is added in this ADR. The
  planner's existing attempt log already records single attempts; nothing
  in the policy needs a "second-attempt strategy" state field.

- **Other profiles (`transactional_retail`, `marketplace`,
  `unit_sales_b2c`, etc.)** are out of scope. The category table above is
  authoritative for `subscription_recurring` only. Other profiles continue
  to use the existing field-source heuristic; a follow-up ADR can extend
  the four-category model to them when a similar analysis is performed.

- **Tests to add:**
  - `_is_transient_unavailable` detects 503 with various surface forms.
  - Retry sequence: 503 → retry same key → 503 → rotate → success.
  - Calculator rejects WEB-sourced aggregate without components.
  - `Parameter.source_refs` round-trips through schema snapshot.
  - U+ref flow: benchmark search precedes `ask_user`, URL ends up in
    `source_refs`.
