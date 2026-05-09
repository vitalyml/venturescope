# ADR 0003: Static Source Preference, Dynamic Component Decomposition

## Status
Proposed

## Context
Composite financial parameters (e.g. `core.opex_salaries_monthly`,
`core.capex_initial`, `revenue_streams[0].variable_cost_per_unit`) need to be
filled from a mix of web research and direct user answers. The source order
("web first, then user" vs. "ask user only") differs per parameter — founder
salary breakdowns are user-only, payment-processing fees are web-searchable.

Two prior implementations of this had failed in opposite directions:

1. **Pre-`198fdca`**: every composite parameter had a fully hand-written
   `field_acquisition` block in each profile JSON, listing each subcomponent
   with its own `source_preference` and `query_template`. ~630 lines of static
   config across 6 profiles. Maintainable per-component control, but every new
   business profile required hand-curating the component breakdown.

2. **Post-`198fdca`**: removed all static config; an LLM (`decompose.py`)
   dynamically generated subcomponents at runtime, including their
   `source_preference` and `web_query`. Zero static config but no per-parameter
   control: the LLM alone decided whether a sub-question should hit the web or
   go straight to the user, and that decision drifted run-to-run.

We need the per-parameter control of (1) without the maintenance burden of
hand-listing every subcomponent, and we need the structural flexibility of (2)
without ceding the search-order policy to a non-deterministic LLM call.

The conversation also surfaced two adjacent product requirements:

- The user must be able to *see* the planned 2–3 sub-questions for the current
  composite parameter before answering them — a persistent checklist above the
  chat, not an ephemeral status log.
- `REQUIRES_COMPONENTS_PATHS` lives in `calculators/subscription_recurring.py`
  and duplicates information that ought to live in profile JSON: the list of
  paths that must be decomposed.

## Decision
We split responsibility along the parent / child axis:

1. **Parent (top-level composite parameter) is static.** Profile JSON's
   `field_acquisition[path]` carries:
   - `mode` (`component_sum` / `percent_of_reference_plus_sum` / `weighted_average`)
   - `reference_path` (where applicable)
   - `output_unit`
   - `source_preference` — *new, per-parameter* (e.g. `["WEB", "USER"]` or `["USER"]`)

   No `components` array in JSON. The keys of `field_acquisition` are the single
   source of truth for which paths must be decomposed; `REQUIRES_COMPONENTS_PATHS`
   in the calculator is removed.

2. **Children (subcomponents) are dynamic.** When the planner first focuses on
   a composite path, it asks the LLM to generate exactly 2–3 subcomponents
   (`min=2, max=3` in `_DecompositionPlan`). The result is cached in the
   planner's `dynamic_decompositions` checkpointer state for the rest of the
   session and never regenerated.

3. **Parent always wins on source order.** A subcomponent's effective
   `source_preference` is `parent.source_preference` (the per-component override
   field exists in the contract but is unused by dynamic decomposition). If the
   parent says `["USER"]`, no web search runs even if the LLM emitted a
   `web_query` for that subcomponent. If the parent says `["WEB", "USER"]`, the
   LLM-emitted `web_query` (when present) gates web search.

4. **Decomposition is lazy.** Only the path that becomes the next acquisition
   target gets decomposed on a given plan turn — not all composite paths at
   bootstrap. This produces an incrementally growing checklist in the UI as the
   user works through the questionnaire.

5. **Persistent UI panel above chat** renders the per-path checklist with
   strikethrough on answered subcomponents. The UI reads via a new
   `ConversationManager.active_decomposition_plan(conversation_id)` that joins
   the planner checkpointer state (decomposition labels) with the
   `BusinessDocument` (which subcomponent values are filled).

For paths whose pre-`198fdca` components had mixed `source_preference`, the new
parent value is `["WEB", "USER"]` (most permissive). Paths whose every component
was `["USER"]` (e.g. `opex_salaries_monthly`, `opex_marketing_monthly`) get
parent `["USER"]`.

## Files Modified

Foundation laid before the grill-me clarified the final design (kept as the
contract layer of the new design):

- `src/venturescope/contracts/profiles.py` — added `DEFAULT_SOURCE_PREFERENCE`,
  `FieldAcquisition.source_preference` (parent-level), made
  `AcquisitionComponent.source_preference` optional, added
  `FieldAcquisition.effective_source_preference()` resolver, registered
  `ProfileSpec.field_acquisition`.
- `src/venturescope/planner/acquisition.py` — `next_acquisition_task` now reads
  `recipe.effective_source_preference(component)` instead of the component
  field directly.
- `src/venturescope/planner/decompose.py` — `recipe_from_decomposition` and
  `build_dynamic_recipes` accept a `parent_source_preference` to propagate.
- `src/venturescope/planner/schema.py` — added `static_field_acquisition` to
  both `State` and `PlannerState`.
- `src/venturescope/planner/agent.py` — `initial_state` reads
  `field_acquisition` from the profile dict at bootstrap.
- `src/venturescope/schema/profiles/{generic,marketplace_platform,project_contract,subscription_recurring,transactional_retail,unit_production}.json`
  — restored from `198fdca^` as the starting point; pending trim to top-level
  entries only (drop `components` arrays, add per-path
  `source_preference`).

Pending implementation (one slittered PR on branch
`feat/dynamic-decomposition-plan`):

- Trim 6 profile JSONs to top-level entries.
- Relax `FieldAcquisition.validate_recipe` to allow empty `components` for
  non-direct mode.
- Delete `REQUIRES_COMPONENTS_PATHS` from
  `src/venturescope/calculators/subscription_recurring.py`; derive from profile
  JSON keys.
- Refactor `_proactive_decompositions` → lazy single-path decomposition.
- Bump `_DecompositionPlan` to `min_length=2, max_length=3`.
- Add `ConversationManager.active_decomposition_plan(conv_id)`.
- Render persistent checklist panel in `src/venturescope/app.py`.
- Update existing tests for new defaults; add tests for parent inheritance and
  lazy decomposition.

## Consequences

**Positive:**
- Single source of truth for composite paths and their search policy: profile
  JSON. No drift between the calculator and the profile.
- Per-parameter source-order control survives across sessions and LLM runs.
- LLM still generates the *labels* and *web queries* of subcomponents, which is
  where its judgement adds value (specific to the described business).
- Lazy decomposition keeps LLM calls aligned with user attention: one
  decomposition per "we are now asking about X" event, not five at bootstrap.
- The persistent checklist panel makes the planner's intent visible to the
  user — the conversation no longer hides the "we will ask 3 things in a row"
  context.
- Profile JSONs shrink dramatically (~630 → ~90 lines combined).

**Negative:**
- Subcomponent labels are still non-deterministic across sessions (different
  LLM runs may produce different but-similar labels). The cache mitigates this
  *within* a session but not across.
- `parent_source_preference` cannot express "google this *one* component but
  ask user for the other two": the parent is uniform. Edge cases that previously
  used per-component overrides (e.g. `legal_admin_setup` in `capex_initial`)
  lose granularity. Mitigation: the LLM's `web_query` field still gates per
  component within a permissive parent.
- Migration of existing checkpointer state needs care: `static_field_acquisition`
  is a new state field; old conversations will see it default to `{}`.
- The persistent UI panel is a new surface; it must read from two storages
  (planner checkpointer + SQL `BusinessDocument`) on every chat render and stay
  responsive.
