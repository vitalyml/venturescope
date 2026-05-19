# Planner Graph Refactoring — Proposal Range Analysis

**Date:** 2026-05-15
**Author:** Sisyphus
**Scope:** `src/venturescope/planner/agent.py` — `plan_node` decomposition
**Proposals reviewed:** 5.4, 5.5, dickpic (DIC/PlC), opus, qwen

---

## 1. Baseline: Current State

The current planner graph (`docs/planner-graph-ref/current-graph.md`) shows a clean ReAct loop:

```
START → plan → {search | ask_user | reflect | calculate | finish}
```

But `plan_node()` at [agent.py:846-1192](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/src/venturescope/planner/agent.py#L846-L1192) is **~347 lines** carrying 17 distinct responsibilities:

| # | Concern | Kind |
|---|---|---|
| 1 | Iteration increment + abort check | guard |
| 2 | max_iters cap | guard |
| 3 | Region bootstrap question | deterministic ask |
| 4 | Currency bootstrap question | deterministic ask |
| 5 | Proactive decompositions + recipe rebuild | enrichment |
| 6 | Schema composition (compose_ready_fields) | enrichment |
| 7 | Calculator cap → abort | guard |
| 8 | Calculator success → finish | guard |
| 9 | Blocked-calc acquisition + dynamic decomp fallback | deterministic acquire |
| 10 | Generic acquisition task selection | deterministic acquire |
| 11 | Auto-finish completeness scan | guard |
| 12 | LLM planner call | actual planning |
| 13 | Post-LLM: generate decomp for composite target | corrector |
| 14 | Post-LLM: redirect derived-direct | corrector |
| 15 | Post-LLM: redirect premature ask for web field | corrector |
| 16 | Per-field search cap → ask_user / reflect | corrector + guard |
| 17 | Per-field ask_user cap → finish + calc adjust | corrector + guard |

The `route_after_plan` function is a trivial `return state["decision"].action`. All real routing logic is hidden inside `plan_node`. The Mermaid diagram has no explanatory power.

---

## 2. Proposal Summaries

### 2.1 Proposal 5.4 — "Small Decision Pipeline"

**Core idea:** Split `plan_node` into 6 nodes forming a decision pipeline:
`tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan → decision_policy`

All loop-backs return to `tick`. One `decision_policy` node handles all post-LLM corrections.

**Node count:** 6 new + 4 existing action nodes = **10 total**

**Migration:** 6 staged steps, each preserving behavior before the next.

### 2.2 Proposal 5.5 — "Full Control Pipeline" (ADR format)

**Core idea:** Most granular split into 9 nodes:
`enter_iteration → prepare_schema → {require_region | require_currency} → acquisition_gate → {plan | normalize_decision} → retry_gate → maybe_calculate`

Separates retry policy (`retry_gate`) from decision normalization (`normalize_decision`) from calculator routing (`maybe_calculate`).

**Node count:** 9 new + 4 existing action nodes = **13 total**

**Migration:** 4 steps — helper extraction first, then graph nodes group-by-group.

### 2.3 Proposal dickpic (DIC/PlC) — "Chain of Responsibility Pipeline"

**Core idea:** 5 sequential pipeline nodes + 1 branching node:
`check_guards → check_prerequisites → prepare_schema → acquire_or_llm → llm_plan → enforce_policy`

Uses a `pipeline_continue` boolean flag for chain-of-responsibility pattern. `acquire_or_llm` is a conditional branching node (not pipeline).

**Node count:** 6 new + 4 existing action nodes = **10 total**

**Migration:** 3 phases — extract helpers, convert to graph nodes, remove coordinator.

### 2.4 Proposal opus — "Hoist Policy Into Graph Edges"

**Core idea:** Maximum granularity. Separate predicates from emitters. Every gate (`g_*`) checks a condition; every corrector (`c_*`) is its own node. Emit nodes produce decisions.

`g_iter_cap → g_region → emit_region → g_currency → emit_currency → enrich_schema → g_calc_caps → {emit_calc_abort | emit_calc_done} → acquire → {emit_acq | emit_auto_finish} → plan_llm → c_target_decompose → c_redirect_derived → c_redirect_web → c_search_cap → c_ask_cap → c_calc_adjust → dispatch`

**Node count:** ~20 nodes (including emit nodes) + 4 existing action nodes = **~24 total**

**Migration:** 3 steps — helpers, hoist gates, split correctors.

### 2.5 Proposal qwen — "Extract pre_plan"

**Core idea:** One consolidated `pre_plan` node absorbs all guards (lines 852-1024). Dedicated `ask_region`/`ask_currency`/`acquire`/`acquire_blocked` nodes branch from it. Post-decision redirects stay in the routing function (with acknowledged LangGraph state-mutation caveat).

`pre_plan → {finish | ask_region | ask_currency | acquire_blocked | acquire | plan}`

**Node count:** 5 new + 4 existing action nodes = **9 total**

**Migration:** 5 phases — pre_plan first, then region/currency, then acquisition, then redirects, then cleanup.

---

## 3. Comparative Evaluation

### 3.1 Evaluation Criteria

| Criterion | Weight | Description |
|---|---|---|
| **Graph truthfulness** | High | Does the Mermaid diagram accurately describe control flow? |
| **Test isolation** | High | Can each policy concern be tested without scripting the full graph? |
| **Migration risk** | High | How likely is a behavior regression during staged rollout? |
| **Node bloat** | Medium | Does the graph become harder to read than the current monolith? |
| **Checkpoint overhead** | Medium | More node hops = more PostgresSaver writes per iteration. |
| **LangGraph compatibility** | Medium | Does the design respect LangGraph's node/edge/state model? |
| **Future extensibility** | Medium | How easy is it to add a new gate or policy? |

### 3.2 Scoring Matrix

| Criterion | 5.4 | 5.5 | dickpic | opus | qwen |
|---|---|---|---|---|---|
| Graph truthfulness | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Test isolation | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Migration risk | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| Node bloat | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐⭐ |
| Checkpoint overhead | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐ |
| LangGraph compatibility | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| Future extensibility | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

**Key observations per criterion:**

**Graph truthfulness:**
- 5.5 and opus win — every policy stage is a visible node.
- qwen loses — `pre_plan` is still a ~80-line guard function with 10 conditional branches hidden inside one node. The diagram shows 7 outgoing edges from `pre_plan`, but you still need to read the code to understand the priority order.

**Test isolation:**
- opus and 5.5 win — each corrector, gate, and policy has its own node function.
- dickpic is weakest — `enforce_policy` bundles all 5 post-LLM corrections into one ~120-line node, same problem as current `plan_node` just smaller.
- qwen's `pre_plan` is testable as a unit but still requires constructing full `State` with all guard conditions.

**Migration risk:**
- qwen wins — Phase 1 (extract `pre_plan`) is the smallest topology change. `plan_node` stays as coordinator initially.
- opus is riskiest — 20+ nodes means 20+ new functions to wire correctly. Edge predicate interactions are complex (e.g., "decision already set by earlier gate" path through multiple emit nodes).
- 5.4 and 5.5 are moderate — both use helper-first extraction, which is low-risk.

**Node bloat:**
- qwen and 5.4 win — 9-10 nodes is a visible improvement over the current 8 without becoming a spaghetti diagram.
- opus loses badly — 24 nodes is excessive. The `emit_region`/`emit_currency`/`emit_calc_abort`/`emit_calc_done`/`emit_acq`/`emit_auto_finish` nodes are trivial 5-10 line wrappers that exist solely to separate "predicate" from "emit." This is over-engineering.

**Checkpoint overhead:**
- opus is worst — up to 15+ node hops per iteration vs 1 today. Each hop is a `PostgresSaver` write.
- qwen and 5.4 are best — 2-3 extra hops per iteration (pre_plan → plan vs direct plan).
- Mitigation in opus (use `add_edge` instead of `add_conditional_edges` for static chains) helps but doesn't eliminate the hop count.

**LangGraph compatibility:**
- 5.4 and 5.5 win — clean node/edge separation, no synthetic state flags, no routing-function mutations.
- dickpic's `pipeline_continue` flag is a synthetic boolean that has no semantic meaning in the domain — it's a control-flow hack to simulate early returns as graph state.
- qwen acknowledges the routing-function mutation problem ("routing functions return a string, not state updates") but proposes keeping redirects in `route_after_plan` anyway, which either silently fails to update `decision` or requires a `post_plan` node that the proposal treats as optional.

**Future extensibility:**
- opus and 5.5 win — adding a new gate is literally "add a node + edge."
- qwen is weakest — adding a new guard means editing the ~80-line `pre_plan` function's conditional chain, which is exactly the problem we're trying to solve.

---

## 4. Individual Proposal Analysis

### 4.1 Proposal 5.4 — Strong Contender

**Strengths:**
- **Right-sized granularity.** 6 nodes is the sweet spot — enough to expose policy stages, not so many that the graph becomes unreadable.
- **`decision_policy` as one node is intentional and correct.** Splitting every corrector into its own node (as opus does) adds graph noise. The correctors are sequential corrections to one decision; they belong together.
- **`tick` as the sole loop target is clean.** All loopbacks → `tick` preserves the "one iteration per decision cycle" invariant. No confusion about which node to return to.
- **Staged migration is well-ordered.** Extract `tick` first (cleanest seam), then `bootstrap_gate`, then `prepare_context`, then `acquisition_gate`, then slim `plan_node`, then `decision_policy`. Each step is independently shippable.
- **Explicit anti-patterns called out.** "Do not move state mutation into edge functions," "Do not increment iterations in every gate," "Do not turn every policy rule into a node" — these show deep understanding of LangGraph pitfalls.

**Weaknesses:**
- **`decision_policy` is still ~80-100 lines.** It bundles 5 correctors (derived redirect, web redirect, search cap, ask cap, calc adjust). If one corrector has a bug, you still need to read the whole node to find it.
- **No explicit `llm_failed` state field.** The current code uses a local `llm_failed` variable to guard `_adjust_calculation_decision`. After the split, this needs to persist across nodes. The proposal mentions it implicitly but doesn't add it to `State`.
- **`bootstrap_gate` returning to `ask_user` directly** means the `observe_user → tick` loopback is correct, but the graph doesn't show whether bootstrap questions skip `prepare_context` (they should, since region/currency affect schema composition).

**Verdict:** Best balance of clarity and pragmatism. The one-node-per-corrector debate is the only real weakness.

### 4.2 Proposal 5.5 — Most Thorough

**Strengths:**
- **ADR format is excellent.** Status, Context, Decision, Consequences, Non-goals, Source of truth — this is production-ready documentation.
- **`retry_gate` as a separate node is the right call.** Retry caps are conceptually distinct from decision normalization. 5.4 bundles them into `decision_policy`; 5.5 gives them their own node. This is better for testing and for understanding why a decision was rewritten.
- **`maybe_calculate` is well-named and well-scoped.** It owns calculator routing exclusively, replacing the hidden `_adjust_calculation_decision()` logic.
- **Helper-first migration (Step 1) is the safest approach.** Extract pure helpers that mirror future node boundaries, call them from `plan_node` in current order, get tests green, THEN change graph topology. This is the gold standard for refactoring a hot-path function.
- **Explicit state change analysis.** Discusses `llm_failed` vs `decision_origin`, warns against adding `prepared_recipes` to state. Shows careful thinking about checkpoint serialization.
- **Non-goals section prevents scope creep.** Explicitly excludes outer graph changes, `PlannerDecision` redesign, search backend changes, and SQL persistence.

**Weaknesses:**
- **13 nodes is visually dense.** The Mermaid diagram has many crossing edges. `prepare_schema` has 5 outgoing edges (region, currency, calc cap, calc success, acquisition_gate). This is harder to read than 5.4's linear pipeline.
- **`require_region` and `require_currency` as separate nodes** adds 2 nodes for what is essentially the same pattern with different field names. Could be one `bootstrap_gate` node with a field parameter.
- **`normalize_decision` → `retry_gate` → `maybe_calculate` is a 3-node corrector chain.** This is more granular than necessary. The 3 nodes are sequential and deterministic — they could be `add_edge` (not `add_conditional_edges`), which mitigates checkpoint overhead, but the visual complexity remains.

**Verdict:** Best documentation quality and test design. The extra granularity (retry_gate, maybe_calculate) is justified by test isolation benefits.

### 4.3 Proposal dickpic (DIC/PlC) — Creative but Flawed

**Strengths:**
- **Chain-of-responsibility pattern is conceptually clean.** Each node either produces a decision or passes through. Easy to understand the flow: "first node that decides wins."
- **Edge case table is excellent.** Covers LLM failure, multiple pipeline nodes wanting to route, acquisition vs LLM conflicts, calculator checked in two places, dynamic decomposition triggered twice. This level of defensive thinking is valuable.
- **Line-number mapping is precise.** Every proposed node maps to exact lines in the current `plan_node`. This makes the migration mechanical and verifiable.
- **Benefits table is concrete.** "plan_node length: 347 → 0", "early returns: 9 → 0", "LangGraph Studio trace: one opaque step → 6 sequential steps." Measurable improvements.

**Weaknesses:**
- **`pipeline_continue` is a synthetic state flag.** It has no domain meaning — it exists purely to simulate early returns as graph state. This is a code smell. LangGraph nodes should write domain-relevant state, not control-flow booleans.
- **`acquire_or_llm` as a branching node breaks the pipeline metaphor.** The proposal says "5 sequential pipeline nodes" but one of them is a conditional branch. This is inconsistent and confusing.
- **`enforce_policy` is still ~120 lines.** It bundles all 5 post-LLM corrections. Same problem as current `plan_node`, just smaller. No test isolation improvement for correctors.
- **Re-entry goes to `check_guards`.** This is correct (re-check caps after each sub-step), but the proposal doesn't discuss whether `prepare_schema` should re-run on re-entry. Currently, proactive decompositions and schema composition run every iteration in `plan_node`. If re-entry skips them (going straight to `check_guards` → fall through), the schema may be stale.
- **`check_guards` bundles iteration, calc cap, calc success, and LLM-failure guard.** These are 4 different concerns in one node. If calc success should finish, why does `check_guards` also need to check max_iters? They're independent conditions.

**Verdict:** Good line-level analysis and edge case thinking, but the `pipeline_continue` flag and bundled `enforce_policy` node are significant design flaws.

### 4.4 Proposal opus — Over-Engineered

**Strengths:**
- **Predicate/emit separation is brilliant for testing.** `g_region` checks the predicate; `emit_region` produces the decision. You can test the predicate independently of the decision construction. This is genuinely useful.
- **Naming convention (`g_*`, `c_*`) is excellent.** Instantly communicates node role. `g_iter_cap` = gate, `c_redirect_derived` = corrector. Self-documenting.
- **State write table is precise.** Each node's write surface is explicitly documented. This prevents accidental state pollution across nodes.
- **Migration strategy is sound.** Step 1 (helper extraction) is risk-free. Step 2 (hoist gates) is medium risk but manageable. Step 3 (split correctors) is low risk because correctors are already small pure functions.
- **Open questions section shows honest uncertainty.** "Should `enrich_schema` always run?", "`acquire` as one node or two?", "Should `c_search_cap` and `c_ask_cap` be merged?" — these are the right questions to ask before implementing.

**Weaknesses:**
- **24 nodes is excessive.** The graph diagram has so many nodes that it loses explanatory power — you need the node-by-node mapping table to understand it, which defeats the purpose of a visual graph.
- **`emit_*` nodes are trivial wrappers.** `emit_region` is 10 lines that construct a `PlannerDecision(action="ask_user", ...)`. This is not worth its own node. The predicate (`g_region`) can return the decision directly.
- **Checkpoint overhead is real.** 15+ node hops per iteration means 15+ `PostgresSaver` writes. The mitigation ("use `add_edge` for static chains") helps for the `c_*` corrector chain but not for the gate chain, which is conditional.
- **`dispatch` node is redundant.** It's described as "read-only; logs + routes" but `route_after_plan` already does routing. Adding a node just for logging is unnecessary — logging can happen in the last corrector or in the action nodes.
- **The corrector chain is too granular.** 5 separate corrector nodes (`c_target_decompose`, `c_redirect_derived`, `c_redirect_web`, `c_search_cap`, `c_ask_cap`) for sequential corrections that always run in order. These should be one `decision_policy` node (as in 5.4) or at most 2 (normalize + retry).

**Verdict:** Best naming convention and predicate/emit testing pattern, but fatally over-granular. The correct approach is to adopt its naming convention and predicate separation for the gate nodes, but bundle the correctors.

### 4.5 Proposal qwen — Simplest but Incomplete

**Strengths:**
- **Lowest migration risk.** Phase 1 (extract `pre_plan`) is the smallest behavior change. `plan_node` stays as coordinator initially. Tests pass unchanged.
- **Node count is minimal.** 9 total nodes — a visible improvement over 8 without becoming complex.
- **Principles are sound.** "Graph = control flow, node = work," "One node, one concern," "Mermaid = truth." These are good design principles.
- **Benefits table is concrete.** "plan_node size: 350 → 50", "Routing conditions visible: 1 → 10+."

**Weaknesses:**
- **`pre_plan` is a mini-monolith.** ~80 lines of guards with 10 conditional branches. The diagram shows 7 outgoing edges from `pre_plan`, but you still need to read the code to understand priority order. This solves the "graph doesn't match behavior" problem only partially.
- **Routing function mutation problem is acknowledged but not resolved.** The proposal says redirects belong in `route_after_plan` but then admits "routing functions return a string, not state updates." The mitigation ("use a thin `post_plan` node") is treated as optional. This is a critical design gap — if redirects can't mutate `decision` in the routing function, the whole redirect strategy fails.
- **`acquire_blocked → plan` and `acquire → plan` create sub-loops.** These nodes return to `pre_plan` (via the loop-back change), but the proposal says they return to `plan`. This is inconsistent. If they return to `plan`, they skip the guards. If they return to `pre_plan`, they re-run guards unnecessarily.
- **No explicit `llm_failed` state field.** Same issue as 5.4. The `_adjust_calculation_decision` guard needs to know if the LLM failed.
- **Future extensibility is poor.** Adding a new guard means editing `pre_plan`'s conditional chain — exactly the problem we're trying to solve.

**Verdict:** Good starting point for a conservative migration, but the `pre_plan` node and unresolved routing function issue make it incomplete as a final design.

---

## 5. Ranking

| Rank | Proposal | Score | Rationale |
|---|---|---|---|
| **1** | **5.5** | Best overall | Most thorough analysis, best test design, helper-first migration is safest, ADR format is production-ready. Extra granularity (retry_gate, maybe_calculate) is justified. |
| **2** | **5.4** | Best balance | Right-sized node count, clean `tick` loop target, intentional `decision_policy` bundling. Weakest on `llm_failed` state handling. |
| **3** | **dickpic** | Good ideas, flawed execution | Excellent edge case analysis and line-level mapping. `pipeline_continue` flag and bundled `enforce_policy` are significant flaws. |
| **4** | **qwen** | Good start, incomplete | Lowest migration risk, but `pre_plan` is a mini-monolith and routing function mutation is unresolved. |
| **5** | **opus** | Over-engineered | Brilliant naming and predicate/emit pattern, but 24 nodes is excessive. `emit_*` nodes are trivial wrappers. |

---

## 6. Recommended Solution: Hybrid of 5.5 + 5.4 + opus

No single proposal is perfect. The best implementation combines the strongest elements of each:

### 6.1 Adopt 5.5's migration strategy

**Helper-first extraction (5.5 Step 1) is non-negotiable.** Before changing graph topology:

1. Extract pure helpers that mirror future node boundaries.
2. Call them from `plan_node` in the current order.
3. Get all tests green.
4. THEN change graph topology.

This is the single most important risk mitigation. Every proposal that skips this step is gambling with the planner's hot path.

### 6.2 Adopt 5.5's node granularity for gates and policies

The target graph should have these nodes (named using opus's convention where applicable):

```
START → g_iter → prepare_schema → {g_region → ask_region | g_currency → ask_currency}
       → g_calc_caps → acquire → {plan_llm | emit_acq | emit_auto_finish}
       → normalize_decision → retry_gate → maybe_calculate → {search | ask_user | calculate | reflect | finish}
```

Specifically:

| Node | Source | Why |
|---|---|---|
| `g_iter` | 5.4's `tick` | Clean name, single responsibility (iteration + terminal checks). |
| `prepare_schema` | 5.5 | Owns decompositions, recipes, schema composition. Pure enrichment. |
| `g_region` / `g_currency` | 5.5's `require_region` / `require_currency` | Separate nodes for separate bootstrap questions. Testable independently. |
| `g_calc_caps` | 5.5 | Calculator cap and success checks. Terminal guards. |
| `acquire` | All proposals agree | Deterministic acquisition task selection. |
| `plan_llm` | All proposals agree | LLM-only node. ~40 lines. |
| `normalize_decision` | 5.5 | Derived redirects, web redirects, post-LLM decomposition. |
| `retry_gate` | 5.5 | Per-field retry caps. Separate from normalization because retry is a different concern. |
| `maybe_calculate` | 5.5 | Calculator routing. Replaces hidden `_adjust_calculation_decision()`. |

### 6.3 Adopt opus's naming convention

Use `g_*` for gates, `c_*` for correctors. This is self-documenting and makes the graph readable without a legend:

- `g_iter` (not `tick` or `enter_iteration`)
- `g_region`, `g_currency`, `g_calc_caps`
- `c_normalize` (not `normalize_decision`)
- `c_retry` (not `retry_gate`)

### 6.4 Adopt opus's `llm_failed` state field

Add `llm_failed: bool` to `State`. Written by `plan_llm`, read by `maybe_calculate` to guard `_adjust_calculation_decision`. This is a transient flag cleared on iteration entry.

### 6.5 Reject opus's emit nodes

Do NOT create separate `emit_region`, `emit_currency`, `emit_calc_abort`, etc. nodes. The gate nodes can produce decisions directly. The predicate/emit separation is over-engineering for 5-10 line decision constructors.

### 6.6 Reject dickpic's `pipeline_continue` flag

Do NOT add synthetic control-flow booleans to state. Use LangGraph's natural routing: if a gate produces a decision, route to the corrector chain; if not, route to the next gate.

### 6.7 Reject qwen's routing-function redirects

Do NOT put redirects in `route_after_plan`. LangGraph routing functions cannot mutate state. Use a `post_plan` node (which is `normalize_decision` + `retry_gate` + `maybe_calculate` in the hybrid design).

### 6.8 Final target graph

```mermaid
flowchart TD
    START([START]) --> g_iter[g_iter]

    g_iter -->|aborted / max_iters| finish[finish]
    g_iter -->|continue| prepare_schema[prepare_schema]

    prepare_schema --> g_region[g_region]

    g_region -->|missing| ask_region[ask_region] --> ask_user[ask_user]
    g_region -->|present| g_currency[g_currency]

    g_currency -->|missing| ask_currency[ask_currency] --> ask_user
    g_currency -->|present| g_calc_caps[g_calc_caps]

    g_calc_caps -->|cap reached / success| finish
    g_calc_caps -->|continue| acquire[acquire]

    acquire -->|task found| c_normalize[c_normalize]
    acquire -->|auto-finish| finish
    acquire -->|LLM needed| plan_llm[plan_llm] --> c_normalize

    c_normalize --> c_retry[c_retry]
    c_retry --> maybe_calculate[maybe_calculate]

    maybe_calculate -->|calculate| calculate[calculate]
    maybe_calculate -->|search| search[search]
    maybe_calculate -->|ask_user| ask_user
    maybe_calculate -->|reflect| reflect[reflect]
    maybe_calculate -->|finish| finish

    search -->|hits| observe[observe] --> g_iter
    search -->|no hits| g_iter
    calculate --> g_iter
    ask_user --> observe_user[observe_user] --> g_iter
    reflect --> g_iter
    finish --> END([END])
```

### 6.9 Migration order

| Phase | Action | Risk | Tests |
|---|---|---|---|
| **1** | Extract pure helpers from `plan_node`. Call them in current order. | Very low | All existing tests pass unchanged. |
| **2** | Add `g_iter` node. Change `START → plan` to `START → g_iter → plan`. Remove iteration logic from `plan_node`. | Low | Add tests for `g_iter`. Existing `plan_node` tests still pass. |
| **3** | Add `prepare_schema` + `g_region` + `g_currency` + `ask_region` + `ask_currency`. Wire conditional edges. Remove from `plan_node`. | Medium | Add tests per gate. `plan_node` shrinks. |
| **4** | Add `g_calc_caps` + `acquire`. Remove calculator/acquisition from `plan_node`. | Medium | Add tests for calc caps and acquisition routing. |
| **5** | Slim `plan_node` to `plan_llm` (LLM call only). | Low | `plan_node` tests become `plan_llm` tests focused on prompt + structured output. |
| **6** | Add `c_normalize` + `c_retry` + `maybe_calculate`. Remove redirects from `plan_llm`. | Medium | Add tests per corrector. Integration tests verify end-to-end behavior. |
| **7** | Update `current-graph.md`, rename functions, clean up dead code. | Very low | Full test suite + lint. |

Each phase ships green tests. No phase changes behavior. The planner remains functional after every phase.

---

## 7. Summary

The core insight all proposals share is correct: **`plan_node` is a monolithic policy engine that hides its routing logic behind early returns.** The graph diagram is a lie. The fix is to hoist deterministic orchestration to graph level while keeping business logic in helpers and LLM planning small.

**5.5 is the best single proposal** because of its helper-first migration strategy, explicit state analysis, and justified granularity (retry_gate, maybe_calculate). **5.4 is the best complement** because of its right-sized node count and clean `tick` loop target. **opus contributes the naming convention and `llm_failed` state field.** **dickpic contributes the edge case analysis.** **qwen contributes the conservative migration philosophy.**

The hybrid design above combines all five strengths while rejecting their individual weaknesses: no synthetic state flags, no trivial emit nodes, no routing-function mutations, no mini-monoliths, and no over-granular corrector chains.
