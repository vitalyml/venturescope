# Planner Graph Refactoring — Proposal Ranked Evaluation

> **Author:** Sisyphus  
> **Date:** 2026-05-15  
> **Scope:** Ranked analysis of 5 proposals in `docs/planner-graph-ref/proposals/` for decomposing the monolithic `plan_node()` (~347 lines in `src/venturescope/planner/agent.py:846`) into an explicit planner subgraph.

---

## The Problem (all proposals agree)

`plan_node()` at `agent.py:846` is a ~347-line monolithic switchboard that does **17+ distinct things** in one function — iteration ticking, abort guards, region/currency prerequisite questions, proactive decomposition, schema composition, calculator routing, acquisition task selection, auto-finish detection, LLM structured-output call, post-LLM decomposition generation, derived-field redirects, web-field redirects, search caps, ask-user caps, calculator-adjust, book-keeping, event logging. Only one job — the LLM structured call — is genuinely "planning."

The graph diagram in `current-graph.md` shows `plan` with 5 outgoing edges, but that's a lie: all real routing is hidden as `if`/`return` blocks inside the function. The result is hard testing, hidden policy ordering, and a high cost for adding new gates.

All 5 proposals share the same core direction — hoist deterministic policy into graph nodes + edges — but differ in granularity, routing mechanism, and migration approach.

---

## Ranking (best → worst)

### 🥇 1. 5.4-proposal — **Recommended (best balance)**

| Aspect | Assessment |
|---|---|
| Nodes proposed | **6** — tick, bootstrap_gate, prepare_context, acquisition_gate, llm_plan_node, decision_policy |
| Post-LLM handling | Single `decision_policy` node |
| Routing mechanism | Conditional edges (LangGraph-native) |
| Granularity | Goldilocks — enough nodes for graph truth without over-fragmenting |

**Good:**
- **Best naming scheme in the set.** Each node name maps 1:1 to a single lifecycle concern. You can read the graph and understand policy ordering.
- **Best anti-pattern warnings.** The only proposal that explicitly prevents: (1) state mutation in edge functions, (2) iteration increment in multiple gates, (3) over-splitting policy rules into individual nodes, (4) moving interrupts into gates. These are the most likely failure modes of this refactoring.
- **Goldilocks granularity.** 6 new nodes is enough to make the graph truthful without over-fragmenting. A 15+ node graph (opus) adds checkpointer overhead without proportionate benefit.
- **Staged migration with clear ordering.** 6 stages from `tick` (lowest risk/least checkpoint churn) → `decision_policy` (highest risk). Each stage ships independently.
- **Best test seam analysis.** Specific about which test file targets which new node.
- **"deterministic orchestration belongs in graph phases; business logic stays in helpers; LLM planning stays small"** — captures the philosophy perfectly.

**Bad:**
- `acquisition_gate` still does moderately heavy lifting (calc-routing + acquisition selection + auto-finish in one node). Could justify splitting `acquisition_gate` into `acquisition_gate` + `auto_finish_gate` if that proves independently testable.
- Not explicit about LLM failure handling edge case (what happens when `llm_plan_node` fails and `decision_policy` rewrites finish→reflect?).
- No `decision_origin` state field — relies on implicit tracking.
- Could benefit from 5.5's detailed consequence documentation in its own text.

**Verdict: Adopt with borrowings from 5.5 and opus (see combined recommendation below).**

---

### 🥈 2. 5.5-proposal

| Aspect | Assessment |
|---|---|
| Nodes proposed | **8** — enter_iteration, prepare_schema, require_region, require_currency, acquisition_gate, plan, normalize_decision, retry_gate, maybe_calculate |
| Post-LLM handling | 3 nodes (normalize_decision → retry_gate → maybe_calculate) |
| Routing mechanism | Conditional edges |
| Granularity | Medium-fine |

**Good:**
- **Most thorough analysis of each concern.** The "Node responsibility split" section (B) is the clearest concern-by-concern breakdown of any proposal.
- **Best treatment of state changes.** Recommends `decision_origin: Literal["deterministic", "llm", "llm_error"]` — cleaner than opus's bare `llm_failed: bool` because it captures the *source* of the decision, not just whether LLM crashed.
- **Excellent negative-consequence documentation.** "More nodes and edges", "More state handoff discipline", "Migration risk", "Potential checkpoint compatibility" — all called out explicitly. This raises confidence that the author has thought about real-world costs.
- **Strongest non-goals section.** Clear what NOT to do.
- **`maybe_calculate`** as a separate node is well-justified: finish↔calculate rewrite is semantically different from field redirects and retry caps.
- **Comprehensive test migration plan** — per-node mapping of existing tests.

**Bad:**
- **Separate `require_region` and `require_currency` nodes.** Adds 2 nodes for a single bootstrap gate. 5.4's single `bootstrap_gate` is sufficient; the region-first vs currency-first ordering belongs in edge predicates, not separate nodes.
- **8 nodes is at the high end of acceptable** — post-LLM handling split into 3 nodes makes the corrector chain longer than needed.
- Migration plan calls for extracting ALL helper functions simultaneously in Step 1 — risk of a large PR, whereas 5.4's sequential stage-by-stage is safer.
- Graph diagram is the most cluttered of the "medium granularity" proposals.

**Verdict: Excellent analysis depth, but over-split on bootstrap gates and post-LLM handling. Use as reference for consequence documentation and state design.**

---

### 🥉 3. opus-proposal

| Aspect | Assessment |
|---|---|
| Nodes proposed | **15+** — g_iter_cap, g_region, emit_region, g_currency, emit_currency, enrich_schema, g_calc_caps, emit_calc_abort, emit_calc_done, acquire, plan_llm, c_target_decompose, c_redirect_derived, c_redirect_web, c_search_cap, c_ask_cap, c_calc_adjust, dispatch |
| Post-LLM handling | 6 sequential corrector nodes |
| Routing mechanism | Conditional edges + straight `add_edge` chain for correctors |
| Granularity | Finest |

**Good:**
- **Best naming convention.** `g_*` for gates (deterministic, may emit a decision), `c_*` for correctors (mutate existing decision), `enrich` for pure state prep, `dispatch` for routing. Instant semantic clarity.
- **Splits predicates from emitters** (e.g., `g_region` checks, `emit_region` creates decision) — this is excellent for testability: you can test the gate predicate without constructing a PlannerDecision.
- **Purest SRP.** Every node does exactly one thing. No exceptions.
- **Clever use of `add_edge` for correctors.** Since correctors are strictly sequential (no branching), they can use straight edges rather than conditional edges — avoids the cost of predicate evaluation for each corrector while making the chain explicit in code.
- **Best routing-rules-as-code sketch.** The `route_after_*` predicate examples are the most concrete.
- **Three-step migration** is practical and well-bounded (extract helpers → hoist gates → hoist correctors).

**Bad:**
- **Most nodes of any proposal by far.** 15+ nodes per iteration means 15+ checkpointer state writes per pass through the planner. Under `PostgresSaver`, each write is a DB round-trip. The cumulative latency impact is not negligible — potentially 100-300ms per iteration just for checkpoints.
- **The corrector chain uses `add_edge`**, which means you CANNOT inspect intermediate states at each corrector in LangGraph Studio (no branching = no way to pause at intermediate corrector). This defeats the debugging advantage of fine-grained nodes.
- **`g_region` + `emit_region` (and `g_currency` + `emit_currency`)** doubles node count for bootstrap vs 5.4's single `bootstrap_gate`. The testing benefit is marginal — `_needs_region_question()` is already a testable pure function.
- **Graph diagram is overwhelming.** 15+ boxes with 20+ edges is harder to maintain mentally than the current 8-box diagram.
- `g_calc_caps` branching to 3 destinations (`emit_calc_abort` / `emit_calc_done` / `acquire`) could be a single node.

**Verdict: Architecturally elegant but over-engineered for the problem. The checkpointer write cost per iteration is a real concern. Cherry-pick the naming convention (`g_*`, `c_*`) and the predicate/emitter separation for internal code structure, but don't adopt the full 15-node graph.**

---

### 4. dickpic-proposal

| Aspect | Assessment |
|---|---|
| Nodes proposed | **6** — check_guards, check_prerequisites, prepare_schema, acquire_or_llm, llm_plan, enforce_policy |
| Post-LLM handling | Single `enforce_policy` node |
| Routing mechanism | `pipeline_continue: bool` state flag (chain-of-responsibility) |
| Granularity | Medium (matches 5.4) |

**Good:**
- Same number of nodes as 5.4 — right order of magnitude.
- `acquire_or_llm` as a branching node is a clean design: "do we need the LLM this iteration or not?" is a real decision point.
- Clear Phase 1→2→3 migration path.
- Good edge-case table (LLM fails, multiple pipeline nodes conflicting, etc.).
- Acknowledges that `enforce_policy` is still ~60-80 lines — honest about remaining complexity.

**Bad:**
- **`pipeline_continue: bool` is an anti-pattern.** It's a manually-implemented continuation signal that duplicates LangGraph's native edge-routing. Instead of returning a state flag and checking it in a single conditional edge, you'd be better off with explicit edge predicates. This adds indirection without leverage.
- **`check_guards` mixes iteration ticking with calculator status.** Calculator cap and calculator success are different lifecycle phases from iteration caps — they belong after schema preparation, not before.
- **`enforce_policy` resembles plan_node-lite.** At 60-80 lines it's still the second-largest node. 5.4's `decision_policy` faces the same issue but at least 5.4 acknowledges the trade-off explicitly.
- No discussion of checkpoint compatibility.
- No test migration plan.

**Verdict: Right number of nodes, but `pipeline_continue` is a wrong abstraction. Would need significant rework to bring it in line with LangGraph idioms. If the pipeline mechanism were replaced with proper conditional edges, this would be close to 5.4.**

---

### 5. qwen-proposal

| Aspect | Assessment |
|---|---|
| Nodes proposed | **4-5** — pre_plan, ask_region, ask_currency, acquire, acquire_blocked, plan |
| Post-LLM handling | In routing functions (`route_after_plan`) |
| Routing mechanism | Conditional edges + routing function redirects |
| Granularity | Coarsest |

**Good:**
- **Smallest diff from current code.** Fewest new nodes, most conservative change.
- Philosophically clean to put redirect logic in routing functions (routing = choosing next node).

**Bad:**
- **Post-LLM redirects can't mutate state in LangGraph.** The proposal *itself* admits this, and the fix (a `post_plan` node) adds back the complexity the proposal was trying to avoid. Routing functions in LangGraph return a string, not state. Moving caps/rewrites to routing functions means you either: (a) can't record the redirected decision, or (b) need a `post_plan` node anyway.
- **`pre_plan` is an 80+ line catch-all** that merges iteration ticking, abort checks, region/currency gating, calculator routing, and acquisition dispatch into one node. This is just a smaller `plan_node` — it doesn't fix the fundamental problem of hidden policy ordering.
- **No discussion of test migration or checkpoint compatibility.**
- Routing functions doing business logic violates the principle "edges should be simple predicates" — at minimum a `post_plan` node is needed.
- LLM failure handling not addressed.

**Verdict: A tempting "minimum change" path, but the routing-function state-mutation problem makes this infeasible as proposed. Would converge toward 5.4 if the routing redirects were moved into a proper node.**

---

## Cross-Cutting Comparison

| Dimension | dickpic | 5.4 | 5.5 | opus | qwen |
|---|---|---|---|---|---|
| **New nodes** | 6 | 6 | 8 | 15+ | 4-5 |
| **Checkpointer writes/iteration** | 6-7 | 6-7 | 8-9 | 15-17 | 4-6 |
| **Post-LLM handling** | `enforce_policy` | `decision_policy` | 3 nodes | 6 correctors | routing fn (broken) |
| **Bootstrap gating** | in check_guards | bootstrap_gate | 2 nodes | 4 nodes | in pre_plan |
| **Anti-pattern warnings** | minimal | **excellent** | good | good | none |
| **Route mechanism** | pipeline_continue flag | conditional edges | conditional edges | cond + straight edges | conditional edges + routing fns |
| **Checkpoint concern** | not discussed | not discussed | **addressed** | not discussed | addressed |
| **Test migration** | not discussed | **covered** | covered | covered | not discussed |
| **LLM failure handling** | covered (edge-case table) | implicit | covered | **excellent** | not discussed |
| **State additions** | pipeline_continue | none explicit | decision_origin | llm_failed | none explicit |

---

## Combined Recommendation

**Adopt 5.4's structure** (tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan_node → decision_policy) as the target graph shape, **enriched with selected elements from 5.5 and opus**:

### Target Graph Shape

```mermaid
flowchart TD
    START --> tick
    tick -->|continue| bootstrap_gate
    tick -->|terminal| finish

    bootstrap_gate -->|needs region/currency| ask_user
    bootstrap_gate -->|ready| prepare_context

    prepare_context --> acquisition_gate
    acquisition_gate -->|deterministic decision| decision_policy
    acquisition_gate -->|needs LLM| llm_plan

    llm_plan --> decision_policy

    decision_policy -->|search| search
    decision_policy -->|ask_user| ask_user
    decision_policy -->|reflect| reflect
    decision_policy -->|calculate| calculate
    decision_policy -->|finish| finish

    search -->|last_observation| observe
    search -->|no observation| tick
    observe --> tick
    calculate --> tick
    reflect --> tick
    ask_user --> observe_user
    observe_user --> tick
    finish --> END
```

### Borrowed Elements

| Element | Source | Why |
|---|---|---|
| `decision_origin: Literal["deterministic", "llm", "llm_error"]` | 5.5 | Cleaner than bare `llm_failed: bool`. Lets `decision_policy` know whether to block finish→reflect redirect. |
| Standard `decision_origin` write table per node | 5.5 | Prevents regressions during migration. |
| `g_*`/`c_*` naming convention in internal comments/code | opus | Instant semantic clarity even inside node functions, without requiring graph-level node name changes. |
| Predicate/emitter separation for region/currency | opus | Keep `_needs_region_question()` (testable predicate) separate from decision construction (one-liner in `bootstrap_gate`). No need for separate graph nodes. |
| Negative-consequence documentation in the ADR | 5.5 | Must call out: more node hops, checkpoint overhead, migration risk, state handoff discipline. |
| `add_edge` for the corrector chain inside `decision_policy` | opus | Internal to the node — the sequential correctors (derived redirect → web redirect → search cap → ask cap → calc adjust) follow each other in strict order inside `decision_policy` without intermediate checkpointer writes. |
| Avoid `pipeline_continue` flag | opus/dickpic negative | Use native LangGraph conditional edges, not a manual continuation signal. |

### Migration Order (from 5.4)

1. **Extract `tick`** — iteration increment + abort/max_iters short-circuit. Safest first step, minimal checkpoint churn.
2. **Extract `bootstrap_gate`** — region/currency prerequisite gating. Preserves interrupt behavior.
3. **Extract `prepare_context`** — proactive decomposition + schema composition + recipe building.
4. **Extract `acquisition_gate`** — deterministic calc and acquisition routing before LLM. Highest-value extraction.
5. **Slim to `llm_plan_node()`** — prompt construction + LLM structured call + LLM failure fallback only.
6. **Extract `decision_policy`** — post-LLM redirects, retry caps, calc-adjust, logging. Last because it depends on all prior nodes being stable.

Each stage ships independently. After stage 1, the graph has a `tick` node but `plan_node()` still exists. After stage 6, `plan_node()` is deleted.

### Key Rules (from 5.4)

1. **No state mutation in edge functions** — edges inspect and route only. Nodes own mutations.
2. **Only `tick` increments `iterations`** — otherwise attempt tracking in `run_planner_step()` drifts.
3. **One `decision_policy` node is enough** — don't split into 6+ corrector nodes (opus path). Keep internal sequential ordering within the node.
4. **`ask_user` remains the only interrupt node** — gate nodes create decisions, not pauses.
5. **Outer orchestration stays unchanged** — `run_planner_step()` bootstrap/resume contract, `PlannerDecision` action names, and planner thread namespacing are preserved.

### What Not to Do

- ❌ Do **not** adopt qwen's routing-function redirects (can't mutate state).
- ❌ Do **not** adopt dickpic's `pipeline_continue` flag (just use edges).
- ❌ Do **not** fully adopt opus's 15+ node graph (checkpointer overhead per iteration).
- ❌ Do **not** keep the current monolith (the whole point of this exercise).

### Why Not "Just Refactor Helper Functions"?

All proposals agree on this: extracting helper functions without changing graph topology is necessary but insufficient. The current `route_after_plan` reads `decision.action` and routes accordingly — it has no visibility into the policy decisions made inside `plan_node()`. Without graph-level nodes, LangGraph Studio traces still show one opaque "plan" node per iteration, and new policy still means adding `if`/`return` blocks to the monolith. The graph topology change is the point.

---

## Conclusion

**Adopt [5.4-proposal.md](./proposals/5.4-proposal.md) as the primary blueprint**, augmenting it with:
- `decision_origin` state field from [5.5-proposal.md](./proposals/5.5-proposal.md)
- `g_*`/`c_*` internal naming and predicate/emitter separation from [opus-proposal.md](./proposals/opus-proposal.md)
- Negative-consequence documentation from 5.5 for the ADR

This combination gives the best trade-off between graph truthfulness (6 nodes, not 1), checkpointer cost (6-7 writes per iteration, not 15+), migration safety (6 staged steps), and long-term maintainability (each node has a single concern with explicit routing).
