# Planner Graph Refactor Proposals — Ranged Analysis

**Reviewer:** Sisyphus (claude-opus-4.7)
**Date:** 2026-05-15
**Scope:** Five refactor proposals for the planner subgraph in `src/venturescope/planner/agent.py`, all targeting the monolithic ~350-line `plan_node()` (lines 846–1192).

## Evaluation Criteria

All five proposals agree on the diagnosis: `plan_node()` is a hidden policy engine masquerading as one graph node, the Mermaid diagram lies about real control flow, and policies are coupled inside a megafunction. They diverge on how aggressively to fan that logic out into graph topology. I rank them along five axes:

1. **Diagram fidelity** — does the new graph actually describe runtime control flow?
2. **Granularity discipline** — does it avoid both "still a megafunction" and "every `if` becomes a node"?
3. **LangGraph alignment** — does it respect that conditional edges are side-effect-free, nodes own mutation, interrupts stay at one surface, and every node hop is a checkpointer write?
4. **Migration safety** — staged, behavior-preserving, recoverable; existing tests survive each step.
5. **Operational cost** — checkpoint write amplification, state-surface growth, test-rewrite burden.

A proposal that wins on (1)+(2)+(3) but loses (4) is dangerous on a hot path. A proposal that wins on (4) but loses (3) ages badly.

---

## Ranking (best → worst)

### 1. [5.4-proposal.md](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/docs/planner-graph-ref/proposals/5.4-proposal.md) — **Best overall**

**Target shape:** 6 new graph stages — `tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan → decision_policy → action node → tick`.

**Strengths:**
- Explicitly names the two failure modes a refactor of this size must avoid, and codes for both: *"Do not turn every policy rule into a node"* and *"Do not move state mutation into edge functions."* These are the actual production-grade constraints.
- Consolidates all post-LLM corrections (derived-redirect, premature-ask redirect, search-cap fallback, ask-user-cap fallback, `_adjust_calculation_decision`) into **one** `decision_policy` node. This is correct: those rewrites are sequential mutations of the same `decision` field — they want a straight pipeline, not 5 separate checkpoint write points.
- Pre-LLM acquisition routing collapses into **one** `acquisition_gate` instead of multiple gate nodes. Calculator cap, calc-success, blocked-calc acquisition, generic acquisition, auto-finish all live together because they share the precondition "did deterministic logic already decide?" and they all converge on the same exit.
- Migration order is concrete and each stage is independently shippable: `tick` first (smallest possible seam), then bootstrap, prepare_context, acquisition_gate, slim `llm_plan`, then `decision_policy` last. Each stage preserves checkpoint compatibility.
- Recognizes that **`ask_user` must remain the single interrupting node**. Several other proposals drift on this.

**Weaknesses:**
- Less detail than 5.5 on state-field additions (no explicit `llm_failed` flag handling, where multiple proposals correctly identify this gap).
- The Mermaid diagram is correct but doesn't show the "decision already set, skip LLM" path from `acquisition_gate → decision_policy` as clearly as the prose does — a reader of the diagram alone might think `acquisition_gate` always falls through to `llm_plan`.
- No explicit test-migration mapping (5.5 lists which existing tests move where).

**Why it leads:** Best balance of diagram honesty, granularity discipline, and migration realism. The explicit anti-patterns section ("do not increment iterations in every gate", "do not turn every rule into a node", "do not move interrupts into policy gates") shows the author internalized why the *previous* monolith happened — many "decompose everything" refactors fail because they over-correct.

---

### 2. [5.5-proposal.md](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/docs/planner-graph-ref/proposals/5.5-proposal.md) — **Strong runner-up; best documentation discipline**

**Target shape:** 9 nodes — `enter_iteration → prepare_schema → (require_region | require_currency) → acquisition_gate → plan → normalize_decision → retry_gate → maybe_calculate → action`.

**Strengths:**
- ADR-grade structure (Status, Context, Decision, Consequences, Non-goals, Migration plan, Tests-to-update). This is the format this change deserves given how central `plan_node` is.
- **Best migration discipline:** Step 1 explicitly extracts pure helper functions *without touching graph topology first* (`_enter_iteration`, `_prepare_schema`, `_region_decision`, `_currency_decision`, `_acquisition_decision`, `_normalize_decision`, `_apply_retry_policy`, `_apply_calculator_policy`). This is the safest possible first commit — zero graph change, all unit-testable, existing tests pass unchanged. 5.4's Stage 1 (`tick` first) is also good but mixes graph change with logic extraction.
- Correctly identifies the **`llm_failed` flag** as a necessary state addition so `maybe_calculate` can preserve the current safeguard (failed LLM → finish, not redirect to reflect-then-fail-again). 5.4 misses this detail.
- Splits region and currency into **separate nodes** (`require_region` / `require_currency`). Slightly noisier than 5.4's combined `bootstrap_gate`, but makes the per-field retry cap visible in the graph. Defensible.
- Splits post-LLM corrections into three nodes: `normalize_decision`, `retry_gate`, `maybe_calculate`. This is more granular than 5.4's single `decision_policy` but each split is **principled by category**: normalization (semantic correctness) vs retry policy (cap enforcement) vs calculator policy (action rewriting). Each could be tested independently.
- Explicit "Tests to update or add" section maps existing assertions in `tests/planner/test_planner_decisions.py` onto new node ownership.
- Explicit non-goals ("do not move planner logic into outer conversation graph") protect against scope creep.

**Weaknesses:**
- 9 nodes is ~50% more than 5.4. Each extra node is a `PostgresSaver` write per iteration. On a hot path this is measurable but not catastrophic (gates are deterministic, cheap, and the LLM call dominates wall time).
- Splitting `normalize_decision` / `retry_gate` / `maybe_calculate` is correct in principle but the three nodes form a straight `add_edge` chain with no branching — they could collapse into one `decision_policy` node (5.4's approach) without losing testability if helpers are pure.
- `require_region` and `require_currency` as separate nodes is a slight over-split; they share the exact same pattern (deterministic ask, retry cap, single field).

**Why second:** Better documentation and migration discipline than 5.4, weaker granularity discipline. If forced to choose between 5.4's pragmatic granularity and 5.5's ADR rigor, take 5.4's shape but adopt 5.5's documentation conventions and migration sequencing. They are not in conflict — they converge on the same architecture.

---

### 3. [dickpic-proposal.md](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/docs/planner-graph-ref/proposals/dickpic-proposal.md) — **Clean conceptually, awkward in LangGraph**

**Target shape:** 5 pipeline nodes + 1 branching node + 1 dispatcher — `check_guards → check_prerequisites → prepare_schema → acquire_or_llm → (llm_plan → enforce_policy) | (route_decision) → action`.

**Strengths:**
- Clearest **conceptual model**: every pipeline node either produces a decision (`pipeline_continue=False`) or passes through (`pipeline_continue=True`). This is the chain-of-responsibility pattern from classic OO design, well-documented and easy to reason about.
- Single `enforce_policy` node consolidates all post-LLM corrections — agrees with 5.4 against 5.5 on the right granularity.
- Distinguishes "proactive logic" (`acquire_or_llm` chooses decision before LLM) from "corrective logic" (`enforce_policy` corrects after LLM). This is a cleaner mental model than 5.5's three-node post-LLM chain.
- Concrete table mapping line ranges in current `plan_node` to new nodes — useful for the implementer.

**Weaknesses:**
- Introduces a new state field `pipeline_continue: bool` that exists **only to route between pipeline nodes**. This is a workaround for the fact that LangGraph routing functions return strings; a node either branches via `add_conditional_edges` or doesn't, and there's no native "fall through if no decision" primitive. The flag works but it pollutes the state surface with a transient routing artifact.
- The proposal's "chain-of-responsibility" framing is JVM-/Spring-flavored. LangGraph idiom would express the same idea with explicit conditional edges checking `state["decision"] is None` (which 5.4 and opus-proposal both do directly). The `pipeline_continue` bool is redundant with `decision is None`.
- Every re-entry returns to `check_guards`, which then runs `check_prerequisites` and `prepare_schema` on every iteration. 5.4's `tick` is purely iteration-bookkeeping and pushes prep work to a separate node — this is cheaper because `prepare_context` (5.4) can be skipped on iterations where nothing changed. dickpic's `prepare_schema` always runs.
- "DIC/PlC" acronym is a distraction in what should be a serious architectural document. Doesn't affect the technical content but signals less rigor than 5.4/5.5.

**Why third:** The conceptual decomposition is correct and the granularity is right (close to 5.4). The implementation strategy via a `pipeline_continue` flag is an unnecessary indirection that LangGraph doesn't need. Take the granularity, drop the flag, use direct `decision is None` predicates in conditional edges — and you're at 5.4.

---

### 4. [opus-proposal.md](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/docs/planner-graph-ref/proposals/opus-proposal.md) — **Over-decomposed; commits the anti-pattern 5.4 warns about**

**Target shape:** ~16–20 nodes — `g_iter_cap`, `g_region`, `emit_region`, `g_currency`, `emit_currency`, `enrich`, `g_calc_caps`, `emit_calc_abort`, `emit_calc_done`, `acquire`, `emit_acq`, `emit_auto_finish`, `plan_llm`, `c_target_decompose`, `c_redirect_derived`, `c_redirect_web`, `c_search_cap`, `c_ask_cap`, `c_calc_adjust`, `dispatch`.

**Strengths:**
- The most **diagram-faithful** of the five: every policy rule in current `plan_node` shows up as a separate node, so reading the Mermaid graph genuinely tells you what the planner does.
- Strong principle statement: *"If a piece of `plan_node` is a deterministic policy that decides 'do X now and skip LLM', it belongs on the graph as a node + edge — not inside `plan_node` as an `if` block."*
- Three-step migration story is sound (helpers first, then gates, then correctors).
- Clean naming convention: `g_*` for gates, `c_*` for correctors, `emit_*` for decision emitters. Disciplined.
- Open-questions section is honest — flags the trade-off between `enrich` always running vs being skippable, and asks whether `acquire` should split further.

**Weaknesses:**
- **Commits exactly the anti-pattern 5.4 explicitly warns against**: every corrector is its own node. `c_target_decompose → c_redirect_derived → c_redirect_web → c_search_cap → c_ask_cap → c_calc_adjust` is six checkpoint writes per LLM iteration to do work that is six lines of straight-line code. The author even admits this: *"More node-to-node hops per iteration. Today: 1 node call. After: up to 10. Each hop is a checkpointer write under the postgres `PostgresSaver`. Likely measurable but small."* "Likely measurable but small" on a path that runs every conversation turn is hand-waving.
- Splits predicates from emitters (`g_region` decides, `emit_region` emits) — this is one node too far. The predicate is one line; combining them into a single node loses nothing.
- 16+ nodes on a graph that exists to clarify a 7-action LLM loop is going to be *less* readable than 6–9 nodes, not more. The Mermaid diagram in §3 is already dense enough that it scrolls.
- The mitigation ("allow LangGraph to batch by using `add_edge` not `add_conditional_edges` wherever the next node is statically known") is correct but only partially helps — `PostgresSaver` writes happen per node, not per conditional edge.
- Helper extraction in Step 1 is good, but Steps 2–3 are aggressive and the author acknowledges medium-risk graph rewiring on a hot path.

**Why fourth:** Wins the diagram-fidelity axis decisively but loses granularity discipline. The 5.4 author would call this "graph noise." On a code base where every iteration triggers a `PostgresSaver` write per node and the planner is reentered on every conversation turn, 10 hops per iteration is a real operational concern, not a theoretical one. The right response to "every policy needs a node" is "every *kind* of policy needs a node" — which is what 5.4 and dickpic land on.

---

### 5. [qwen-proposal.md](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/docs/planner-graph-ref/proposals/qwen-proposal.md) — **Internally inconsistent; partially re-monolithizes the problem**

**Target shape:** `pre_plan` (mega-guard) → conditional edges to `ask_region`/`ask_currency`/`acquire`/`acquire_blocked`/`plan`/`finish`, with redirects in the routing function (then "actually a `post_plan` node").

**Strengths:**
- Strong opening principles: *"Graph = control flow, node = work,"* *"One node, one concern,"* *"Mermaid = truth."* These are correct.
- Correctly identifies that the trivial `route_after_plan` (`return decision.action`) is part of the problem — all conditions are invisible at the graph level.
- The line-count comparison table is honest about what shrinks (`plan_node` ~350 → ~50) and what grows (8 → 12 nodes).

**Weaknesses:**
- **Self-defeating central choice**: the proposal consolidates all guards into a single `pre_plan` node with ~80 lines and 10 outgoing conditional edges. This is a *new* monolith disguised by the conditional-edge fan-out in the diagram. The 350-line `plan_node` is replaced by an 80-line `pre_plan` plus a graph that now has ten branches off one node. The principle "one node, one concern" is violated by `pre_plan` itself.
- **Tries to put state-mutating redirects into the routing function**, then admits in §"Risks" that LangGraph routing functions cannot mutate state, then proposes a `post_plan` node as a workaround. This is a design that didn't survive contact with the framework. The right framing was always "post-LLM redirects are a node," which 5.4/5.5/dickpic/opus all reached directly.
- Splits acquisition into `acquire` and `acquire_blocked` as separate nodes — a level of granularity opus also reaches but qwen reaches without justifying it.
- Migration plan Phase 1 ("keep `plan_node` as-is but add early return when `pre_plan` already set a decision") creates a transient dual-source-of-truth where both `pre_plan` and `plan_node` can produce decisions. That's exactly the kind of intermediate state that breaks reasoning during migration.
- No explicit treatment of `ask_user` interrupt invariance or `llm_failed` flag. Less LangGraph-aware than 5.5 or 5.4.

**Why last:** The intent is right but the execution drifts. `pre_plan` reintroduces the megafunction problem with extra steps. The routing-function-then-`post_plan` reversal signals that the design was sketched before checking LangGraph's actual constraints. Compared to 5.4/5.5 which are framework-aware from the start, qwen looks like a first-pass sketch that needed another revision.

---

## Recommendation

**Adopt 5.4-proposal's target architecture, executed with 5.5-proposal's migration discipline and documentation format.**

The two strongest proposals converge on the same architectural answer:

```
tick (iteration + abort + cap)
  → bootstrap_gate (region/currency mandatory questions)
  → prepare_context (proactive decomposition + recipe rebuild + composition)
  → acquisition_gate (deterministic calc/acquire/auto-finish routing)
  → llm_plan (pure LLM call, falls back to finish on failure)
  → decision_policy (single node: all post-LLM corrections + retry caps + calc adjust)
  → dispatch by decision.action → search | ask_user | calculate | reflect | finish
  → all loop-backs return to tick
```

This is 6 graph stages — enough to make the Mermaid diagram describe real control flow, not enough to amplify checkpoint writes by a factor of 10. It commits to the design rule both 5.4 and 5.5 state:

> Deterministic orchestration belongs in graph phases; business logic stays in helpers; LLM planning stays small.

### Concrete execution plan (combination)

1. **Pre-stage: helper extraction** — Take 5.5 Step 1 verbatim. Extract `_enter_iteration`, `_prepare_context`, `_bootstrap_decision`, `_acquisition_decision`, `_normalize_decision`, `_apply_retry_caps`, `_apply_calculator_policy` as pure functions. `plan_node()` calls them in order. **Zero graph change. All existing tests pass unchanged.** Ship this as one commit before any topology work.
2. **Stage 1: `tick`** — 5.4 Stage 1. Single seam, minimal risk.
3. **Stage 2: `bootstrap_gate`** — combined region+currency, 5.4 shape. (Reject 5.5's split into `require_region`/`require_currency` — one node, two cases.)
4. **Stage 3: `prepare_context`** — 5.4 Stage 3.
5. **Stage 4: `acquisition_gate`** — 5.4 Stage 4. Highest-value extraction because it removes calculator and acquisition policy from the LLM path.
6. **Stage 5: `llm_plan`** slim — 5.4 Stage 5.
7. **Stage 6: `decision_policy`** — 5.4 Stage 6. Single node, three or four sequential `add_edge` steps internally if needed, but **one checkpoint boundary**. (Reject 5.5's split into `normalize_decision`/`retry_gate`/`maybe_calculate` — same testability via pure helpers, half the checkpoint cost.)

### State additions (take from 5.5)

- Add `llm_failed: bool` so `decision_policy` preserves the "failed LLM → finish, do not redirect to reflect" safeguard.
- Do **not** add `pipeline_continue` (dickpic), `prepared_recipes` (5.5 lists it as optional and recommends against), or `decision_origin` enum.

### Hard invariants (carry forward from all proposals)

- `ask_user` remains the **only** interrupting node.
- `planner_thread_id()` namespacing is unchanged.
- `run_planner_step()` bootstrap/resume contract is unchanged.
- `PlannerDecision` action set is unchanged.
- Outer `conversation/graph.py` is untouched.
- Conditional edges remain side-effect-free; all mutation is in nodes.
- Iteration counter is incremented **only** in `tick`.

### What this combination wins

- **Diagram fidelity:** 6 stages is enough to make the Mermaid graph describe real planner control flow. The current single-`plan` diagram lies; the proposed graph does not.
- **Granularity discipline:** Avoids opus's 16-node sprawl and qwen's `pre_plan` re-monolith.
- **LangGraph alignment:** No state-mutation in edges, no `pipeline_continue` flag, no routing-function-mutates-state workaround, interrupts stay at one node.
- **Migration safety:** Helper-extraction-first means the first commit ships green with zero topology change. Each subsequent stage is independently shippable and revertible.
- **Operational cost:** 6 checkpoint write points per iteration instead of 1 (today) or 10+ (opus). Acceptable on the hot path.
- **Test seams:** Each new node is independently testable; `tests/planner/test_planner_decisions.py` migrates per 5.5's mapping (calc-before-finish → `decision_policy`, search-cap fallback → `decision_policy`, blocked-calc component selection → `acquisition_gate`, region/currency first-question → `bootstrap_gate`).

### What to reject from each proposal

| Proposal | Reject |
|---|---|
| 5.4 | Missing `llm_failed` flag handling — take from 5.5. Vague test migration — take from 5.5. |
| 5.5 | Three-node post-LLM split (`normalize_decision` / `retry_gate` / `maybe_calculate`). Split region/currency into two nodes. |
| dickpic | `pipeline_continue: bool` state field — redundant with `decision is None`. |
| opus | All `c_*` correctors as separate nodes. Predicate/emitter splits (`g_region` + `emit_region`). |
| qwen | `pre_plan` mega-guard. Mutating redirects in routing function. Dual-source-of-truth Phase 1. |

---

## Summary Table

| Rank | Proposal | Nodes | Diagram fidelity | Granularity discipline | LangGraph alignment | Migration safety | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | 5.4 | 6 | High | **Strong** | Strong | Strong | Adopt as architecture |
| 2 | 5.5 | 9 | High | Medium (slightly over-split) | Strong | **Strongest** | Adopt migration + docs format |
| 3 | dickpic | 6 | High | Strong | Weak (`pipeline_continue` hack) | Strong | Concept good, mechanism off |
| 4 | opus | 16+ | **Highest** | Weak (over-split) | Medium (hop amplification) | Medium | Too aggressive for hot path |
| 5 | qwen | ~12 | Medium | **Weak** (`pre_plan` monolith) | Weak (routing-function mutation) | Weak (dual-source Phase 1) | Reject as written |

**Final recommendation: 5.4 architecture + 5.5 migration discipline + 5.5's `llm_failed` state addition.** Reject opus's per-corrector split and qwen's `pre_plan` consolidation. These are not in conflict and produce a single coherent implementation plan.
