# Proposal: Extract `plan` Node Logic to Graph-Level Routing

## Problem

The `plan_node` function in [`agent.py`](file:///home/homo/git/learning/techs/ai_agents_intro_course/projects/venturescope/range/venturescope_sec/src/venturescope/planner/agent.py#L846-L1192) is ~350 lines and carries **20 distinct responsibilities**, only one of which — the LLM structured-output call — is genuinely "planning." The rest are guards, gates, redirects, cap checks, and state-preparation steps that are currently hidden inside an imperative function.

The graph-level routing is trivial:

```python
def route_after_plan(state: State) -> str:
    return state["decision"].action  # search | ask_user | reflect | calculate | finish
```

This means **all decision-making is inside `plan_node`**, and the graph is just a dumb dispatcher. The mermaid diagram shows 5 outgoing edges from `plan`, but the conditions for each edge are invisible at the graph level — you must read 350 lines of Python to understand them.

## Principles

1. **Graph = control flow, node = work.** If a branch condition can be expressed as a state predicate, it belongs in a conditional edge, not buried in a node.
2. **One node, one concern.** Each node should do one class of work (LLM call, data prep, state mutation).
3. **Mermaid = truth.** The diagram should be readable as the actual routing logic without opening Python.

## Proposed Graph Structure

```mermaid
flowchart TD
    planner_start([START]) --> pre_plan[pre_plan]

    pre_plan -->|aborted| finish[finish]
    pre_plan -->|max_iters| finish
    pre_plan -->|needs_region| ask_region
    pre_plan -->|needs_currency| ask_currency
    pre_plan -->|calc_cap| finish
    pre_plan -->|calc_success| finish
    pre_plan -->|calc_blocked| acquire_blocked
    pre_plan -->|auto_finish| finish
    pre_plan -->|has_open_task| acquire
    pre_plan -->|default| plan

    ask_region --> ask_user
    ask_currency --> ask_user
    acquire_blocked --> plan
    acquire --> plan

    plan -->|decision.action = search| search[search]
    plan -->|decision.action = ask_user| ask_user[ask_user / interrupt]
    plan -->|decision.action = reflect| reflect[reflect]
    plan -->|decision.action = calculate| calculate[calculate]
    plan -->|decision.action = finish| finish[finish]

    search -->|last_observation present| observe[observe]
    search -->|no hits or backend failure| pre_plan

    observe --> pre_plan
    calculate --> pre_plan
    ask_user --> observe_user[observe_user]
    observe_user --> pre_plan
    reflect --> pre_plan
    finish --> planner_end([END])
```

### Key structural changes

| Change | Before | After |
|---|---|---|
| Loop target | All edges → `plan` | All edges → `pre_plan` |
| Region/currency | Decisions produced inside `plan_node` | Dedicated `ask_region` / `ask_currency` nodes |
| Calculator guards | Early returns inside `plan_node` | Conditional edges from `pre_plan` |
| Acquisition dispatch | `next_acquisition_task()` inside `plan_node` | Dedicated `acquire` / `acquire_blocked` nodes |
| LLM call | Line 1059 inside 350-line function | **Entirety of the new `plan_node`** (~40 lines) |

## Node-by-Node Breakdown

### New: `pre_plan` node (replaces guards 1-12)

**Responsibilities:**
- Increment iteration counter
- Check `status == "aborted"` → route to `finish`
- Check `iterations > max_iters` → route to `finish`
- Check `_needs_region_question()` → route to `ask_region`
- Check `_needs_currency_question()` → route to `ask_currency`
- Check calculator cap → route to `finish`
- Check calculator success → route to `finish`
- Check calculator blocked → route to `acquire_blocked`
- Check auto-finish eligibility → route to `finish`
- Check open acquisition tasks → route to `acquire`
- Otherwise → fall through to `plan`

**Return value:** Sets `decision` for direct routes (region, currency, finish), or returns `{"iterations": iters}` for fall-through to `plan`.

**Size:** ~80 lines (pure guards + state prep, no LLM calls).

### New: `ask_region` / `ask_currency` nodes

Extract the region/currency decision construction from `plan_node` (lines 864-887) into two small nodes. Each produces a `PlannerDecision(action="ask_user", ...)` and returns it in state. The existing `route_after_plan` already routes `ask_user` → `ask_user` node, so no new edges needed.

**Size:** ~15 lines each.

### New: `acquire` / `acquire_blocked` nodes

Extract the `next_acquisition_task()` dispatch logic (lines 946-988, 1006-1024) into dedicated nodes. These compute the next field to acquire and produce a `PlannerDecision(action="search"|"ask_user")`, then return to `pre_plan` (which falls through to `plan` → routing).

**Size:** ~40 lines each.

### Slimmed: `plan` node (core LLM call only)

**Responsibilities (reduced from 20 to 5):**
- Compose schema with ready fields + recipes (preparation)
- Call planner LLM for structured `PlannerDecision`
- Handle LLM failure → produce fallback `finish` decision
- Logging and event emission

**Removed from `plan`:**
- All early-return guards (moved to `pre_plan`)
- Region/currency questions (moved to dedicated nodes)
- Calculator cap/success checks (moved to `pre_plan`)
- Acquisition task dispatch (moved to `acquire`/`acquire_blocked`)
- Auto-finish eligibility (moved to `pre_plan`)

**Size:** ~50 lines (down from ~350).

### Enhanced: `route_after_plan` routing function

Add post-decision redirects as a **second routing layer**. After `plan` produces a decision, the routing function applies:

1. `_redirect_derived_direct_decision()` — composite field → route to component acquisition
2. `_redirect_premature_ask_for_web_field()` — web-preferred with no search → rewrite to `search`
3. `_adjust_calculation_decision()` — calculator profile adjustments
4. Search cap → rewrite `search` to `ask_user`
5. Ask-user cap → rewrite `ask_user` to `finish`

These are **pure routing decisions** — they don't do work, they choose the next node. They belong in the routing function, not the node.

```python
def route_after_plan(state: State) -> str:
    decision = state["decision"]
    # Apply redirect chain (pure functions, no side effects)
    decision = _redirect_derived_direct_decision(state, recipes, decision)
    decision = _redirect_premature_ask_for_web_field(state, recipes, decision)
    decision = _adjust_calculation_decision(state, decision)
    decision = _apply_search_cap_redirect(state, decision)
    decision = _apply_ask_user_cap_redirect(state, decision)
    # Write back redirected decision so downstream nodes see the final one
    return decision.action
```

> **Note:** The routing function currently cannot mutate state in LangGraph. If redirects need to update `decision` in state, this requires either: (a) a separate `post_plan` node that applies redirects and writes the final decision, or (b) using LangGraph's `Command` with state updates. Option (a) is simpler and keeps the routing function pure.

### Revised: `route_after_search`

Change the loop-back target from `plan` to `pre_plan`, since all edges now converge on the guard node.

## Migration Plan

### Phase 1: Extract `pre_plan` (non-breaking)

1. Create `pre_plan_node()` with all guard logic from lines 852-1024 of `plan_node`.
2. `pre_plan_node` returns a `decision` when it short-circuits, or `None` to signal fall-through.
3. Add `pre_plan` node to graph with conditional edges.
4. Keep `plan_node` as-is but add early return when `pre_plan` already set a decision.
5. Update all loop-back edges (`observe`, `calculate`, `observe_user`, `reflect`) → `pre_plan`.
6. Run full test suite.

### Phase 2: Extract region/currency nodes

1. Create `ask_region_node()` and `ask_currency_node()`.
2. Add conditional edges from `pre_plan` → `ask_region` / `ask_currency`.
3. Remove region/currency blocks from `plan_node`.
4. Run full test suite.

### Phase 3: Extract acquisition nodes

1. Create `acquire_node()` and `acquire_blocked_node()`.
2. Add conditional edges from `pre_plan` → `acquire` / `acquire_blocked` → `pre_plan` (loop).
3. Remove acquisition dispatch from `plan_node`.
4. Run full test suite.

### Phase 4: Move redirects to routing layer

1. Create `post_plan_node()` that applies the redirect chain and writes the final decision.
2. Insert between `plan` and `route_after_plan`: `plan` → `post_plan` → conditional edges.
3. Remove redirect calls from `plan_node`.
4. Run full test suite.

### Phase 5: Clean up

1. Remove dead code from `plan_node` (now ~50 lines).
2. Update `docs/planner-graph-ref/current-graph.md` to match new structure.
3. Run full test suite + lint.

## Benefits

| Metric | Before | After |
|---|---|---|
| `plan_node` size | ~350 lines | ~50 lines |
| Routing conditions visible in graph | 1 (`decision.action`) | 10+ (all guards as edges) |
| Nodes | 8 | 12 |
| Conditional edge functions | 2 | 3 |
| Testability of individual guards | Must mock full `plan_node` | Each guard node testable in isolation |
| Mermaid diagram accuracy | Partially documents behavior | Fully documents behavior |

## Risks

1. **LangGraph state mutation in routing functions.** Routing functions return a string (node name), not state updates. Redirects that need to modify `decision` require either a `post_plan` node or `Command`-based updates. **Mitigation:** Use a thin `post_plan` node for redirect chain.

2. **Checkpointer compatibility.** Adding new nodes changes the checkpoint schema. Existing conversations mid-planning may have checkpoints at `plan` that no longer exist. **Mitigation:** Phase 1 is backward-compatible (plan_node still exists); full migration requires a checkpoint migration or allowing old threads to complete on the old graph.

3. **Performance.** Two extra node hops per iteration (`pre_plan` → `plan` vs direct `plan`). **Mitigation:** Negligible — node invocation overhead is milliseconds vs LLM calls at seconds.

4. **Test surface area increases.** More nodes = more test cases. **Mitigation:** Each new node is smaller and more focused, making individual tests simpler. Existing `plan_node` tests can be gradually migrated.
