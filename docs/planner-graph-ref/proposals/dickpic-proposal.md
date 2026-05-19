# DIC/PlC Proposal: Decompose `plan` Node Into a Pipeline Subgraph

> **DIC** = Decomposition Into Components  
> **PlC** = Planner-in-the-Code  
> *Yes, the acronym is intentional. You asked for dickpic-proposal.md.*

## 1. Problem

The `plan_node()` function in `agent.py` (lines 846–1192) is **~347 lines of entangled logic** that acts as a monolithic switchboard. It:

- Checks abort status and iteration caps → routes to `finish`
- Asks region/currency prerequisite questions → routes to `ask_user`
- Generates proactive decompositions and composes component fields
- Checks calculator status → routes to `finish`/`calculate`
- Selects acquisition tasks from recipes → routes to `search`/`ask_user`
- Runs an auto-finish completeness scan
- Builds an LLM prompt and calls the planner LLM
- Runs post-LLM decision redirections (derived fields, web redirect)
- Enforces search-loop caps and ask-user caps
- Finally returns the decision

**Multiple early returns simulate graph-level control flow** inside a single function. This makes it hard to:

1. **Test** individual behaviors in isolation (mock LLM, then test guardrails separately)
2. **Trace** which stage produced a given routing outcome in LangGraph Studio
3. **Extend** without adding more early-return branches to an already dense function
4. **Reason** about the ordering of checks — the current linear fallthrough is implicit

## 2. Proposed Architecture

Extract the monolithic `plan_node` into **five sequential pipeline nodes**, each with a single responsibility. A single conditional edge at the end routes based on whichever node set the decision.

### New Graph

```mermaid
flowchart TD
    planner_start([START]) --> check_guards[check_guards]
    check_guards -->|decision set → route_decision| route_decision{route_decision}
    check_guards -->|no decision → fall through| check_prerequisites[check_prerequisites]

    check_prerequisites -->|decision set → route_decision| route_decision
    check_prerequisites -->|no decision → fall through| prepare_schema[prepare_schema]

    prepare_schema -->|decision set → route_decision| route_decision
    prepare_schema -->|no decision → fall through| acquire_or_llm{acquire_or_llm}

    acquire_or_llm -->|acquisition task found| route_decision
    acquire_or_llm -->|no acquisition task| llm_plan[llm_plan]

    llm_plan --> enforce_policy[enforce_policy]
    enforce_policy --> route_decision

    route_decision -->|search| search[search]
    route_decision -->|ask_user| ask_user[ask_user]
    route_decision -->|reflect| reflect[reflect]
    route_decision -->|calculate| calculate[calculate]
    route_decision -->|finish| finish[finish]
```

### What's the routing mechanism?

Each pipeline node follows a **chain-of-responsibility** pattern:

```
If node produces a decision → store in state["decision"], state["pipeline_continue"] = False
If node passes through          → state["pipeline_continue"] = True
```

The `route_after_pipeline` conditional edge checks:

```
if state["pipeline_continue"] → continue to next pipeline node
if state["decision"].action   → route to that action node
```

`acquire_or_llm` is a **branching node** (conditional edges) rather than a pipeline node — it picks the path based on whether an acquisition task exists.

### What about routes that re-enter `plan`?

The existing return-edges hold:
- `search → observe → plan` becomes `search → observe → check_guards`
- `calculate → plan` becomes `calculate → check_guards`
- `ask_user → observe_user → plan` becomes `ask_user → observe_user → check_guards`
- `reflect → plan` becomes `reflect → check_guards`

Every re-entry goes back to `check_guards`, which is the correct entry point (it re-checks caps and abort status after each sub-step).

## 3. Node Responsibilities

### 3.1 `check_guards`

**What moves here** (current plan_node lines 846–862, 919–943, 1177):

| Logic | From line(s) |
|---|---|
| `iterations += 1` | 848 |
| Abort status check → finish | 852–854 |
| `max_iters` check → finish | 856–862 |
| Calculator cap reached → abort | 919–931 |
| Calculator success → finish | 933–943 |
| Guard against infinite reflect loops on LLM failure | 1175–1178 |

**What it does**: Fast-path exits before any LLM work. If we're already aborted, past the iteration cap, or the calculator is done/blocked, we short-circuit immediately.

**Returns**: Either `{decision: ..., pipeline_continue: False}` or `{pipeline_continue: True}`.

### 3.2 `check_prerequisites`

**What moves here** (current plan_node lines 864–887):

| Logic | From line(s) |
|---|---|
| `_needs_region_question()` → ask_user | 864–875 |
| `_needs_currency_question()` → ask_user | 877–887 |

**What it does**: Ensures region and currency are set before any field acquisition. These are preconditions for meaningful search queries and monetary validation.

**Why separate from check_guards**: The prerequisites ask questions (they produce `ask_user` decisions with user interaction), which is semantically different from hard-stop guardrails. Separating them makes it clear: "stop if broken" vs. "ask if missing".

**Returns**: Either `{decision: ..., pipeline_continue: False}` or `{pipeline_continue: True}`.

### 3.3 `prepare_schema`

**What moves here** (current plan_node lines 889–917, 945–988):

| Logic | From line(s) |
|---|---|
| Proactive decompositions generation | 889–904 |
| `compose_ready_fields()` → `schema_dict` | 905–917 |
| Calculator-blocked acquisition task selection | 945–988 (blocked calc path) |
| Dynamic decomposition for blocked fields | 957–978 |

**What it does**: All the schema preparation and recipe-based task selection that happens *before* the LLM. This includes:
1. Eagerly generating decompositions for composite fields so the LLM never asks for an aggregate
2. Composing component values into aggregate fields
3. Checking if the calculator is blocked and trying to find the missing field via acquisition recipes
4. Dynamic decomposition when no static recipe covers a blocked field

**No LLM interaction** here (decompositions use LLM, but that's already handled in `decompose.py` — this node calls it, not reimplements it).

**Why separate from llm_plan**: This is deterministic orchestration work (recipe walking, schema manipulation). Mixing it with the LLM decision call made the function do two very different things.

**Returns**: Either `{decision: ..., pipeline_continue: False}` (if acquisition task found for blocked calculator), `{pipeline_continue: True}` (keep going), or `{decision: ..., route: "calculate"}` (if calculator is ready to run but hasn't been tried yet).

### 3.4 `acquire_or_llm` (branching node)

**What moves here** (current plan_node lines 990–1035):

| Logic | From line(s) |
|---|---|
| Auto-finish completeness scan | 993–1004 |
| Check for actionable missing fields + open tasks | 1006–1008 |
| Pick next acquisition task if open tasks exist | 1009–1024 |
| Auto-finish if complete | 1026–1035 |

**What it does**: Routes into two distinct paths:

- **Acquisition task found** → produce `PlannerDecision` from the task, skip LLM entirely
- **No acquisition task / not auto-finishable** → fall through to `llm_plan` for an LLM decision

**This is the key branching point**: it decides whether the planner needs the LLM at all. Many iterations don't — a recipe-driven acquisition task already specifies the field, question, and action.

**Why a branching node instead of a pipeline node**: It has two distinct output edges, not a pass-through. This makes the graph trace explicit in LangGraph Studio.

### 3.5 `llm_plan`

**What moves here** (current plan_node lines 1037–1068):

| Logic | From line(s) |
|---|---|
| Build `planner_prompt()` with full context | 1037–1055 |
| Call `_llm().structured(...)` for `PlannerDecision` | 1057–1059 |
| Catch LLM errors → produce finish decision | 1060–1068 |

**What it does**: The **only** LLM interaction in the pipeline. It takes the prepared schema, acquisition context, and history, and produces a structured `PlannerDecision`.

**What it no longer does**: No early returns, no guard checks, no caps enforcement, no decision redirection. Pure prompt → LLM → parse.

**Why this matters**: This node is now testable in isolation — pass a known prompt payload, assert the structured output handling. No side effects from earlier checks.

### 3.6 `enforce_policy`

**What moves here** (current plan_node lines 1070–1192, minus moved parts):

| Logic | From line(s) |
|---|---|
| Post-LLM decomposition for requires-components fields | 1070–1088 |
| `_redirect_derived_direct_decision()` | 1090 |
| `_redirect_premature_ask_for_web_field()` | 1091 |
| Search loop detection → force ask_user/reflect | 1093–1137 |
| Ask-user cap → abort | 1139–1173 |
| `_adjust_calculation_decision()` | 1177–1178 |
| Decision event emission + logging | 1179–1192 |

**What it does**: All the **post-hoc policy enforcement** that corrects or redirects the LLM's raw decision. The LLM might say "ask_user" for a web-preferred field, or "finish" when the calculator hasn't run — this node catches those cases.

**Why it's separate from the acquisition node**: This is *corrective* logic applied *after* the LLM decides, versus the acquisition node which is *proactive* logic applied *before* the LLM (find the task, skip LLM entirely). Different concerns, different code paths.

## 4. State Changes

### New state fields

```python
# In State TypedDict:
pipeline_continue: bool  # Whether to continue the pipeline or route to action
```

### Changed helper signatures

No changes to existing helpers (`_redirect_*`, `_adjust_calculation_decision`, etc.) — they take `State` and `PlannerDecision` already. They just now live inside `enforce_policy` instead of at the end of `plan_node`.

### Shared objects

The `schema_dict` and `dynamic_decomps` mutations currently spread across `plan_node` are confined to `prepare_schema`. All subsequent nodes read from `state["schema"]` and `state["dynamic_decompositions"]`, which `prepare_schema` updates.

## 5. Edge Cases

| Edge case | How it's handled |
|---|---|
| **LLM fails in `llm_plan`** | `llm_plan` produces `decision=finish` with error reason. `enforce_policy` will not redirect finish→reflect (the `llm_failed` guard exists). Pipeline ends. |
| **Multiple pipeline nodes want to route** | Only the first node that sets `decision` counts — each subsequent node checks `state["decision"] is not None` and passes through. |
| **Acquisition task + LLM conflicting** | `acquire_or_llm` either finds a task (skip LLM) or doesn't (call LLM). They never both produce a decision in the same iteration. |
| **Calculator status checked in two places** | `prepare_schema` handles the blocked-calculator acquisition path; `check_guards` handles the success/cap paths. No overlap because calculator success/cap is terminal (no more acquisition needed), while blocked-calculator acquisition is iterative. |
| **Dynamic decomposition triggered twice** | `prepare_schema` handles proactive decomposition for known requires-components paths. `enforce_policy` handles decomposition when LLM targets a field that happens to need it. These are distinct triggers and can coexist. |

## 6. Migration Plan

### Phase 1: Extract helpers (no behavioral change)

1. Extract `guardrail_checks()` function from `plan_node` → `check_guards` node
2. Extract `prerequisite_checks()` → `check_prerequisites` node  
3. Extract `schema_prep_and_acquisition()` → `prepare_schema` node
4. Extract `acquisition_or_llm_routing()` → `acquire_or_llm` node
5. Extract `llm_decision_call()` → `llm_plan` node
6. Extract `post_decision_policy()` → `enforce_policy` node
7. Add `pipeline_continue` to state

Each extraction preserves the exact calling order. `plan_node` becomes a thin coordinator that calls these sub-functions in sequence.

Tests: All existing tests pass unchanged because the sub-functions are called in the same order from the same coordinator.

### Phase 2: Convert to separate graph nodes

1. Register each sub-function as a graph node
2. Replace `builder.add_node("plan", plan_node)` with each new node
3. Wire sequential edges between pipeline nodes
4. Add the branching conditional edge from `acquire_or_llm`
5. Replace `route_after_plan` with `route_after_pipeline`

This is a **pure mechanical refactor** — no behavioral change. The same decisions are made in the same order, just represented as graph nodes instead of early returns.

### Phase 3: Remove the coordinator

Once all nodes are live, delete the original `plan_node` function. `_build_state_graph()` is the new source of truth for planner flow.

## 7. Benefits

| Dimension | Before | After |
|---|---|---|
| **plan_node length** | ~347 lines | 0 (deleted) |
| **Largest single node** | 347 lines | ~60–80 lines (`enforce_policy`) |
| **Early returns** | 9 (simulated routing) | 0 (real graph edges) |
| **LangGraph Studio trace** | One opaque "plan" step | 6 sequential steps visible |
| **Testable sub-units** | 0 (everything coupled) | 6 independent node functions |
| **New routing rule cost** | Add early-return in plan_node | Add new node + edge in graph builder |

## 8. Out of Scope

The following are explicitly **not** addressed by this refactoring:

- **ADR-0005 search backend refactoring** (search stub, synthetic provenance)
- **ADR-0003 4-category field acquisition model** (W-agg, W-comp, U, U+ref)
- **Calculator retry strategy** (currently `max_calculation_attempts`)
- **LLM model choice, prompt format, or structured output schema**
- **Checkpointer or state serialization changes**

This is purely a structural decomposition of the `plan` node into a pipeline subgraph. All external contracts remain identical.

---

*Proposed: 2026-05-15*
*Status: Draft for review*
