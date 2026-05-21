# Baseline — gpt-4o search subagent queries

Захвачено из `notebooks/e2e/02_search_queries.ipynb` ДО изменения `DEFAULT_AGENT_MODEL` с `gpt-4o` на `gpt-5.4` (src/venturescope/search/config.py:23).

- conversation: `c4bde0b6-b42b-42d1-80df-03778493df18`
- planner-checkpoint: `1f155144-da24-6a6e-800d-dadac231aa31`
- search agent_model: **gpt-4o** (старый)
- planner_model: gpt-5.4

### Cell 6 — stream (planner search_query + sub-queries)

**Source (head):**
```python
from langgraph.checkpoint.memory import MemorySaver

from venturescope.checkpoint_serde import build_serializer
from venturescope.planner.agent import _build_state_graph

dry_saver = MemorySaver(serde=build_serializer())
dry_graph = _build_state_graph().compile(checkpointer=dry_saver)
dry_cfg = {"co…
```

**Output:**
```
Бежим dry-run…

[32m2026-05-21 15:21:42.208[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:21:42.220[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36mdecision_policy_node[0m:[36m1345[0m - [1m[4] plan → search | This is a profile-critical missing field with source web→user, so the first step must be a web search anchored to Serbia and EUR.[0m
2026-05-21 15:21:42.301 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
2026-05-21 15:21:42.316 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
2026-05-21 15:21:42.328 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
  [4] search → revenue_streams[0].price_per_unit
      query: 'habit tracking productivity app monthly subscription price in Serbia priced in EUR'
[32m2026-05-21 15:21:45.052[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:21:48.224[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:21:48.225[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36msearch_node[0m:[36m1877[0m - [1msearch subagent done[0m
[32m2026-05-21 15:21:48.228[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36m_merge_evidence_into_state[0m:[36m2267[0m - [1mvalidate ✗ revenue_streams[0].price_per_unit rejected: low confidence[0m
      → 1 sub-query(ies) от search-агента:
          · 'habit tracking productivity app monthly subscription price Serbia 2023 EUR'
[32m2026-05-21 15:21:50.812[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:21:52.903[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:21:52.912[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36mdecision_policy_node[0m:[36m1345[0m - [1m[5] plan → search | This is a profile-critical web→user field with no successful search yet, so the next step should be a web search before asking the user.[0m
2026-05-21 15:21:52.922 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
2026-05-21 15:21:52.929 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
2026-05-21 15:21:52.985 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
  [5] search → customer_dynamics.acquisition_cost_per_customer
      query: 'customer acquisition cost CAC for consumer subscription mobile app in Serbia priced in EUR'
[32m2026-05-21 15:21:58.669[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:00.513[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:01.636[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:07.306[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:11.774[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:11.776[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36msearch_node[0m:[36m1877[0m - [1msearch subagent done[0m
[32m2026-05-21 15:22:11.778[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36m_merge_evidence_into_state[0m:[36m2267[0m - [1mvalidate ✗ customer_dynamics.acquisition_cost_per_customer rejected: low confidence[0m
      → 3 sub-query(ies) от search-агента:
          · 'average marketing spend to acquire a customer for consumer subscription mobile app Serbia 2023'
          · 'average sales spend to acquire a customer for consumer subscription mobile app Serbia 2023'
          · 'average conversion rate from signup to paying customer for consumer subscription mobile app Serbia 2023'
[32m2026-05-21 15:22:15.870[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:18.021[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:18.024[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36mdecision_policy_node[0m:[36m1345[0m - [1m[6] plan → search | This profile-critical field is web→user and has not been searched yet, so the next step should be a web search using an industry-behaviour query without location or currency.[0m
2026-05-21 15:22:18.056 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
2026-05-21 15:22:18.075 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
2026-05-21 15:22:18.142 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
  [6] search → customer_dynamics.monthly_churn_rate
      query: 'monthly churn rate for consumer subscription mobile app habit tracking productivity app'
[32m2026-05-21 15:22:22.839[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:25.092[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:25.093[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36msearch_node[0m:[36m1877[0m - [1msearch subagent done[0m
[32m2026-05-21 15:22:25.095[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36m_merge_evidence_into_state[0m:[36m2267[0m - [1mvalidate ✗ customer_dynamics.monthly_churn_rate rejected: low confidence[0m
      → 1 sub-query(ies) от search-агента:
          · 'average monthly churn rate for consumer subscription mobile apps 2023'
[32m2026-05-21 15:22:28.661[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:30.804[0m | [1mINFO    [0m | [36mventurescope.llm.invocation[0m:[36m_emit[0m:[36m180[0m - [1mllm.invocation[0m
[32m2026-05-21 15:22:30.807[0m | [1mINFO    [0m | [36mventurescope.planner.agent[0m:[36mdecision_policy_node[0m:[36m1345[0m - [1m[7] plan → ask_user | This is a profile-critical web→user field and one web search already failed, so the next step is to ask the user directly for their intended pricing assumption.[0m
  [7] ask_user → revenue_streams[0].price_per_unit

→ граф остановился на ask_user — планнер исчерпал search-попытки.

Путь: llm_plan → decision_policy → search → tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan → decision_policy → search → tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan → decision_policy → search → tick → bootstrap_gate → prepare_context → acquisition_gate → llm_plan → decision_policy → __interrupt__
Всего planner-решений:    4
Всего sub-queries:        5

```

### Cell 8 — сводная таблица

**Source (head):**
```python
print("━" * 80)
for i, d in enumerate(planner_decisions, 1):
    tag = "search" if d["action"] == "search" else f"{d['action']}"
    print(f"\n[{i}] iter={d['iter']}  {tag}  ←  {d['target_field']}")
    if d["target_component"]:
        print(f"     component: {d['target_component']}")
    if d["sea…
```

**Output:**
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[1] iter=4  search  ←  revenue_streams[0].price_per_unit
     planner search_query:
       'habit tracking productivity app monthly subscription price in Serbia priced in EUR'
     sub-queries (1):
       1. query: 'habit tracking productivity app monthly subscription price Serbia 2023 EUR'
          spec:  'monthly subscription price in EUR'

[2] iter=5  search  ←  customer_dynamics.acquisition_cost_per_customer
     planner search_query:
       'customer acquisition cost CAC for consumer subscription mobile app in Serbia priced in EUR'
     sub-queries (3):
       1. query: 'average marketing spend to acquire a customer for consumer subscription mobile app Serbia 2023'
          spec:  'Extract the average marketing spend per customer acquisition in EUR, exclude any non-EUR values.'
       2. query: 'average sales spend to acquire a customer for consumer subscription mobile app Serbia 2023'
          spec:  'Extract the average sales spend per customer acquisition in EUR, exclude any non-EUR values.'
       3. query: 'average conversion rate from signup to paying customer for consumer subscription mobile app Serbia 2023'
          spec:  'Extract the average conversion rate as a percentage, exclude any non-percentage values.'

[3] iter=6  search  ←  customer_dynamics.monthly_churn_rate
     planner search_query:
       'monthly churn rate for consumer subscription mobile app habit tracking productivity app'
     sub-queries (1):
       1. query: 'average monthly churn rate for consumer subscription mobile apps 2023'
          spec:  'average monthly churn rate as a percentage, exclude annual rates'

[4] iter=7  ask_user  ←  revenue_streams[0].price_per_unit
     user_question:
       'What recurring payment do you want to charge per subscriber for the app’s main subscription plan?'

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

```

### Cell 10 — geo-анализ

**Source (head):**
```python
import re

LOCATION = (idea.location or "").lower()
CURRENCY = (idea.currency or "").upper()


def _has_location(q: str) -> bool:
    return bool(q) and LOCATION in q.lower()


def _has_currency(q: str) -> bool:
    return bool(q) and bool(re.search(rf"\b{re.escape(CURRENCY)}\b", q))


print(f"{'ite…
```

**Output:**
```
iter  field                                     loc  ccy  query
--------------------------------------------------------------------------------
   4  revenue_streams[0].price_per_unit          ✓    ✓   habit tracking productivity app monthly subscription price i…
   5  customer_dynamics.acquisition_cost_per_c   ✓    ✓   customer acquisition cost CAC for consumer subscription mobi…
   6  customer_dynamics.monthly_churn_rate       —    —   monthly churn rate for consumer subscription mobile app habi…

```
