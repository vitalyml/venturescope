# ROUTER MODULE KNOWLEDGE

## OVERVIEW

`router/` classifies a user idea into concrete revenue profiles through an agent-controlled dialog. Profile probabilities come from the agent's own `classify` tool call (`profile_scores`), normalized by helpers in `classifier.py`. There is no separate logprobs-based classifier — see `docs/adr/0004-drop-classifier-logprobs.md`.

## STRUCTURE

```text
router/
├── dialog.py       # controller loop, tool execution, evidence gates
├── agent.py        # one agent model turn + tool-call normalization
├── classifier.py   # scoring helpers: distribution normalization, threshold, prompt builder
├── evidence.py     # monetization/product evidence extraction
├── models.py       # RouterSession, RouterStep, RouterResult contracts
├── profiles.py     # JSON profile loading and label assignment
├── prompts.py      # agent/classifier prompt text
├── tools.py        # JSON schemas for agent actions
├── evaluator.py    # calibration dataset, scripted answers, metrics
└── app.py          # Streamlit router-check UI
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Change dialog flow | `dialog.py` | Agent tool calls mutate `RouterSession`; always return new session from `RouterStep`. |
| Change profile scoring | `classifier.py`, `profiles.py`, `dialog.py` | Agent supplies `profile_scores`; `probs_to_percent_distribution` normalizes to percent; gate is `HIGH_CONFIDENCE_THRESHOLD_PCT` constant. |
| Change evidence gates | `evidence.py`, `dialog.py` | Monetization evidence is required before concrete profile scoring/finalization. |
| Change tools | `tools.py`, `dialog.py` | Keep JSON schemas and handlers synchronized. |
| Change public contract | `models.py`, `conversation/router_adapter.py` | Conversation bridge serializes router session payload through checkpoints. |
| Run calibration | `evaluator.py`, `notebooks/router/` | `poetry run venturescope-router-eval` saves JSON results and prints metrics. |

## ROUTER FLOW

```text
user idea
  -> start_router_dialog()
  -> agent tool call
  -> agent scores via classify tool OR router asks user OR unresolved result
  -> continue_router_dialog() with updated session
  -> RouterResult
```

- Agent owns process: classify, ask user/open question, submit final, submit unresolved.
- Agent's `classify` tool emits `profile_scores`; the dialog converts them via `probs_to_percent_distribution` and stores the result in `session.last_distribution`.
- `session.last_distribution` drives `selected_profiles` and `agent_confidence`; agent-provided `profiles` in `submit_final_answer` are ignored.
- `needs_classification` prevents final answers from using stale distributions after user replies.
- `RouterStepStatus.COMPLETE` can mean resolved or unresolved; consumers must inspect `result.resolution`.

## EVIDENCE AND RESULTS

- Do not infer revenue model from product category alone: bot, SaaS, AI tool, or app is not enough.
- Require explicit payment mechanics before selecting concrete profiles.
- Use unresolved results for undefined monetization, insufficient information, out-of-taxonomy ideas, or user stop.
- Empty `selected_profiles` is valid for unresolved results; do not replace it with `generic`.
- Router skips `generic` when building final concrete profile candidates.

## EVALUATION

- `EVAL_DATASET` covers clear, sparse, negative/phrasing, and consistency cases.
- Metrics include accuracy by group, calibration error, confidence bins, question counts, sparse-first-question quality, and phrasing consistency.
- Scripted answer generation may use direct OpenAI client helpers; this is evaluator-specific and not the app LLM path.
- JSON evaluation artifacts under `notebooks/router/` are calibration outputs; avoid adding transient logs.

## ANTI-PATTERNS

- Do not use Russian/Cyrillic in new prompts, UI text, tests, or agent guidance.
- Do not treat unresolved router completion as an error without checking `resolution`.
- Do not bypass monetization evidence gates to force a profile.
- Do not let an agent-supplied `profiles` list in `submit_final_answer` override the distribution-derived selection.
- Do not forget to use the returned `RouterStep.session` after every continuation.

## TESTS

- `tests/test_router.py` covers dialog/tool/evidence behavior with fake clients.
- `tests/test_fixed_profile_router.py` and `tests/test_router_session_checkpoint.py` cover conversation integration and checkpoint serialization.
- Router calibration is a quality harness, not a replacement for focused pytest coverage.
