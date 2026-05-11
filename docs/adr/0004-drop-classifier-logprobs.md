# ADR 0004: Drop logprobs-based classifier in the router

## Status
Accepted

## Context
`router/classifier.py` historically contained two parallel scoring paths:

1. **Logprobs path** — `classify()` issued a chat completion with `logprobs=True, top_logprobs=...` on `gpt-5.4`, asked the model to reply with a single label token, extracted token-level probabilities from `top_logprobs`, and applied uniform smoothing (`LABEL_PROB_SMOOTHING=0.25`).
2. **Agent-scoring path** — the dialog agent calls its own `classify` tool with explicit `profile_scores` per profile, and `dialog._classification_result_from_agent_args` normalizes them into a percent distribution via `probs_to_percent_distribution` and the same smoothing constant.

Two findings made path 1 dead weight:

- **No callers.** `classifier.classify` had zero callers in `src/`. Graph audit and grep confirmed: `dialog.py` imported only the helpers (`probs_to_percent_distribution`, `route_reasoning`, `high_confidence_threshold`), never `classify`. The only live consumers of `LLMClient.chat_completion` were `classifier.classify` and its test doubles.
- **No signal.** Smoke-tested against `gpt-5.4` on clear, adversarial, and sparse inputs, the API consistently returned `raw_mass ≈ 1.0` on the chosen token with no allowed-label alternatives in `top_logprobs`. The reasoning model collapses uncertainty into hidden CoT; the visible output token is deterministic. Smoothing α=0.25 introduced an artificial 0.8 saturation ceiling that exactly matched the `high_confidence_threshold` derived from the same α, so the gate fired on every call. The setup was a no-op dressed as a probability.

This had been noted previously in `notebooks/router/router_agentic_calibration_report.md` as a "saturation ceiling 0.8" bug; the present analysis reclassifies it as absence of signal rather than miscalibration.

## Decision
Remove the logprobs-based classifier path and its supporting infrastructure. Keep the agent-scoring path as the single source of truth.

Concretely deleted:

- `router/classifier.py::classify` and `router/classifier.py::extract_label_probs`.
- `router/config.py::MAX_TOP_LOGPROBS`, `router/config.py::UNCLEAR_DOMINANT_THRESHOLD`, `router/config.py::CLASSIFIER_MAX_COMPLETION_TOKENS`, `router/config.py::CLASSIFIER_TEMPERATURE`.
- `LLMClient.chat_completion` and its protocol `ChatCompletionClient`.
- `OpenAIClient.chat_completion`, `OpenAIChatCompletionAdapter`, `FakeLLMClient.chat_completion`, `FakeLLMClient.chat_responses` constructor arg.
- `_FakeRouterOpenAIClient.chat_completion` and its logprobs-mocking helpers (`_classifier_response`, `_label_for_profile`).
- Anthropic example's `chat_completion` stub.
- Test coverage of all the above.

Kept (live agent-scoring path):

- `router/classifier.py::build_classifier_prompt`, `is_reasoning_model`, `uniform_distribution`, `probs_to_percent_distribution`, `route_reasoning`.
- `RouterSession.last_distribution`; `RouterResult.agent_confidence`, `.all_profile_probabilities`.

### Follow-up cleanup

After review it turned out that `LABEL_PROB_SMOOTHING` and `high_confidence_threshold(profile_count, smoothing)` were also vestigial: the agent-scoring path never actually mixed scores with uniform, so the only role smoothing played was deriving the constant 80 through `(1 − α) + α/n = 0.8` for n=5, α=0.25. Documentation that claimed smoothing was applied was incorrect.

Resolution: deleted `LABEL_PROB_SMOOTHING`, `high_confidence_threshold`, and `RouterSession.label_prob_smoothing` / `start_router_dialog`'s `label_prob_smoothing` parameter / `build_system_prompt`'s `label_prob_smoothing` parameter. Added direct constant `router/config.py::HIGH_CONFIDENCE_THRESHOLD_PCT = 80`. Behavior is unchanged — the threshold value is identical. Docs in `router/README.md` and `router/AGENTS.md` were corrected to say "no smoothing applied".

## Consequences
- **No behaviour change in production.** The logprobs path was unreachable; deletion is structural cleanup.
- **No checkpointer migration required.** Pydantic schemas for `RouterSession` and `RouterResult` are unchanged; existing checkpoint rows continue to deserialize.
- **`LLMClient` Protocol shrinks** by one method, simplifying every provider implementation.
- **Calibration framing changes.** Confidence calibration now refers exclusively to agent-supplied scores. `docs/metrics/router-metrics.md` reflects this; calibration notebooks in `notebooks/router/` that referenced the logprobs path are stale and should be treated as historical artifacts.
- **`gpt-5.4` reasoning-model uncertainty stays inaccessible.** Anyone who later wants real classifier calibration must choose another mechanism (sampling on a non-reasoning model, verbalized confidence via `structured()`, etc.) — not reinstate logprobs on a reasoning model. This ADR is the durable record of why.
