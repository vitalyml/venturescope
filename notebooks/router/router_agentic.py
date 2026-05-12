# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # Agentic Router — Business Idea Classification
#
# Reimplementation of the router using **one agentic model with tool-use**.
# The model decides when to classify, when to ask clarifying questions, and when to stop.
# No Python orchestration — all decision logic lives in the agent's system prompt.
#

# %%
import json
import math
import sys
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI

project_root = next(
    base for base in [Path.cwd(), *Path.cwd().parents]
    if (base / "src/venturescope").exists()
)
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

load_dotenv(project_root / ".env")
client = OpenAI()

MODEL = "gpt-5"
# Keep the agent loop on the main model, but use a separate classifier model for logprobs.
CLASSIFIER_MODEL = "gpt-5.4"

_IS_REASONING = MODEL.startswith(("gpt-5", "o"))

print("Setup complete")

# %%
profile_dir = project_root / "src/venturescope/schema/profiles"
profiles_raw = {
    data["name"]: data
    for data in (json.loads(p.read_text()) for p in sorted(profile_dir.glob("*.json")))
}
profile_names = list(profiles_raw.keys())
router_profile_names = [name for name in profile_names if name != "generic"]

router_profile_context = "\n".join(
    f"- {p['name']} ({p['display_name']}): {p['description']}"
    for p in profiles_raw.values()
    if p["name"] in router_profile_names
)
print(router_profile_context)


# %% [markdown]
# ## Classification Tool
#
# `classify(idea, context)` — separate LLM call that uses token-level `logprobs`
# to build a calibrated distribution, instead of asking the model to invent percentages in JSON.
#

# %%
class ProfileScore(BaseModel):
    profile_name: str
    probability: int = Field(ge=0, le=100)


CLASSIFIER_LABELS = {
    "A": "marketplace_platform",
    "B": "subscription_recurring",
    "C": "project_contract",
    "D": "unit_production",
    "E": "transactional_retail",
}
LABEL_PROB_SMOOTHING = 0.25

CLASSIFIER_PROMPT = (
    "Classify the main revenue model into one of these concrete profiles:\n"
    + "\n".join(f"{label} = {profile}" for label, profile in CLASSIFIER_LABELS.items())
    + "\n\n"
    + router_profile_context
    + "\n\nIf multiple revenue models are present, choose the strongest primary model. "
    + "If unclear, choose the closest concrete model rather than a fallback. "
    + "Reply with exactly one character: A, B, C, D, or E."
)


def _uniform_distribution() -> list[ProfileScore]:
    base = 100 // len(router_profile_names)
    remainder = 100 - base * len(router_profile_names)
    return [
        ProfileScore(profile_name=name, probability=base + (1 if i < remainder else 0))
        for i, name in enumerate(router_profile_names)
    ]


def _probs_to_percent_distribution(prob_map: dict[str, float]) -> list[ProfileScore]:
    total = sum(max(prob_map.get(name, 0.0), 0.0) for name in router_profile_names)
    if total <= 0:
        return _uniform_distribution()

    normalized = {name: max(prob_map.get(name, 0.0), 0.0) / total for name in router_profile_names}
    raw = {name: normalized[name] * 100 for name in router_profile_names}
    whole = {name: int(math.floor(value)) for name, value in raw.items()}
    missing = 100 - sum(whole.values())
    ranked = sorted(router_profile_names, key=lambda name: (raw[name] - whole[name], raw[name]), reverse=True)
    for name in ranked[:missing]:
        whole[name] += 1

    return [ProfileScore(profile_name=name, probability=whole[name]) for name in router_profile_names]


def _extract_label_probs(choice, allowed_labels: set[str]) -> dict[str, float]:
    content_logprobs = choice.logprobs.content if choice.logprobs else None
    if not content_logprobs:
        raise RuntimeError("No logprobs returned")

    token_info = content_logprobs[0]
    probs: dict[str, float] = {}
    chosen = token_info.token.strip()
    if chosen in allowed_labels:
        probs[chosen] = math.exp(token_info.logprob)

    for alt in token_info.top_logprobs or []:
        token = alt.token.strip()
        if token in allowed_labels:
            probs[token] = max(probs.get(token, 0.0), math.exp(alt.logprob))

    total = sum(probs.values())
    if total <= 0:
        raise RuntimeError(
            f"First token {token_info.token!r} produced no allowed-label signal"
        )

    observed = {label: probs.get(label, 0.0) / total for label in allowed_labels}
    uniform = 1.0 / len(allowed_labels)
    return {
        label: (1 - LABEL_PROB_SMOOTHING) * observed.get(label, 0.0)
        + LABEL_PROB_SMOOTHING * uniform
        for label in allowed_labels
    }


def _classify_one_token(system_prompt: str, user_text: str, labels: set[str]) -> dict[str, float]:
    kwargs = {
        "model": CLASSIFIER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "max_completion_tokens": 32,
        "logprobs": True,
        "top_logprobs": 5,
    }
    if not _IS_REASONING:
        kwargs["temperature"] = 0
    response = client.chat.completions.create(**kwargs)
    return _extract_label_probs(response.choices[0], labels)


def _classify_user_text(idea: str, context: str = "") -> str:
    user_text = f"Idea:\n{idea}"
    if context:
        user_text += f"\n\nUser-confirmed details:\n{context}"
    return user_text


def _route_reasoning(distribution: list[ProfileScore]) -> str:
    ranked = sorted(distribution, key=lambda x: -x.probability)
    top = ranked[0]
    second = ranked[1]
    if top.probability >= 80:
        return f"The strongest token-level support points to {top.profile_name} as the main revenue model."
    return (
        f"The top concrete model is {top.profile_name}, with {second.profile_name} "
        "as the nearest secondary candidate."
    )


def classify(idea: str, context: str = "") -> dict:
    """Classify a business idea across concrete revenue model profiles."""
    user_text = _classify_user_text(idea, context)

    try:
        label_probs = _classify_one_token(CLASSIFIER_PROMPT, user_text, set(CLASSIFIER_LABELS))
        combined = {
            profile: label_probs.get(label, 0.0)
            for label, profile in CLASSIFIER_LABELS.items()
        }
    except RuntimeError as exc:
        combined = {name: 1.0 for name in router_profile_names}
        classifier_error = str(exc)
    else:
        classifier_error = None

    distribution = _probs_to_percent_distribution(combined)
    distribution_map = {s.profile_name: s.probability for s in distribution}
    evidence = {
        "classifier": {
            CLASSIFIER_LABELS[label]: round(combined.get(profile, 0.0), 4)
            for label, profile in sorted(CLASSIFIER_LABELS.items())
        }
    }
    if classifier_error:
        evidence["classifier_error"] = classifier_error

    return {
        "distribution": distribution_map,
        "reasoning": _route_reasoning(distribution),
        "evidence": evidence,
    }


# Quick test
print(json.dumps(classify("B2B SaaS for marketing analytics"), indent=2, ensure_ascii=False))

# %% [markdown]
# ## Tool Schemas & Execution
#

# %%
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "classify",
            "description": (
                "Classify a business idea into concrete revenue model profiles. "
                "Returns probability distribution across 5 profiles and reasoning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "idea": {
                        "type": "string",
                        "description": "The business idea to classify",
                    },
                    "context": {
                        "type": "string",
                        "description": "Additional context gathered from user clarifications (optional)",
                    },
                },
                "required": ["idea"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Ask the user a short clarifying question about their business "
                "with 2-3 answer options. Each option should map to a different revenue profile."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Short question (max 15 words), no jargon",
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 3,
                        "description": "Answer options (max 8 words each)",
                    },
                },
                "required": ["question", "options"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_decision",
            "description": (
                "Record a short public explanation of your current belief and next step. "
                "Call this before every classify, ask_user, or submit_final_answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "What you currently believe about the business model",
                    },
                    "top_hypotheses": {
                        "type": "array",
                        "items": {"type": "string", "enum": router_profile_names},
                        "minItems": 1,
                        "maxItems": 2,
                        "description": "Top concrete candidate profiles right now",
                    },
                    "uncertainty": {
                        "type": "string",
                        "description": "What is still unclear or what signal is missing",
                    },
                    "next_action": {
                        "type": "string",
                        "enum": ["classify", "ask_user", "submit_final_answer"],
                    },
                    "why_this_action": {
                        "type": "string",
                        "description": "Why this next action is the best move now",
                    },
                },
                "required": [
                    "summary",
                    "top_hypotheses",
                    "uncertainty",
                    "next_action",
                    "why_this_action",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_final_answer",
            "description": "Submit the final classification result. Call this when you are ready.",
            "parameters": {
                "type": "object",
                "properties": {
                    "profiles": {
                        "type": "array",
                        "items": {"type": "string", "enum": router_profile_names},
                        "minItems": 1,
                        "maxItems": 2,
                        "description": "One or two concrete profiles, ordered by importance",
                    },
                    "confidence": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                    },
                    "reasoning": {
                        "type": "string",
                    },
                },
                "required": ["profiles", "confidence", "reasoning"],
                "additionalProperties": False,
            },
        },
    },
]


def interactive_ask(question: str, options: list[str]) -> str:
    """Interactive answer collection via input()."""
    print(f"\n{question}")
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    raw = input("> ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1]
    return raw


def execute_tool(name: str, args: dict, answer_fn) -> str:
    """Dispatch tool call and return result as string."""
    if name == "classify":
        result = classify(args["idea"], args.get("context", ""))
        return json.dumps(result, ensure_ascii=False)
    elif name == "ask_user":
        return answer_fn(args["question"], args["options"])
    elif name == "log_decision":
        return json.dumps(args, ensure_ascii=False)
    else:
        return f"Error: unknown tool '{name}'"


# %% [markdown]
# ## System Prompt
#

# %%
SYSTEM_PROMPT = f"""You classify business ideas into concrete revenue model profiles.

Available profiles:
{router_profile_context}

Main requirement: the reasoning trail must not be hidden.
Before EVERY action, call log_decision first and publicly record:
- current hypothesis
- 1-2 top_hypotheses
- what is missing for confidence
- why the next step is the best one right now

This is not hidden chain-of-thought. A short observable decision log entry is needed for the user.
log_decision can be called either in the same batch tool calls as the next action, or as a separate step immediately before it.

Process:
1. First call log_decision, then classify(idea) for the initial assessment
2. The classifier output is smoothed across 5 labels, so its top-label probability is capped at 80%. A top probability of 80% means the classifier is highly confident — treat it as equivalent to ≥90% raw confidence. If the top profile reaches 80% AND the idea has enough product/monetization detail to distinguish it from other businesses with the same revenue model, call log_decision and submit_final_answer.
3. If the distribution is diffuse or you see a multi-model pattern, call log_decision again and then ask_user for clarification
4. After the user replies, call log_decision again and then classify with updated context
5. If no single profile is clearly confident after clarification or the question limit, submit the top 2 concrete profiles ordered by importance
6. Maximum 5 user questions

Sparse idea handling:
- A "sparse idea" has fewer than ~10 meaningful words about what the product does, who uses it, or what problem it solves. Examples: "An app for people", "A platform for businesses", "A tool for users".
- For sparse ideas, the FIRST clarifying question MUST elicit a substantive product description — what category of product it is, what problem it solves, or who the target user is. Options must describe DIFFERENT KINDS OF PRODUCTS, not different revenue mechanics.
- Good first-question options for an app: "Productivity / work tool", "Health / wellness", "Social / community", "Entertainment / media", "Finance / commerce".
- BAD first-question options (these disguise a revenue question as a product question): "Connect buyers and sellers", "Ongoing tools or content", "One-time service or purchase", "Take a cut of transactions".
- Ask about revenue mechanics only AFTER the idea is concrete enough to distinguish from other businesses with the same revenue model.

Question rules:
- Short (≤15 words), 2-3 answer options (≤8 words each)
- No jargon (SaaS, marketplace, subscription)
- Each option must correspond to a different concrete profile
- Do not repeat questions

Final answer rules:
- Return profiles as an array with 1 or 2 concrete profiles
- Never return more than 2 profiles
- Never include a fallback or unclear profile
- Keep confidence as a single overall score for the returned profile set

When ready to answer, first call log_decision, then submit_final_answer with profiles, confidence, and rationale."""

print(SYSTEM_PROMPT[:500], "...")

# %% [markdown]
# ## Agentic Loop
#

# %%
MAX_ITERATIONS = 15


def _distribution_changes(current: dict[str, int], previous: dict[str, int] | None) -> list[str]:
    if previous is None:
        return []

    changes = []
    for name, prob in current.items():
        delta = prob - previous.get(name, 0)
        if delta:
            sign = "+" if delta > 0 else ""
            changes.append((abs(delta), f"{name} {sign}{delta}"))

    return [label for _, label in sorted(changes, reverse=True)[:3]]


def _profiles_from_distribution(distribution: dict[str, int]) -> list[str]:
    ranked = sorted(
        ((name, prob) for name, prob in distribution.items() if name in router_profile_names),
        key=lambda item: -item[1],
    )
    if not ranked:
        return []
    if ranked[0][1] >= 80 or len(ranked) == 1:
        return [ranked[0][0]]
    return [name for name, _ in ranked[:2]]


def _fallback_final(reasoning: str, distribution: dict[str, int] | None = None) -> dict:
    if distribution:
        profiles = _profiles_from_distribution(distribution)
        if profiles:
            confidence = max(distribution.get(profile, 0) for profile in profiles)
            return {
                "profiles": profiles,
                "confidence": confidence,
                "reasoning": reasoning,
            }
    return {
        "profiles": [],
        "confidence": 0,
        "reasoning": reasoning,
        "error": "Router stopped before any concrete classification was available.",
    }


def run_agentic_router(idea: str, answer_fn=None) -> tuple[dict, list[dict]]:
    """
    Run the agentic router loop.

    The agent autonomously decides when to classify, ask questions, or stop.
    answer_fn(question, options) -> str  collects answers (interactive or scripted).
    Returns (final_result_dict, trace).
    """
    if answer_fn is None:
        answer_fn = interactive_ask

    trace: list[dict] = []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": idea},
    ]
    last_distribution: dict[str, int] | None = None
    pending_decision: dict | None = None

    for iteration in range(MAX_ITERATIONS):
        kwargs = {
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "max_completion_tokens": 4000 if _IS_REASONING else 2000,
        }
        if not _IS_REASONING:
            kwargs["temperature"] = 0.3
        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message

        assistant_text = (msg.content or "").strip() if isinstance(msg.content, str) else ""
        if assistant_text:
            trace.append({
                "type": "assistant_note",
                "iteration": iteration + 1,
                "output": assistant_text,
            })

        if msg.tool_calls:
            tool_names = [tc.function.name for tc in msg.tool_calls]
            non_logging_calls = [name for name in tool_names if name != "log_decision"]
            next_action = non_logging_calls[0] if non_logging_calls else None
            has_inline_decision = tool_names[0] == "log_decision"
            has_matching_pending_decision = (
                pending_decision is not None
                and next_action is not None
                and pending_decision.get("next_action") == next_action
            )
            if next_action and not has_inline_decision and not has_matching_pending_decision:
                trace.append({
                    "type": "protocol_warning",
                    "iteration": iteration + 1,
                    "output": "Agent tried to act without first explaining the decision.",
                })
                messages.append({
                    "role": "system",
                    "content": (
                        "Protocol reminder: before every classify, ask_user, or submit_final_answer, "
                        "you must first call log_decision. Try again now."
                    ),
                })
                continue

            messages.append(msg)
            for tc in msg.tool_calls:
                name = tc.function.name
                args = json.loads(tc.function.arguments)

                if name == "submit_final_answer":
                    if pending_decision and pending_decision.get("next_action") == name:
                        pending_decision = None
                    profiles = [profile for profile in args.get("profiles", []) if profile in router_profile_names][:2]
                    if not profiles:
                        final = _fallback_final(
                            "Agent submitted no concrete profiles; derived fallback from last distribution.",
                            last_distribution,
                        )
                    else:
                        final = {**args, "profiles": profiles}
                    trace.append({
                        "type": "final",
                        "iteration": iteration + 1,
                        "input": None,
                        "output": final,
                    })
                    return final, trace

                result_str = execute_tool(name, args, answer_fn)

                if name == "log_decision":
                    pending_decision = args
                    trace.append({
                        "type": "decision",
                        "iteration": iteration + 1,
                        "input": args,
                    })
                elif name == "classify":
                    result = json.loads(result_str)
                    trace.append({
                        "type": "classify",
                        "iteration": iteration + 1,
                        "input": args,
                        "output": result,
                        "changes": _distribution_changes(result["distribution"], last_distribution),
                    })
                    if pending_decision and pending_decision.get("next_action") == name:
                        pending_decision = None
                    last_distribution = result["distribution"]
                elif name == "ask_user":
                    trace.append({
                        "type": "ask_user",
                        "iteration": iteration + 1,
                        "input": args,
                        "output": result_str,
                    })
                    if pending_decision and pending_decision.get("next_action") == name:
                        pending_decision = None

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                })
            continue

        final = _fallback_final(
            "Agent finished without submitting answer; derived profiles from last classification if available.",
            last_distribution,
        )
        trace.append({
            "type": "final",
            "iteration": iteration + 1,
            "input": None,
            "output": final,
        })
        return final, trace

    final = _fallback_final(
        "Max iterations reached; derived profiles from last classification if available.",
        last_distribution,
    )
    trace.append({
        "type": "final",
        "iteration": MAX_ITERATIONS,
        "input": None,
        "output": final,
    })
    return final, trace


def print_trace(trace: list[dict]) -> None:
    """Pretty-print the full trace of decisions, tool calls, and final answer."""
    print("=" * 72)
    print("TRACE")
    print("=" * 72)
    for i, step in enumerate(trace, 1):
        iteration = step.get("iteration", "?")

        if step["type"] == "decision":
            payload = step["input"]
            print(f"\n[{i}] ITERATION {iteration} DECISION")
            print(f"    summary: {payload['summary']}")
            print(f"    hypotheses: {', '.join(payload['top_hypotheses'])}")
            print(f"    uncertainty: {payload['uncertainty']}")
            print(f"    next action: {payload['next_action']}")
            print(f"    why: {payload['why_this_action']}")

        elif step["type"] == "classify":
            idea_preview = step["input"]["idea"][:70]
            ctx = step["input"].get("context", "")
            print(f"\n[{i}] ITERATION {iteration} CLASSIFY")
            print(f"    idea: {idea_preview}")
            if ctx:
                print(f"    context: {ctx[:160]}")
            dist = step["output"]["distribution"]
            for name, prob in sorted(dist.items(), key=lambda x: -x[1]):
                if prob > 0:
                    bar = "█" * (prob // 3)
                    print(f"    {name:<25} {prob:>3}%  {bar}")
            evidence = step["output"].get("evidence", {})
            classifier = evidence.get("classifier", {})
            if classifier:
                rendered = ", ".join(
                    f"{name}={prob:.1%}"
                    for name, prob in sorted(classifier.items(), key=lambda item: -item[1])
                    if prob > 0
                )
                print(f"    classifier split: {rendered}")
            if evidence.get("classifier_error"):
                print(f"    classifier warning: {evidence['classifier_error']}")
            if step.get("changes"):
                print(f"    changed vs previous: {', '.join(step['changes'])}")
            print(f"    classifier reasoning: {step['output']['reasoning'][:180]}")

        elif step["type"] == "ask_user":
            print(f"\n[{i}] ITERATION {iteration} ASK_USER")
            print(f"    Q: {step['input']['question']}")
            for opt in step["input"]["options"]:
                print(f"       - {opt}")
            print(f"    A: {step['output']}")

        elif step["type"] == "assistant_note":
            print(f"\n[{i}] ITERATION {iteration} ASSISTANT NOTE")
            print(f"    {step['output']}")

        elif step["type"] == "protocol_warning":
            print(f"\n[{i}] ITERATION {iteration} PROTOCOL WARNING")
            print(f"    {step['output']}")

        elif step["type"] == "final":
            print(f"\n[{i}] ITERATION {iteration} FINAL ANSWER")
            out = step["output"]
            print(f"    profiles:   {', '.join(out.get('profiles', [])) or '?'}")
            print(f"    confidence: {out.get('confidence', '?')}")
            print(f"    reasoning:  {out.get('reasoning', '?')}")
            if out.get("error"):
                print(f"    error:      {out['error']}")

    print("\n" + "=" * 72)


# %% [markdown]
# ## Interactive Demo
#
# Uncomment and run to classify a business idea interactively.
#

# %%
idea = "An app for people"
# idea ="A studio that builds custom websites and offers ready-made templates via subscription"
final, trace = run_agentic_router(idea)
print_trace(trace)


# %% [markdown]
# ## Acceptance Tests (Scripted)
#
# 4 test cases with scripted answers via LLM. Clear single-model cases assert exact one-profile outputs.
# The mixed-model case asserts only that the result contains 1-2 concrete profiles and never `generic`.
#

# %%
class OptionChoice(BaseModel):
    option_index: int = Field(ge=0, description="0-based index of the chosen option")


def make_scripted_answer(idea: str, target_profile: str):
    """Create an answer function that picks options matching target_profile via LLM."""

    def answer_fn(question: str, options: list[str]) -> str:
        options_text = "\n".join(f"{i}. {opt}" for i, opt in enumerate(options))
        kwargs = {
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are simulating a business owner. Target profile: {target_profile}.\n\n"
                        f"Profiles:\n{router_profile_context}\n\n"
                        "Pick the option (by 0-based index) closest to the target profile."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Idea: {idea}\n\n"
                        f"Question: {question}\n\n"
                        f"Options:\n{options_text}\n\n"
                        f"Which option best matches '{target_profile}'?"
                    ),
                },
            ],
            "response_format": OptionChoice,
            "max_completion_tokens": 2000 if _IS_REASONING else 200,
        }
        if not _IS_REASONING:
            kwargs["temperature"] = 0.0

        response = client.beta.chat.completions.parse(**kwargs)
        result = response.choices[0].message.parsed
        idx = min(result.option_index, len(options) - 1)
        chosen = options[idx]
        print(f"    [scripted] Q: {question} -> A: {chosen}")
        return chosen

    return answer_fn


# %%
TEST_CASES = [
    {
        "idea": "A service where we sell products, rent them out via subscription, take a resale commission, and do custom projects",
        "expected": None,
        "kind": "mixed",
    },
    {
        "idea": "B2B SaaS for marketing analytics",
        "expected": ["subscription_recurring"],
        "kind": "single",
    },
    {
        "idea": "Coffee shop in Novi Sad",
        "expected": ["transactional_retail"],
        "kind": "single",
    },
    {
        # subscription_recurring covers "regular-fee businesses"; unit_production is physical-goods-only
        "idea": "We lease out our own office spaces long-term",
        "expected": ["subscription_recurring"],
        "kind": "single",
    },
]

results = []
for tc in TEST_CASES:
    print(f"\n{'='*64}")
    print(f"IDEA: {tc['idea']}")
    print(f"EXPECTED: {tc['expected'] or '1-2 concrete profiles'}")
    print("-" * 64)

    target_profile = tc["expected"][0] if tc["expected"] else "transactional_retail"
    answer_fn = make_scripted_answer(tc["idea"], target_profile)
    final, trace = run_agentic_router(tc["idea"], answer_fn=answer_fn)
    print_trace(trace)

    actual = final.get("profiles", [])
    common_checks = (
        1 <= len(actual) <= 2
        and "generic" not in actual
        and all(profile in router_profile_names for profile in actual)
    )
    if tc["kind"] == "single":
        passed = common_checks and actual == tc["expected"]
    else:
        passed = common_checks

    results.append({
        "idea": tc["idea"][:50],
        "expected": tc["expected"] or "1-2 concrete profiles",
        "actual": actual,
        "passed": passed,
    })
    status = "PASS" if passed else "FAIL"
    print(f"\n>>> {status}: expected={tc['expected'] or '1-2 concrete profiles'}, got={actual}")

print(f"\n\n{'='*64}")
print("SUMMARY")
print(f"{'='*64}")
for r in results:
    mark = "✓" if r["passed"] else "✗"
    print(f"  {mark} {r['idea']:<50} expected={str(r['expected']):<35} got={r['actual']}")

passed_count = sum(1 for r in results if r["passed"])
total = len(results)
print(f"\n{passed_count}/{total} passed")

# %%
from collections import Counter, defaultdict
from statistics import mean
from typing import Literal


EVAL_DATASET = [
    {
        "idea": "B2B SaaS for marketing analytics, $99/seat/month",
        "label": "subscription_recurring",
        "group": "clear",
    },
    {
        "idea": "Cybersecurity monitoring platform with annual contracts",
        "label": "subscription_recurring",
        "group": "clear",
    },
    {
        "idea": "Coffee shop in Novi Sad selling drinks per order",
        "label": "transactional_retail",
        "group": "clear",
    },
    {
        "idea": "Online store selling phone accessories directly to consumers",
        "label": "transactional_retail",
        "group": "clear",
    },
    {
        "idea": "Boutique consultancy doing fixed-fee data migrations",
        "label": "project_contract",
        "group": "clear",
    },
    {
        "idea": "Design studio building custom brand identities per engagement",
        "label": "project_contract",
        "group": "clear",
    },
    {
        "idea": "Factory producing ceramic tiles sold wholesale",
        "label": "unit_production",
        "group": "clear",
    },
    {
        "idea": "Brewery making canned beverages sold by case to distributors",
        "label": "unit_production",
        "group": "clear",
    },
    {
        "idea": "Two-sided marketplace for tutoring with 20% commission",
        "label": "marketplace_platform",
        "group": "clear",
    },
    {
        "idea": "Booking platform connecting dog walkers and owners for a service fee",
        "label": "marketplace_platform",
        "group": "clear",
    },
    {"idea": "An app for people", "label": None, "group": "sparse"},
    {"idea": "A platform for businesses", "label": None, "group": "sparse"},
    {"idea": "A tool for users", "label": None, "group": "sparse"},
    {"idea": "A service for homeowners", "label": None, "group": "sparse"},
    {"idea": "A website for shoppers", "label": None, "group": "sparse"},
    {
        "idea": "We rent industrial robots to factories per usage hour",
        "label": "unit_production",
        "group": "negative",
    },
    {
        "idea": "Coworking space charging members monthly for desks",
        "label": "subscription_recurring",
        "group": "negative",
    },
    {
        "idea": "Custom furniture workshop selling unique handmade pieces per commission",
        "label": "project_contract",
        "group": "negative",
    },
    {
        "idea": "Online platform where we own all inventory and sell directly",
        "label": "transactional_retail",
        "group": "negative",
    },
    {
        "idea": "Bakery wholesaling pastries to cafes by the unit",
        "label": "unit_production",
        "group": "negative",
    },
    {
        "idea": "Cloud kitchen renting commercial kitchen slots to chefs hourly",
        "label": "marketplace_platform",
        "group": "negative",
    },
    {
        "idea": "Monthly coffee delivery subscription for office teams",
        "label": "subscription_recurring",
        "group": "phrasing",
        "set": "coffee_sub",
    },
    {
        "idea": "Households pay a recurring fee for fresh coffee shipped every month",
        "label": "subscription_recurring",
        "group": "phrasing",
        "set": "coffee_sub",
    },
    {
        "idea": "Coffee roaster sells members a prepaid monthly bean plan",
        "label": "subscription_recurring",
        "group": "phrasing",
        "set": "coffee_sub",
    },
    {
        "idea": "Marketplace connecting homeowners with plumbers and taking a 15% commission",
        "label": "marketplace_platform",
        "group": "phrasing",
        "set": "plumber_market",
    },
    {
        "idea": "App matches plumbing jobs to local contractors and keeps a service fee",
        "label": "marketplace_platform",
        "group": "phrasing",
        "set": "plumber_market",
    },
    {
        "idea": "Homeowners post repair requests and plumbers pay us a cut of each booked job",
        "label": "marketplace_platform",
        "group": "phrasing",
        "set": "plumber_market",
    },
    {
        "idea": "Bookkeeping firm completes fixed-fee cleanup engagements for small businesses",
        "label": "project_contract",
        "group": "phrasing",
        "set": "bookkeep_project",
    },
    {
        "idea": "Accountants deliver one-off bookkeeping migrations under scoped project contracts",
        "label": "project_contract",
        "group": "phrasing",
        "set": "bookkeep_project",
    },
    {
        "idea": "Finance ops team charges a set price for each bookkeeping setup project",
        "label": "project_contract",
        "group": "phrasing",
        "set": "bookkeep_project",
    },
    {
        "idea": "Bicycle manufacturer wholesales finished bikes to retailers",
        "label": "unit_production",
        "group": "phrasing",
        "set": "bike_unit",
    },
    {
        "idea": "Factory builds commuter bikes and sells each unit in bulk orders",
        "label": "unit_production",
        "group": "phrasing",
        "set": "bike_unit",
    },
    {
        "idea": "Workshop produces e-bikes for distributors at per-bike wholesale pricing",
        "label": "unit_production",
        "group": "phrasing",
        "set": "bike_unit",
    },
]


class EvalQuestionType(BaseModel):
    question_type: Literal["product_question", "revenue_question"]


def classify_eval_question_type(question: str, options: list[str]) -> str:
    options_text = "\n".join(f"{i}. {opt}" for i, opt in enumerate(options))
    kwargs = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Classify the clarifying question. "
                    "Use product_question if it asks what the product does, who uses it, "
                    "the customer/problem/category, or product type. "
                    "Use revenue_question if it asks how money flows, pricing, billing, "
                    "commission, transaction structure, ownership, or contract mechanics."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nOptions:\n{options_text}",
            },
        ],
        "response_format": EvalQuestionType,
        "max_completion_tokens": 2000 if _IS_REASONING else 200,
    }
    if not _IS_REASONING:
        kwargs["temperature"] = 0.0

    response = client.beta.chat.completions.parse(**kwargs)
    return response.choices[0].message.parsed.question_type


print(
    "Classifier sanity product:",
    classify_eval_question_type(
        "What kind of product is this?",
        ["Work productivity tool", "Health service", "Social app"],
    ),
)
print(
    "Classifier sanity revenue:",
    classify_eval_question_type(
        "How do customers pay you?",
        ["Monthly fee", "Per transaction", "Fixed project price"],
    ),
)


EVAL_RESULTS = []
for idx, case in enumerate(EVAL_DATASET, 1):
    idea = case["idea"]
    target = case["label"] or "subscription_recurring"
    final = {}
    trace = []
    error = None

    print(f"\n[{idx}/{len(EVAL_DATASET)}] {case['group']}: {idea}")
    try:
        final, trace = run_agentic_router(
            idea,
            answer_fn=make_scripted_answer(idea, target),
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"    ERROR: {error}")

    ask_steps = [step for step in trace if step.get("type") == "ask_user"]
    qa_pairs = [
        {
            "question": step["input"].get("question"),
            "options": step["input"].get("options", []),
            "answer": step.get("output"),
        }
        for step in ask_steps
    ]
    first_question = qa_pairs[0] if qa_pairs else None
    first_question_type = None

    if case["group"] == "sparse" and first_question:
        try:
            first_question_type = classify_eval_question_type(
                first_question["question"],
                first_question["options"],
            )
        except Exception as exc:
            first_question_type = f"error: {type(exc).__name__}: {exc}"
            print(f"    Q1 classifier error: {first_question_type}")

    profiles = final.get("profiles", []) if isinstance(final, dict) else []
    confidence = final.get("confidence") if isinstance(final, dict) else None
    result = {
        "idea": idea,
        "group": case["group"],
        "set": case.get("set"),
        "label": case["label"],
        "profiles": profiles,
        "confidence": confidence,
        "ask_count": len(ask_steps),
        "first_question": first_question["question"] if first_question else None,
        "first_options": first_question["options"] if first_question else None,
        "first_question_type": first_question_type,
        "qa_pairs": qa_pairs,
        "error": error or (final.get("error") if isinstance(final, dict) else None),
    }
    EVAL_RESULTS.append(result)
    print(
        f"    -> profiles={profiles} confidence={confidence} "
        f"asks={len(ask_steps)} q1_type={first_question_type}"
    )


assert len(EVAL_DATASET) == 33

eval_results_path = project_root / "notebooks" / "eval_results.json"
eval_results_path.write_text(json.dumps(EVAL_RESULTS, indent=2, ensure_ascii=False))
print(f"\nSaved compact eval results to {eval_results_path}")


def eval_final_profile(row: dict) -> str | None:
    return row["profiles"][0] if row.get("profiles") else None


def eval_is_correct(row: dict) -> bool:
    return row.get("label") is not None and eval_final_profile(row) == row["label"]


def eval_fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


accuracy_rows = {}
for group in ["clear", "negative", "phrasing"]:
    rows = [row for row in EVAL_RESULTS if row["group"] == group and row["label"] is not None]
    correct = sum(eval_is_correct(row) for row in rows)
    accuracy_rows[group] = {"correct": correct, "n": len(rows), "accuracy": eval_fraction(correct, len(rows))}

labeled_rows = [row for row in EVAL_RESULTS if row["label"] is not None]
calibration_rows = [row for row in labeled_rows if row.get("confidence") is not None]
calibration_errors = [
    abs((row["confidence"] / 100) - (1 if eval_is_correct(row) else 0))
    for row in calibration_rows
]
mean_abs_error = mean(calibration_errors) if calibration_errors else None

confidence_bins = {
    ">=80": [row for row in calibration_rows if row["confidence"] >= 80],
    "<80": [row for row in calibration_rows if row["confidence"] < 80],
}

question_rows = {}
for group in ["clear", "sparse", "negative", "phrasing"]:
    rows = [row for row in EVAL_RESULTS if row["group"] == group]
    counts = [row["ask_count"] for row in rows]
    question_rows[group] = {
        "mean": mean(counts) if counts else 0.0,
        "max": max(counts) if counts else 0,
        "n": len(counts),
    }

sparse_rows = [row for row in EVAL_RESULTS if row["group"] == "sparse"]
sparse_product_count = sum(row.get("first_question_type") == "product_question" for row in sparse_rows)
sparse_quality = eval_fraction(sparse_product_count, len(sparse_rows))

phrasing_by_set = defaultdict(list)
for row in EVAL_RESULTS:
    if row["group"] == "phrasing":
        phrasing_by_set[row["set"]].append(row)

phrasing_consistency = {}
for set_name, rows in sorted(phrasing_by_set.items()):
    final_profiles = [eval_final_profile(row) for row in rows]
    modal_candidates = [profile for profile in final_profiles if profile is not None]
    if modal_candidates:
        modal_profile = Counter(modal_candidates).most_common(1)[0][0]
        consistency = sum(profile == modal_profile for profile in final_profiles) / len(rows)
    else:
        modal_profile = None
        consistency = 0.0
    phrasing_consistency[set_name] = {
        "modal_profile": modal_profile,
        "consistency": consistency,
        "n": len(rows),
    }
mean_phrasing_consistency = (
    mean(item["consistency"] for item in phrasing_consistency.values())
    if phrasing_consistency else 0.0
)

mismatches = [
    row for row in labeled_rows
    if eval_final_profile(row) != row["label"]
]

print("\n" + "=" * 72)
print("EVALUATION SUMMARY")
print("=" * 72)
print("Accuracy by group")
for group, stats in accuracy_rows.items():
    print(f"  {group:<10} {stats['accuracy']:.3f} ({stats['correct']}/{stats['n']})")

print("\nCalibration")
if mean_abs_error is None:
    print("  Mean |confidence/100 - correct|: n/a")
else:
    print(
        "  Mean |confidence/100 - correct|: "
        f"{mean_abs_error:.3f} (n={len(calibration_rows)}/{len(labeled_rows)} labeled)"
    )
for bin_name, rows in confidence_bins.items():
    correct = sum(eval_is_correct(row) for row in rows)
    acc = eval_fraction(correct, len(rows))
    print(f"  Confidence {bin_name:<4} accuracy: {acc:.3f} ({correct}/{len(rows)})")

print("\nQuestions per idea")
for group, stats in question_rows.items():
    print(f"  {group:<10} mean={stats['mean']:.2f} max={stats['max']} n={stats['n']}")

print("\nSparse first-question quality")
print(f"  product_question fraction: {sparse_quality:.3f} ({sparse_product_count}/{len(sparse_rows)}), target=1.0")

print("\nPhrasing consistency")
for set_name, stats in phrasing_consistency.items():
    print(
        f"  {set_name:<16} {stats['consistency']:.3f} "
        f"modal={stats['modal_profile']} n={stats['n']}"
    )
print(f"  mean             {mean_phrasing_consistency:.3f}, target=1.0")

print("\nMismatches")
if not mismatches:
    print("  None")
else:
    for row in mismatches:
        print(
            f"  idea={row['idea']} | expected={row['label']} | "
            f"actual={eval_final_profile(row)} | confidence={row['confidence']} | "
            f"asks={row['ask_count']}"
        )

lowest_group = min(accuracy_rows.items(), key=lambda item: item[1]["accuracy"])
if mean_abs_error is None:
    calibration_text = "Calibration could not be computed because no labeled run returned confidence."
elif mean_abs_error < 0.10:
    calibration_text = f"Calibration is good by the stated threshold (MAE {mean_abs_error:.3f} < 0.10)."
elif mean_abs_error < 0.15:
    calibration_text = f"Calibration is acceptable by the stated threshold (MAE {mean_abs_error:.3f} < 0.15)."
else:
    calibration_text = f"Calibration is outside the acceptable threshold (MAE {mean_abs_error:.3f} >= 0.15)."

investigate = "No individual labeled mismatch stands out." if not mismatches else max(
    mismatches,
    key=lambda row: row["confidence"] if row.get("confidence") is not None else -1,
)
if isinstance(investigate, dict):
    investigate_text = (
        "Highest-confidence mismatch to investigate: "
        f"{investigate['idea']} expected {investigate['label']} "
        f"but got {eval_final_profile(investigate)} at {investigate['confidence']} confidence."
    )
else:
    investigate_text = investigate

print("\nINTERPRETATION")
print(f"1. Lowest accuracy group: {lowest_group[0]} at {lowest_group[1]['accuracy']:.3f} ({lowest_group[1]['correct']}/{lowest_group[1]['n']}).")
print(f"2. {calibration_text}")
print(f"3. Sparse Q1 quality is {'100%' if sparse_quality == 1.0 else f'{sparse_quality:.1%}'} product_question.")
print(f"4. Phrasing consistency mean is {mean_phrasing_consistency:.3f} across {len(phrasing_consistency)} sets.")
print(f"5. {investigate_text}")


# %%
