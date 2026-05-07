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

# %%
import json
import math
import sys
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv
from openai import OpenAI
from openai.lib._parsing._responses import type_to_text_format_param

project_root = next(
    base for base in [Path.cwd(), *Path.cwd().parents]
    if (base / "src/venturescope").exists()
)
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from venturescope.schema.business import BusinessSchema

load_dotenv(project_root / ".env")
client = OpenAI()

MODEL = "gpt-5.4"

def _call_structured(
    model_cls,
    *,
    messages: list[dict],
    temperature: float,
    max_output_tokens: int = 400,
    retries: int = 2,
):
    """Call Responses API and retry if the model returns invalid/truncated JSON."""
    fmt = type_to_text_format_param(model_cls)
    last_error = None
    retry_messages = list(messages)

    for attempt in range(retries + 1):
        response = client.responses.create(
            model=MODEL,
            input=retry_messages,
            text={"format": fmt},
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        output_text = response.output_text.strip()
        try:
            return model_cls.model_validate_json(output_text)
        except ValidationError as exc:
            last_error = exc
            if attempt == retries:
                preview = output_text[:500].replace("\n", "\\n")
                raise RuntimeError(
                    f"{model_cls.__name__} parse failed after {retries + 1} attempts. "
                    f"Last error: {exc}. Output preview: {preview}"
                ) from exc

            retry_messages = [
                *messages,
                {
                    "role": "system",
                    "content": (
                        "Your previous answer was invalid or truncated JSON. "
                        "Return valid JSON only, matching the schema exactly. "
                        "Do not add explanations. Stop immediately after the final closing brace."
                    ),
                },
            ]

    raise RuntimeError(f"{model_cls.__name__} parse failed: {last_error}")


# %%
profile_dir = project_root / "src/venturescope/schema/profiles"
profiles_raw = {
    data["name"]: data
    for data in (json.loads(p.read_text()) for p in sorted(profile_dir.glob("*.json")))
}
profile_context = "\n".join(
    f"- {p['name']} ({p['display_name']}): {p['description']}"
    for p in profiles_raw.values()
)
print(profile_context)


# %%

# %% [markdown]
# ### Ячейка 3 — Router с распределением по профилям

# %%
class ProfileScore(BaseModel):
    profile_name: str
    probability: int = Field(ge=0, le=100)

class RouterResult(BaseModel):
    distribution: list[ProfileScore]
    reasoning: str

    @property
    def top(self) -> ProfileScore:
        return max(self.distribution, key=lambda s: s.probability)

    @property
    def confidence(self) -> int:
        return self.top.probability

    @property
    def profile_name(self) -> str:
        return self.top.profile_name

    def __str__(self) -> str:
        lines = [f"TOP: {self.profile_name} ({self.confidence}%)"]
        lines.append(f"Reasoning: {self.reasoning}")
        lines.append("Distribution:")
        for s in sorted(self.distribution, key=lambda x: -x.probability):
            bar = "█" * (s.probability // 3)
            lines.append(f"  {s.profile_name:<25} {s.probability:>3}%  {bar}")
        total = sum(s.probability for s in self.distribution)
        flag = "ok" if total == 100 else "WARNING"
        lines.append(f"  {'— sum —':<25} {total:>3}%  ({flag})")
        return "\n".join(lines)

class ImpliedProfile(BaseModel):
    profile_name: str

profile_names = list(profiles_raw.keys())
STEP1_LABELS = {"G": "generic", "S": "specific"}
STEP2_LABELS = {
    "A": "marketplace_platform",
    "B": "subscription_recurring",
    "C": "project_contract",
    "D": "unit_production",
    "E": "transactional_retail",
}
LABEL_PROB_SMOOTHING = 0.25

def _generic_result(reasoning: str) -> RouterResult:
    return RouterResult(
        distribution=[
            ProfileScore(profile_name="generic", probability=100),
            *[
                ProfileScore(profile_name=p, probability=0)
                for p in profile_names
                if p != "generic"
            ],
        ],
        reasoning=reasoning,
    )

STEP1_PROMPT = (
    "Classify whether the main revenue model is:\n"
    "G = generic / unclear / mixed / no single dominant model\n"
    "S = one clear specific business model\n\n"
    "If the conversation history points to multiple different revenue models, choose G. "
    "Reply with exactly one character: G or S."
)

STEP2_PROMPT = (
    "Classify the main revenue model:\n"
    + "\n".join(f"{label} = {profile}" for label, profile in STEP2_LABELS.items())
    + "\n\n"
    + profile_context
    + "\n\nReply with exactly one character: A, B, C, D, or E."
)

def _one_hot_distribution(profile_name: str) -> list[ProfileScore]:
    return [
        ProfileScore(profile_name=name, probability=100 if name == profile_name else 0)
        for name in profile_names
    ]

def _probs_to_percent_distribution(prob_map: dict[str, float]) -> list[ProfileScore]:
    total = sum(max(prob_map.get(name, 0.0), 0.0) for name in profile_names)
    if total <= 0:
        return _one_hot_distribution("generic")

    normalized = {name: max(prob_map.get(name, 0.0), 0.0) / total for name in profile_names}
    raw = {name: normalized[name] * 100 for name in profile_names}
    whole = {name: int(math.floor(value)) for name, value in raw.items()}
    missing = 100 - sum(whole.values())
    ranked = sorted(profile_names, key=lambda name: (raw[name] - whole[name], raw[name]), reverse=True)
    for name in ranked[:missing]:
        whole[name] += 1

    return [ProfileScore(profile_name=name, probability=whole[name]) for name in profile_names]

def _route_context_text(extra_context: list[dict] | None = None) -> str:
    if not extra_context:
        return ""
    return "\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in extra_context
    )

def _extract_label_probs(choice, allowed_labels: set[str]) -> dict[str, float]:
    content_logprobs = choice.logprobs.content
    if not content_logprobs:
        raise RuntimeError("No logprobs returned")

    for token_info in content_logprobs:
        probs: dict[str, float] = {}
        chosen = token_info.token.strip()
        if chosen in allowed_labels:
            probs[chosen] = math.exp(token_info.logprob)

        for alt in token_info.top_logprobs or []:
            token = alt.token.strip()
            if token in allowed_labels:
                probs[token] = max(probs.get(token, 0.0), math.exp(alt.logprob))

        total = sum(probs.values())
        if total > 0:
            observed = {label: probs.get(label, 0.0) / total for label in allowed_labels}
            uniform = 1.0 / len(allowed_labels)
            return {
                label: (1 - LABEL_PROB_SMOOTHING) * observed.get(label, 0.0)
                + LABEL_PROB_SMOOTHING * uniform
                for label in allowed_labels
            }

    raise RuntimeError("No allowed label probabilities found")

def _classify_one_token(system_prompt: str, user_text: str, labels: set[str]) -> dict[str, float]:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        temperature=0,
        max_completion_tokens=4,
        logprobs=True,
        top_logprobs=5,
    )
    return _extract_label_probs(response.choices[0], labels)

def _route_reasoning(distribution: list[ProfileScore]) -> str:
    ranked = sorted(distribution, key=lambda x: -x.probability)
    top = ranked[0]
    second = ranked[1]
    if top.profile_name == "generic":
        return "Token-level classification suggests the idea is mixed, unclear, or lacks a single dominant revenue model."
    if second.profile_name == "generic" and second.probability >= 20:
        return f"The strongest support is for {top.profile_name}, though some probability remains on a mixed or unclear interpretation."
    return f"The strongest token-level support points to {top.profile_name} as the main revenue model."

def route(idea: str, extra_context: list[dict] | None = None) -> RouterResult:
    context_text = _route_context_text(extra_context)
    user_text = f"Idea:\n{idea}"
    if context_text:
        user_text += f"\n\nConversation context:\n{context_text}"

    step1 = _classify_one_token(STEP1_PROMPT, user_text, set(STEP1_LABELS))
    result = {name: 0.0 for name in profile_names}
    result["generic"] = step1.get("G", 0.0)

    p_specific = step1.get("S", 0.0)
    if p_specific > 0:
        step2 = _classify_one_token(STEP2_PROMPT, user_text, set(STEP2_LABELS))
        for label, profile in STEP2_LABELS.items():
            result[profile] = p_specific * step2.get(label, 0.0)

    distribution = _probs_to_percent_distribution(result)
    return RouterResult(distribution=distribution, reasoning=_route_reasoning(distribution))

def infer_answer_profile(
    idea: str,
    question: str,
    answer: str,
    previous_answers: list[tuple[str, str, str]] | None = None,
) -> str:
    history_block = ""
    if previous_answers:
        history_block = (
            "\n=== PREVIOUS ANSWERS ===\n"
            + "\n".join(
                f"Q: {q}\nA: {a}\n→ classified as: {p}"
                for q, a, p in previous_answers
            )
            + "\n\nBe consistent: if the new answer describes the SAME revenue model as a previous answer "
            "(even in different words), return the SAME profile."
        )

    result = _call_structured(
        ImpliedProfile,
        messages=[
            {
                "role": "system",
                "content": (
                    "Map the user's answer to the ONE profile it most strongly implies as the main revenue model. "
                    "Use generic if the answer is unclear, mixed, or implies multiple models.\n\n"
                    + profile_context
                    + history_block
                ),
            },
            {
                "role": "user",
                "content": f"Idea: {idea}\nQuestion: {question}\nAnswer: {answer}",
            },
        ],
        temperature=0.0,
        max_output_tokens=80,
    )
    return result.profile_name

print(route("B2B SaaS for marketing analytics"))


# %% [markdown]
# ### Cell 4 — Probe with answer options
#

# %%
class QuestionWithOptions(BaseModel):
    question: str
    options: list[str] = Field(min_length=2, max_length=3)

class ProbeResult(BaseModel):
    question: QuestionWithOptions

probe_prompt = (
    "You are helping someone describe their business idea. Ask exactly one "
    "short clarifying question. Each question's answer options must map to "
    "DIFFERENT profiles from the list below — one option per distinct "
    "profile, no ambiguous options that fit multiple profiles.\n\n"
    + profile_context + "\n\n"
    "Options should be short (max 8 words), sound like natural answers "
    "about the business, not labels. Do NOT mention profile names or "
    "business jargon (SaaS, marketplace, subscription, platform). "
    "Do NOT repeat or rephrase questions already asked. "
    "Build on what the user has said. "
    "Focus on: who pays, for what, how often, who holds the asset."
)

def probe(idea: str, history: list[dict] | None = None) -> QuestionWithOptions:
    messages = [
        {"role": "system", "content": probe_prompt},
        {"role": "user", "content": idea},
        *(history or []),
    ]
    result = _call_structured(
        ProbeResult,
        messages=messages,
        temperature=0.3,
        max_output_tokens=220,
    )
    return result.question

q = probe("онлайн-платформа для дизайнеров")
print(f"Q: {q.question}")
for i, opt in enumerate(q.options, 1):
    print(f"  {i}. {opt}")
print()

# %% [markdown]
# ### Cell 5 — Targeted Clarifier with history awareness

# %%
DIMENSIONS_HINT = """
Revenue model can be probed along these DIMENSIONS. Each question must target ONE dimension:

1. REVENUE_SOURCE — where money comes from (commission / sale / subscription fee / service fee)
2. PAYMENT_FREQUENCY — how often customer pays (one-time / monthly / per-transaction / per-project)
3. WHO_PAYS — which side pays (buyer / seller / both / third party)
4. ASSET_OWNERSHIP — who owns what is sold (we produce / we resell / users own / we rent out)
5. CUSTOMER_RELATIONSHIP — nature of deal (one-off purchase / ongoing access / custom contract / marketplace match)

Two questions are on the SAME dimension if their answer options map to the same category above,
even if the wording differs. Example of SAME dimension:
  Q1: \"What is your main revenue source?\" → commission / subscription / sale
  Q2: \"How do you get paid?\"              → per-transaction / monthly / one-time
Both are REVENUE_SOURCE — forbidden to ask both.
"""

DIMENSION_DISCRIMINATORS = {
    frozenset({"marketplace_platform", "transactional_retail"}): ["ASSET_OWNERSHIP", "REVENUE_SOURCE"],
    frozenset({"marketplace_platform", "subscription_recurring"}): ["REVENUE_SOURCE", "PAYMENT_FREQUENCY"],
    frozenset({"subscription_recurring", "transactional_retail"}): ["PAYMENT_FREQUENCY", "CUSTOMER_RELATIONSHIP"],
    frozenset({"project_contract", "unit_production"}): ["CUSTOMER_RELATIONSHIP", "ASSET_OWNERSHIP"],
    frozenset({"marketplace_platform", "project_contract"}): ["REVENUE_SOURCE", "ASSET_OWNERSHIP"],
}

DEFAULT_DIMENSIONS = [
    "REVENUE_SOURCE",
    "ASSET_OWNERSHIP",
    "PAYMENT_FREQUENCY",
    "WHO_PAYS",
    "CUSTOMER_RELATIONSHIP",
]

def preferred_dimensions(top_profile: str, alt_profile: str) -> list[str]:
    pair = frozenset({top_profile, alt_profile})
    return DIMENSION_DISCRIMINATORS.get(pair, DEFAULT_DIMENSIONS)

def clarify(
    idea: str,
    top_profile: str,
    alt_profile: str = "generic",
    history: list[dict] | None = None,
) -> QuestionWithOptions:
    top = profiles_raw[top_profile]
    alt = profiles_raw[alt_profile]

    asked = [m["content"] for m in (history or []) if m["role"] == "assistant"]
    asked_block = ""
    if asked:
        asked_block = (
            "\n=== QUESTIONS ALREADY ASKED ===\n"
            + "\n".join(f"- {q}" for q in asked)
            + "\n\nFor EACH question above, identify which dimension (1-5) it covered. "
            "Your new question MUST target a dimension NOT in that list. "
            "Before writing your question, think: 'Which dimensions are used up? "
            "Which remain?' Then pick an unused one.\n"
        )

    hint = (
        f"=== PROFILES TO DISTINGUISH ===\n"
        f"Profile A ({top_profile}): {top['description']}\n"
        f"Profile B ({alt_profile}): {alt['description']}\n"
    )
    preferred_block = (
        "=== PREFERRED DIMENSIONS FOR THIS PAIR ===\n"
        f"Use one of these, in order of preference: {', '.join(preferred_dimensions(top_profile, alt_profile))}.\n"
    )

    system_content = (
        "You ask ONE clarifying question to distinguish two revenue models.\n"
        + DIMENSIONS_HINT
        + hint
        + preferred_block
        + asked_block
        + "\n=== RULES ===\n"
        "- Question max 15 words, options max 8 words each.\n"
        "- 2-3 options, each mapping to ONE profile.\n"
        "- No profile names, no jargon (SaaS, marketplace, subscription).\n"
        "- Build on what the user already said.\n"
        "- PICK A DIMENSION NOT YET USED.\n"
    )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": idea},
        *(history or []),
    ]

    return _call_structured(
        QuestionWithOptions,
        messages=messages,
        temperature=0.2,
        max_output_tokens=220,
    )

q = clarify("онлайн-платформа для дизайнеров",
            "marketplace_platform", "subscription_recurring")
print(f"Q: {q.question}")
for i, opt in enumerate(q.options, 1):
    print(f"  {i}. {opt}")


# %%
def ask_with_options(q: QuestionWithOptions) -> str:
    print(f"\n{q.question}")
    for i, opt in enumerate(q.options, 1):
        print(f"  {i}. {opt}")
    raw = input("> choose a number or enter your own answer: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(q.options):
        return q.options[int(raw) - 1]
    return raw


# %%
def _dist_line(result: RouterResult) -> str:
    """Single-line distribution summary, sorted descending."""
    parts = [
        f"{s.profile_name}={s.probability}%"
        for s in sorted(result.distribution, key=lambda x: -x.probability)
        if s.probability > 0
    ]
    return "  ".join(parts)

def print_result(result: RouterResult, trace: list[dict]) -> None:
    print("=" * 72)
    print("Evolution:")
    for step in trace:
        label = f"[{step['stage']}]"
        if step["q"] is not None:
            print(f"  {label} Q: {step['q']}")
            print(f"  {'':<9} A: {step['a']}")
        else:
            print(f"  {label}")
        print(f"  {'':<9} → {_dist_line(step['result'])}")
        print()
    print("-" * 72)
    print("Final:")
    print(result)
    print("=" * 72)


# %% [markdown]
# ### Cell 6 — full router loop
#

# %%
CONFIDENCE_AUTO = 85
CONFIDENCE_ASK  = 50
EARLY_EXIT_MIN_TOP = 75
EARLY_EXIT_MIN_MARGIN = 50
MAX_CLARIFY_ITERATIONS = 2
MAX_PROBE_QUESTIONS = 2

CONTRADICTION_ROUTE_NOTE = (
    "User's answers imply multiple revenue models. Boost generic and do not let the latest answer dominate."
)

META_QUESTION = QuestionWithOptions(
    question="Is there one main revenue model or several equally important ones?",
    options=["One main model", "Several equal models", "Not sure yet"],
)

def is_flat_distribution(
    result: RouterResult,
    top_threshold: int = 35,
    cluster_width: int = 15,
    min_cluster_size: int = 3,
) -> bool:
    sorted_dist = sorted(result.distribution, key=lambda x: -x.probability)
    top = sorted_dist[0]
    if top.profile_name == "generic" and top.probability >= 50:
        return True
    if top.probability >= top_threshold:
        return False
    cluster = [s for s in sorted_dist if top.probability - s.probability <= cluster_width]
    return len(cluster) >= min_cluster_size

def run_router(
    idea: str,
    answer_fn,
    *,
    auto: int | None = CONFIDENCE_AUTO,
    ask: int | None = CONFIDENCE_ASK,
    early_top: int | None = EARLY_EXIT_MIN_TOP,
    early_margin: int | None = EARLY_EXIT_MIN_MARGIN,
) -> tuple[RouterResult, list[dict]]:
    """
    answer_fn(q: QuestionWithOptions) -> str is the callback used to collect an answer.
    Returns (final_result, trace). Each trace step stores the distribution
    recorded immediately after the user's answer.
    """
    auto = 85 if auto is None else auto
    ask = 50 if ask is None else ask
    early_top = 75 if early_top is None else early_top
    early_margin = 50 if early_margin is None else early_margin

    trace: list[dict] = []
    context: list[dict] = []
    implied_profiles: list[str] = []
    implied_history: list[tuple[str, str, str]] = []
    contradiction_detected = False
    force_one_probe = False

    def route_with_context() -> RouterResult:
        extra_context = list(context)
        if contradiction_detected:
            extra_context = [
                *extra_context,
                {"role": "system", "content": CONTRADICTION_ROUTE_NOTE},
            ]
        return route(idea, extra_context or None)

    def should_early_exit(current: RouterResult) -> bool:
        if contradiction_detected:
            return False
        if current.confidence >= auto:
            return True
        sorted_dist = sorted(current.distribution, key=lambda x: -x.probability)
        if len(sorted_dist) < 2:
            return True
        top, second = sorted_dist[0], sorted_dist[1]
        margin = top.probability - second.probability
        return top.probability >= early_top and margin >= early_margin

    def register_answer(stage: str, q: QuestionWithOptions, a: str) -> RouterResult:
        nonlocal contradiction_detected
        context.extend([
            {"role": "assistant", "content": q.question},
            {"role": "user", "content": a},
        ])
        implied_profile = infer_answer_profile(
            idea,
            q.question,
            a,
            previous_answers=implied_history,
        )
        implied_profiles.append(implied_profile)
        implied_history.append((q.question, a, implied_profile))
        distinct_profiles = {p for p in implied_profiles if p != "generic"}
        contradiction_detected = len(distinct_profiles) >= 2
        current = route_with_context()
        trace.append({"stage": stage, "q": q.question, "a": a, "result": current})
        return current

    result = route(idea)
    trace.append({"stage": "baseline", "q": None, "a": None, "result": result})

    if is_flat_distribution(result):
        meta_answer = answer_fn(META_QUESTION)
        meta_answer_normalized = meta_answer.strip().lower()
        if any(token in meta_answer_normalized for token in ["several", "multiple", "equal models", "несколько"]):
            result = _generic_result(
                "The idea clearly describes multiple equally important revenue models, so it is classified as generic."
            )
            trace.append({"stage": "meta", "q": META_QUESTION.question, "a": meta_answer, "result": result})
            return result, trace
        trace.append({"stage": "meta", "q": META_QUESTION.question, "a": meta_answer, "result": result})
        force_one_probe = True

    for i in range(MAX_PROBE_QUESTIONS):
        if should_early_exit(result) and not force_one_probe:
            return result, trace
        q = probe(idea, history=context)
        a = answer_fn(q)
        result = register_answer("probe", q, a)
        force_one_probe = False

    for _ in range(MAX_CLARIFY_ITERATIONS):
        if should_early_exit(result):
            return result, trace
        sorted_dist = sorted(result.distribution, key=lambda x: -x.probability)
        top, second = sorted_dist[0], sorted_dist[1]
        if result.confidence < ask:
            if top.profile_name == "generic" and top.probability == 100:
                return result, trace
            if contradiction_detected:
                result = _generic_result(
                    "The user's answers point to multiple different revenue models, so the final classification is generic."
                )
            else:
                result = _generic_result(
                    "There is not enough information for a confident classification, so the idea falls into generic."
                )
            trace.append({"stage": "fallback", "q": None, "a": None, "result": result})
            return result, trace

        q = clarify(idea, top.profile_name, second.profile_name, history=context)
        a = answer_fn(q)
        result = register_answer("clarify", q, a)

    if contradiction_detected and result.profile_name != "generic":
        result = _generic_result(
            "The user's answers point to multiple different revenue models, so the final classification is generic."
        )
        trace.append({"stage": "fallback", "q": None, "a": None, "result": result})

    return result, trace

def _format_dist(result: RouterResult, prev: RouterResult | None) -> str:
    """Table view: profile, current probability, and delta from the previous step."""
    prev_map = {s.profile_name: s.probability for s in prev.distribution} if prev else {}
    rows = sorted(result.distribution, key=lambda x: -x.probability)

    lines = []
    for s in rows:
        delta = s.probability - prev_map.get(s.profile_name, 0)
        if prev is None:
            delta_str = "    "
        elif delta > 0:
            delta_str = f"+{delta:>2}"
        elif delta < 0:
            delta_str = f"{delta:>3}"
        else:
            delta_str = "  ·"
        bar = "█" * (s.probability // 5)
        lines.append(f"    {s.profile_name:<24} {s.probability:>3}%  {delta_str}  {bar}")
    return "\n".join(lines)

def print_result(result: RouterResult, trace: list[dict]) -> None:
    print("=" * 72)
    print("Evolution:\n")
    prev_result = None
    for step in trace:
        label = f"[{step['stage']}]"
        pad = " " * len(label)
        if step["q"] is not None:
            print(f"  {label} Q: {step['q']}")
            print(f"  {pad} A: {step['a']}")
        else:
            print(f"  {label} (original idea)")
        print(_format_dist(step["result"], prev_result))
        print()
        prev_result = step["result"]

    print("-" * 72)
    print("Final reasoning:")
    print(f"  {result.reasoning}")
    print("=" * 72)


# %%
# # idea = "онлайн-платформа для дизайнеров"
# # idea = "кофейня в нови сад"
# idea = "Онлайн-сервис для изучения языков"
# result, trace = run_router(idea, answer_fn=ask_with_options)
# print_result(result, trace)

# %%
# idea = "онлайн-платформа для дизайнеров"
# idea = "кофейня в нови сад"
idea = "телеграм бот - агрегатор новстей из каналов, делает суммаризацию и постит результат в спец канал"
idea = "Мобильное приложение для отслеживания привычек"
idea = "Платформа, где фрилансеры-дизайнеры берут заказы от клиентов. Мы берём комиссию с каждой сделки и дополнительно предлагаем платную подписку с расширенными возможностями продвижения профиля."

idea = "Сервис, где мы продаём товары, сдаём их в аренду по подписке, берём комиссию с перепродажи и делаем кастомные проекты под заказ"
idea = "Студия, которая делает сайты на заказ и сдаёт готовые шаблоны по подписке"
idea = "продаём курсы поштучно и даём подписку на библиотеку уроков"
idea = "Приложение для людей"
# idea = "сдача недвижимости"
# idea ="SaaS для управления складом с ежемесячной подпиской"
result, trace = run_router(idea, answer_fn=ask_with_options)
print_result(result, trace)

# %%

# %%

# %%
# def debug_route_probs(idea: str, extra_context: list[dict] | None = None) -> RouterResult:
#     context_text = _route_context_text(extra_context)
#     user_text = f"Idea:\n{idea}"
#     if context_text:
#         user_text += f"\n\nConversation context:\n{context_text}"

#     step1 = _classify_one_token(STEP1_PROMPT, user_text, set(STEP1_LABELS))
#     print("Step 1: generic vs specific")
#     for label, profile in STEP1_LABELS.items():
#         print(f"  {label} -> {profile:<24} {step1.get(label, 0.0):.4f}")

#     result = {name: 0.0 for name in profile_names}
#     result["generic"] = step1.get("G", 0.0)

#     p_specific = step1.get("S", 0.0)
#     if p_specific > 0:
#         step2 = _classify_one_token(STEP2_PROMPT, user_text, set(STEP2_LABELS))
#         print("\nStep 2: specific profile split")
#         for label, profile in STEP2_LABELS.items():
#             print(f"  {label} -> {profile:<24} {step2.get(label, 0.0):.4f}")
#             result[profile] = p_specific * step2.get(label, 0.0)
#     else:
#         print("\nStep 2 skipped because P(specific) = 0")

#     print("\nCombined raw probabilities")
#     for name in profile_names:
#         print(f"  {name:<24} {result.get(name, 0.0):.4f}")

#     distribution = _probs_to_percent_distribution(result)
#     routed = RouterResult(distribution=distribution, reasoning=_route_reasoning(distribution))

#     print("\nFinal percent distribution")
#     for score in sorted(routed.distribution, key=lambda x: -x.probability):
#         print(f"  {score.profile_name:<24} {score.probability:>3}%")
#     print(f"\nReasoning: {routed.reasoning}")
#     return routed

# # Example:
# debug_route_probs("B2B SaaS for marketing analytics")

# %%
