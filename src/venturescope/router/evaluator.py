"""Evaluation harness for the dialog router.

The evaluator intentionally wraps the public router API instead of copying the
notebook-only agent loop. This keeps calibration runs pointed at the production
dialog behavior in ``dialog.py``.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from openai import OpenAI  # type: ignore[attr-defined]
from pydantic import BaseModel, Field

from venturescope.config import get_settings
from venturescope.llm.client import LLMClient
from venturescope.observability.logging import configure_logging
from venturescope.router.classifier import is_reasoning_model
from venturescope.router.config import DEFAULT_AGENT_MODEL, DEFAULT_CLASSIFIER_MODEL
from venturescope.router.dialog import (
    OPENAI_API_KEY_ERROR,
    continue_router_dialog,
    start_router_dialog,
)
from venturescope.router.models import (
    AnswerKind,
    RouterQuestion,
    RouterResult,
    UserAnswer,
)
from venturescope.router.profiles import build_profile_context, load_router_profiles

EvalGroup = Literal["clear", "sparse", "negative", "phrasing"]
QuestionType = Literal["product_question", "revenue_question"]


class EvalCase(BaseModel):
    idea: str
    label: str | None
    group: EvalGroup
    set: str | None = None


class OptionChoice(BaseModel):
    option_index: int = Field(ge=0, description="0-based index of the chosen option")


class EvalQuestionType(BaseModel):
    question_type: QuestionType


class EvalQuestionAnswer(BaseModel):
    question: str
    options: list[str] = Field(default_factory=list)
    answer: str | None = None


class EvalResultRow(BaseModel):
    idea: str
    group: EvalGroup
    set: str | None = None
    label: str | None = None
    profiles: list[str] = Field(default_factory=list)
    confidence: int | None = None
    ask_count: int = 0
    first_question: str | None = None
    first_options: list[str] | None = None
    first_question_type: str | None = None
    qa_pairs: list[EvalQuestionAnswer] = Field(default_factory=list)
    error: str | None = None


class EvalAccuracyStats(BaseModel):
    correct: int
    n: int
    accuracy: float


class EvalQuestionStats(BaseModel):
    mean: float
    max: int
    n: int


class EvalPhrasingStats(BaseModel):
    modal_profile: str | None
    consistency: float
    n: int


class EvalSummary(BaseModel):
    accuracy_by_group: dict[str, EvalAccuracyStats]
    mean_abs_calibration_error: float | None
    calibration_rows: int
    labeled_rows: int
    confidence_bins: dict[str, EvalAccuracyStats]
    questions_by_group: dict[str, EvalQuestionStats]
    sparse_product_question_fraction: float
    sparse_product_question_count: int
    sparse_rows: int
    phrasing_consistency: dict[str, EvalPhrasingStats]
    mean_phrasing_consistency: float
    mismatches: list[EvalResultRow]


EVAL_DATASET: list[EvalCase] = [
    EvalCase(
        idea="B2B SaaS for marketing analytics, $99/seat/month",
        label="subscription_recurring",
        group="clear",
    ),
    EvalCase(
        idea="Cybersecurity monitoring platform with annual contracts",
        label="subscription_recurring",
        group="clear",
    ),
    EvalCase(
        idea="Coffee shop in Novi Sad selling drinks per order",
        label="transactional_retail",
        group="clear",
    ),
    EvalCase(
        idea="Online store selling phone accessories directly to consumers",
        label="transactional_retail",
        group="clear",
    ),
    EvalCase(
        idea="Boutique consultancy doing fixed-fee data migrations",
        label="project_contract",
        group="clear",
    ),
    EvalCase(
        idea="Design studio building custom brand identities per engagement",
        label="project_contract",
        group="clear",
    ),
    EvalCase(
        idea="Factory producing ceramic tiles sold wholesale",
        label="unit_production",
        group="clear",
    ),
    EvalCase(
        idea="Brewery making canned beverages sold by case to distributors",
        label="unit_production",
        group="clear",
    ),
    EvalCase(
        idea="Two-sided marketplace for tutoring with 20% commission",
        label="marketplace_platform",
        group="clear",
    ),
    EvalCase(
        idea="Booking platform connecting dog walkers and owners for a service fee",
        label="marketplace_platform",
        group="clear",
    ),
    EvalCase(idea="An app for people", label=None, group="sparse"),
    EvalCase(idea="A platform for businesses", label=None, group="sparse"),
    EvalCase(idea="A tool for users", label=None, group="sparse"),
    EvalCase(idea="A service for homeowners", label=None, group="sparse"),
    EvalCase(idea="A website for shoppers", label=None, group="sparse"),
    EvalCase(
        idea="We rent industrial robots to factories per usage hour",
        label="unit_production",
        group="negative",
    ),
    EvalCase(
        idea="Coworking space charging members monthly for desks",
        label="subscription_recurring",
        group="negative",
    ),
    EvalCase(
        idea="Custom furniture workshop selling unique handmade pieces per commission",
        label="project_contract",
        group="negative",
    ),
    EvalCase(
        idea="Online platform where we own all inventory and sell directly",
        label="transactional_retail",
        group="negative",
    ),
    EvalCase(
        idea="Bakery wholesaling pastries to cafes by the unit",
        label="unit_production",
        group="negative",
    ),
    EvalCase(
        idea="Cloud kitchen renting commercial kitchen slots to chefs hourly",
        label="marketplace_platform",
        group="negative",
    ),
    EvalCase(
        idea="Monthly coffee delivery subscription for office teams",
        label="subscription_recurring",
        group="phrasing",
        set="coffee_sub",
    ),
    EvalCase(
        idea="Households pay a recurring fee for fresh coffee shipped every month",
        label="subscription_recurring",
        group="phrasing",
        set="coffee_sub",
    ),
    EvalCase(
        idea="Coffee roaster sells members a prepaid monthly bean plan",
        label="subscription_recurring",
        group="phrasing",
        set="coffee_sub",
    ),
    EvalCase(
        idea="Marketplace connecting homeowners with plumbers and taking a 15% commission",
        label="marketplace_platform",
        group="phrasing",
        set="plumber_market",
    ),
    EvalCase(
        idea="App matches plumbing jobs to local contractors and keeps a service fee",
        label="marketplace_platform",
        group="phrasing",
        set="plumber_market",
    ),
    EvalCase(
        idea="Homeowners post repair requests and plumbers pay us a cut of each booked job",
        label="marketplace_platform",
        group="phrasing",
        set="plumber_market",
    ),
    EvalCase(
        idea="Bookkeeping firm completes fixed-fee cleanup engagements for small businesses",
        label="project_contract",
        group="phrasing",
        set="bookkeep_project",
    ),
    EvalCase(
        idea="Accountants deliver one-off bookkeeping migrations under scoped project contracts",
        label="project_contract",
        group="phrasing",
        set="bookkeep_project",
    ),
    EvalCase(
        idea="Finance ops team charges a set price for each bookkeeping setup project",
        label="project_contract",
        group="phrasing",
        set="bookkeep_project",
    ),
    EvalCase(
        idea="Bicycle manufacturer wholesales finished bikes to retailers",
        label="unit_production",
        group="phrasing",
        set="bike_unit",
    ),
    EvalCase(
        idea="Factory builds commuter bikes and sells each unit in bulk orders",
        label="unit_production",
        group="phrasing",
        set="bike_unit",
    ),
    EvalCase(
        idea="Workshop produces e-bikes for distributors at per-bike wholesale pricing",
        label="unit_production",
        group="phrasing",
        set="bike_unit",
    ),
]


def default_eval_results_path(project_root: Path | None = None) -> Path:
    root = project_root or _find_project_root()
    return root / "notebooks" / "router" / "router_agentic_calibration_results.json"


def make_scripted_answer(
    *,
    client: Any,
    idea: str,
    target_profile: str,
    model: str = DEFAULT_AGENT_MODEL,
    profile_context: str | None = None,
) -> Callable[[RouterQuestion], UserAnswer]:
    """Create an answer provider that picks the option closest to ``target_profile``."""
    if profile_context is None:
        profile_context = build_profile_context(load_router_profiles())

    def answer_provider(question: RouterQuestion) -> UserAnswer:
        option_labels = [option.label for option in question.options]
        if not option_labels:
            return UserAnswer(kind=AnswerKind.TEXT, text=target_profile)

        choice = choose_scripted_option(
            client=client,
            idea=idea,
            question=question.text,
            options=option_labels,
            target_profile=target_profile,
            model=model,
            profile_context=profile_context,
        )
        index = min(choice.option_index, len(question.options) - 1)
        return UserAnswer(kind=AnswerKind.OPTION, option_id=question.options[index].id)

    return answer_provider


def choose_scripted_option(
    *,
    client: Any,
    idea: str,
    question: str,
    options: Sequence[str],
    target_profile: str,
    model: str = DEFAULT_AGENT_MODEL,
    profile_context: str | None = None,
) -> OptionChoice:
    """Use an LLM to choose the answer option closest to the target profile."""
    profile_context = profile_context or build_profile_context(load_router_profiles())
    options_text = "\n".join(f"{index}. {option}" for index, option in enumerate(options))
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"You are simulating a business owner. Target profile: {target_profile}.\n\n"
                    f"Profiles:\n{profile_context}\n\n"
                    "Pick the option by 0-based index closest to the target profile."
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
        "max_completion_tokens": 2000 if is_reasoning_model(model) else 200,
    }
    if not is_reasoning_model(model):
        kwargs["temperature"] = 0.0

    response = client.beta.chat.completions.parse(**kwargs)
    return response.choices[0].message.parsed


def classify_eval_question_type(
    *,
    client: Any,
    question: str,
    options: Sequence[str],
    model: str = DEFAULT_AGENT_MODEL,
) -> QuestionType:
    """Classify whether a clarifying question asks about product or revenue."""
    options_text = "\n".join(f"{index}. {option}" for index, option in enumerate(options))
    kwargs: dict[str, Any] = {
        "model": model,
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
        "max_completion_tokens": 2000 if is_reasoning_model(model) else 200,
    }
    if not is_reasoning_model(model):
        kwargs["temperature"] = 0.0

    response = client.beta.chat.completions.parse(**kwargs)
    return response.choices[0].message.parsed.question_type


def run_router_evaluation(
    *,
    dataset: Sequence[EvalCase | dict[str, Any]] = EVAL_DATASET,
    client: Any | None = None,
    agent_model: str = DEFAULT_AGENT_MODEL,
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
    max_questions: int | None = None,
    classify_sparse_questions: bool = True,
) -> tuple[list[EvalResultRow], EvalSummary]:
    """Run the scripted evaluation dataset and return compact rows plus summary."""
    openai_client = _openai_client(client)
    cases = [
        case if isinstance(case, EvalCase) else EvalCase.model_validate(case) for case in dataset
    ]
    profile_context = build_profile_context(load_router_profiles())
    rows = [
        run_eval_case(
            case,
            client=openai_client,
            agent_model=agent_model,
            classifier_model=classifier_model,
            max_questions=max_questions,
            classify_sparse_questions=classify_sparse_questions,
            profile_context=profile_context,
        )
        for case in cases
    ]
    return rows, summarize_evaluation(rows)


def run_eval_case(
    case: EvalCase,
    *,
    client: Any,
    agent_model: str = DEFAULT_AGENT_MODEL,
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
    max_questions: int | None = None,
    classify_sparse_questions: bool = True,
    profile_context: str | None = None,
) -> EvalResultRow:
    """Run one eval case against the public router dialog API."""
    target = case.label or "subscription_recurring"
    answer_provider = make_scripted_answer(
        client=client,
        idea=case.idea,
        target_profile=target,
        model=agent_model,
        profile_context=profile_context,
    )
    error: str | None = None
    result: RouterResult | None = None
    session = None
    llm_client = _to_llm_client(client)

    try:
        session = start_router_dialog(
            case.idea,
            agent_model=agent_model,
            classifier_model=classifier_model,
            **({"max_questions": max_questions} if max_questions is not None else {}),
        )
        while True:
            step = continue_router_dialog(session, client=llm_client)
            session = step.session
            if step.result is not None:
                result = step.result
                break
            if step.question is None:
                error = step.error or "Router stopped without a question or final result."
                result = step.result
                break

            answer = answer_provider(step.question)
            step = continue_router_dialog(session, answer, client=llm_client)
            session = step.session
            if step.result is not None:
                result = step.result
                break
    except Exception as exc:  # pragma: no cover - depends on external LLM runtime.
        error = f"{type(exc).__name__}: {exc}"

    dialogue = result.dialogue if result else (session.dialogue if session else [])
    qa_pairs = _qa_pairs(dialogue)
    first_question = qa_pairs[0] if qa_pairs else None
    first_question_type: str | None = None
    if classify_sparse_questions and case.group == "sparse" and first_question is not None:
        try:
            first_question_type = classify_eval_question_type(
                client=client,
                question=first_question.question,
                options=first_question.options,
                model=agent_model,
            )
        except Exception as exc:  # pragma: no cover - depends on external LLM runtime.
            first_question_type = f"error: {type(exc).__name__}: {exc}"

    return EvalResultRow(
        idea=case.idea,
        group=case.group,
        set=case.set,
        label=case.label,
        profiles=[profile.profile_name for profile in result.selected_profiles] if result else [],
        confidence=result.agent_confidence if result else None,
        ask_count=len(qa_pairs),
        first_question=first_question.question if first_question else None,
        first_options=first_question.options if first_question else None,
        first_question_type=first_question_type,
        qa_pairs=qa_pairs,
        error=error or (result.error if result else None),
    )


def save_evaluation_results(rows: Sequence[EvalResultRow], path: Path | str) -> Path:
    """Save compact evaluation rows as UTF-8 JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [row.model_dump(mode="json") for row in rows]
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def run_and_save_evaluation(
    *,
    output_path: Path | str | None = None,
    dataset: Sequence[EvalCase | dict[str, Any]] = EVAL_DATASET,
    client: Any | None = None,
    agent_model: str = DEFAULT_AGENT_MODEL,
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
    max_questions: int | None = None,
    classify_sparse_questions: bool = True,
) -> tuple[list[EvalResultRow], EvalSummary, Path]:
    """Run evaluation, save compact rows, and return rows, summary, and path."""
    rows, summary = run_router_evaluation(
        dataset=dataset,
        client=client,
        agent_model=agent_model,
        classifier_model=classifier_model,
        max_questions=max_questions,
        classify_sparse_questions=classify_sparse_questions,
    )
    saved_path = save_evaluation_results(rows, output_path or default_eval_results_path())
    return rows, summary, saved_path


def summarize_evaluation(rows: Sequence[EvalResultRow | dict[str, Any]]) -> EvalSummary:
    """Compute accuracy, calibration, question, and phrasing metrics."""
    result_rows = [
        row if isinstance(row, EvalResultRow) else EvalResultRow.model_validate(row) for row in rows
    ]

    accuracy_by_group: dict[str, EvalAccuracyStats] = {}
    for group in ["clear", "negative", "phrasing"]:
        group_rows = [row for row in result_rows if row.group == group and row.label is not None]
        correct = sum(eval_is_correct(row) for row in group_rows)
        accuracy_by_group[group] = EvalAccuracyStats(
            correct=correct,
            n=len(group_rows),
            accuracy=_fraction(correct, len(group_rows)),
        )

    labeled_rows = [row for row in result_rows if row.label is not None]
    calibration_rows = [row for row in labeled_rows if row.confidence is not None]
    calibration_errors = [
        abs((row.confidence or 0) / 100 - (1 if eval_is_correct(row) else 0))
        for row in calibration_rows
    ]
    mean_abs_error = mean(calibration_errors) if calibration_errors else None

    confidence_bins = {
        ">=80": [row for row in calibration_rows if (row.confidence or 0) >= 80],
        "<80": [row for row in calibration_rows if (row.confidence or 0) < 80],
    }
    confidence_bin_stats = {}
    for bin_name, bin_rows in confidence_bins.items():
        correct = sum(eval_is_correct(row) for row in bin_rows)
        confidence_bin_stats[bin_name] = EvalAccuracyStats(
            correct=correct,
            n=len(bin_rows),
            accuracy=_fraction(correct, len(bin_rows)),
        )

    questions_by_group: dict[str, EvalQuestionStats] = {}
    for group in ["clear", "sparse", "negative", "phrasing"]:
        counts = [row.ask_count for row in result_rows if row.group == group]
        questions_by_group[group] = EvalQuestionStats(
            mean=mean(counts) if counts else 0.0,
            max=max(counts) if counts else 0,
            n=len(counts),
        )

    sparse_rows = [row for row in result_rows if row.group == "sparse"]
    sparse_product_count = sum(row.first_question_type == "product_question" for row in sparse_rows)
    sparse_quality = _fraction(sparse_product_count, len(sparse_rows))

    phrasing_consistency = _phrasing_consistency(result_rows)
    mean_phrasing_consistency = (
        mean(stats.consistency for stats in phrasing_consistency.values())
        if phrasing_consistency
        else 0.0
    )

    mismatches = [row for row in labeled_rows if eval_final_profile(row) != row.label]
    return EvalSummary(
        accuracy_by_group=accuracy_by_group,
        mean_abs_calibration_error=mean_abs_error,
        calibration_rows=len(calibration_rows),
        labeled_rows=len(labeled_rows),
        confidence_bins=confidence_bin_stats,
        questions_by_group=questions_by_group,
        sparse_product_question_fraction=sparse_quality,
        sparse_product_question_count=sparse_product_count,
        sparse_rows=len(sparse_rows),
        phrasing_consistency=phrasing_consistency,
        mean_phrasing_consistency=mean_phrasing_consistency,
        mismatches=mismatches,
    )


def format_evaluation_summary(summary: EvalSummary) -> str:
    """Render a notebook/CLI-friendly summary matching the calibration report."""
    lines = [
        "=" * 72,
        "EVALUATION SUMMARY",
        "=" * 72,
        "Accuracy by group",
    ]
    for group, accuracy_stats in summary.accuracy_by_group.items():
        lines.append(
            f"  {group:<10} {accuracy_stats.accuracy:.3f} "
            f"({accuracy_stats.correct}/{accuracy_stats.n})"
        )

    lines.append("")
    lines.append("Calibration")
    if summary.mean_abs_calibration_error is None:
        lines.append("  Mean |confidence/100 - correct|: n/a")
    else:
        lines.append(
            "  Mean |confidence/100 - correct|: "
            f"{summary.mean_abs_calibration_error:.3f} "
            f"(n={summary.calibration_rows}/{summary.labeled_rows} labeled)"
        )
    for bin_name, bin_stats in summary.confidence_bins.items():
        lines.append(
            f"  Confidence {bin_name:<4} accuracy: "
            f"{bin_stats.accuracy:.3f} ({bin_stats.correct}/{bin_stats.n})"
        )

    lines.append("")
    lines.append("Questions per idea")
    for group, question_stats in summary.questions_by_group.items():
        lines.append(
            f"  {group:<10} mean={question_stats.mean:.2f} "
            f"max={question_stats.max} n={question_stats.n}"
        )

    lines.append("")
    lines.append("Sparse first-question quality")
    lines.append(
        "  product_question fraction: "
        f"{summary.sparse_product_question_fraction:.3f} "
        f"({summary.sparse_product_question_count}/{summary.sparse_rows}), target=1.0"
    )

    lines.append("")
    lines.append("Phrasing consistency")
    for set_name, phrasing_stats in summary.phrasing_consistency.items():
        lines.append(
            f"  {set_name:<16} {phrasing_stats.consistency:.3f} "
            f"modal={phrasing_stats.modal_profile} n={phrasing_stats.n}"
        )
    lines.append(f"  mean             {summary.mean_phrasing_consistency:.3f}, target=1.0")

    lines.append("")
    lines.append("Mismatches")
    if not summary.mismatches:
        lines.append("  None")
    else:
        for row in summary.mismatches:
            lines.append(
                f"  idea={row.idea} | expected={row.label} | "
                f"actual={eval_final_profile(row)} | confidence={row.confidence} | "
                f"asks={row.ask_count}"
            )

    return "\n".join(lines)


def eval_final_profile(row: EvalResultRow | dict[str, Any]) -> str | None:
    result = row if isinstance(row, EvalResultRow) else EvalResultRow.model_validate(row)
    return result.profiles[0] if result.profiles else None


def eval_is_correct(row: EvalResultRow | dict[str, Any]) -> bool:
    result = row if isinstance(row, EvalResultRow) else EvalResultRow.model_validate(row)
    return result.label is not None and eval_final_profile(result) == result.label


def _qa_pairs(dialogue: Sequence[Any]) -> list[EvalQuestionAnswer]:
    pairs: list[EvalQuestionAnswer] = []
    for index, turn in enumerate(dialogue):
        if getattr(turn, "role", None) != "router":
            continue
        next_answer = None
        if index + 1 < len(dialogue) and getattr(dialogue[index + 1], "role", None) == "user":
            next_answer = getattr(dialogue[index + 1], "content", None)
        options = [option.label for option in (getattr(turn, "options", None) or [])]
        pairs.append(
            EvalQuestionAnswer(
                question=getattr(turn, "content", ""),
                options=options,
                answer=next_answer,
            )
        )
    return pairs


def _phrasing_consistency(rows: Sequence[EvalResultRow]) -> dict[str, EvalPhrasingStats]:
    by_set: dict[str, list[EvalResultRow]] = defaultdict(list)
    for row in rows:
        if row.group == "phrasing" and row.set is not None:
            by_set[row.set].append(row)

    consistency: dict[str, EvalPhrasingStats] = {}
    for set_name, set_rows in sorted(by_set.items()):
        final_profiles = [eval_final_profile(row) for row in set_rows]
        modal_candidates = [profile for profile in final_profiles if profile is not None]
        if modal_candidates:
            modal_profile = Counter(modal_candidates).most_common(1)[0][0]
            score = sum(profile == modal_profile for profile in final_profiles) / len(set_rows)
        else:
            modal_profile = None
            score = 0.0
        consistency[set_name] = EvalPhrasingStats(
            modal_profile=modal_profile,
            consistency=score,
            n=len(set_rows),
        )
    return consistency


def _fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _openai_client(client: Any | None) -> Any:
    if client is not None:
        return client

    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError(OPENAI_API_KEY_ERROR)
    return OpenAI(api_key=settings.openai_api_key)


def _to_llm_client(raw: Any) -> LLMClient:
    """Wrap a raw openai.OpenAI in OpenAIClient so the router gets a proper LLMClient.

    If raw already satisfies LLMClient (has complete_with_tools), returns it as-is.
    """
    if hasattr(raw, "complete_with_tools"):
        return raw  # type: ignore[return-value]
    from venturescope.llm.openai_client import OpenAIClient

    settings = get_settings()
    return OpenAIClient(
        model=settings.openai_model,
        api_key=None,
        timeout=settings.openai_timeout_s,
        openai_client=raw,
    )


def _find_project_root() -> Path:
    for base in [Path.cwd(), *Path.cwd().parents]:
        if (base / "src" / "venturescope").exists():
            return base
    raise RuntimeError("Could not find project root containing src/venturescope")


def main() -> None:
    configure_logging(get_settings())
    parser = ArgumentParser(description="Run the VentureScope router evaluation dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for compact evaluation results JSON.",
    )
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--classifier-model", default=DEFAULT_CLASSIFIER_MODEL)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument(
        "--skip-sparse-question-classifier",
        action="store_true",
        help="Do not run the extra sparse first-question quality classifier.",
    )
    args = parser.parse_args()

    _, summary, path = run_and_save_evaluation(
        output_path=args.output or default_eval_results_path(),
        agent_model=args.agent_model,
        classifier_model=args.classifier_model,
        max_questions=args.max_questions,
        classify_sparse_questions=not args.skip_sparse_question_classifier,
    )
    print(f"Saved compact eval results to {path}")
    print()
    print(format_evaluation_summary(summary))


if __name__ == "__main__":
    main()
