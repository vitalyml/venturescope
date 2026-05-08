from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from venturescope.calculators import calculate_subscription_recurring
from venturescope.calculators.subscription_recurring import REQUIRES_COMPONENTS_PATHS
from venturescope.config import get_settings as get_app_settings
from venturescope.contracts import BusinessDocument, CalculatorRunStatus
from venturescope.contracts.profiles import FieldAcquisition
from venturescope.llm.client import LLMClient
from venturescope.llm.errors import LLMError, LLMInvalidOutputError, LLMTimeoutError
from venturescope.llm.fake_client import FakeLLMClient
from venturescope.llm.openai_client import OpenAIClient
from venturescope.observability.logging import get_logger

from .acquisition import (
    acquisition_task_summary,
    actionable_missing_fields,
    attempt_key,
    component_prompt_context,
    compose_ready_fields,
    is_derived_field,
    merge_component_evidence,
    next_acquisition_task,
)
from .config import get_planner_settings
from .decompose import build_dynamic_recipes, generate_decomposition
from .prompts import (
    field_doc_for,
    observer_prompt,
    observer_user_answer_prompt,
    planner_prompt,
    reflector_prompt,
)
from .schema import (
    Attempt,
    BusinessIdea,
    FieldEvidence,
    PlannerDecision,
    SearchResult,
    State,
)
from .schema_adapter import (
    empty_schema_for_profile,
    field_source,
    iter_schema_leaves,
    merge_evidence,
    missing_leaves,
    navigate_schema_path,
)
from .search import NoopSearch, SearchProtocol

# Structured logs use ``log.bind(**fields).<level>(msg)`` (equivalent to the prior
# stdlib ``log.<level>(msg, extra={...})`` form). Message strings are preserved
# verbatim, including ``%s``-style placeholders, and pre-formatted with ``%`` so
# Loguru's ``str.format`` substitution does not consume them.
log = get_logger(__name__)


_MONETARY_LEAF_PATHS: frozenset[str] = frozenset(
    {
        "core.founding_capital",
        "core.capex_initial",
        "core.opex_salaries_monthly",
        "core.opex_rent_utilities_monthly",
        "customer_dynamics.acquisition_cost_per_customer",
        "revenue_streams[0].price_per_unit",
        "revenue_streams[0].variable_cost_per_unit",
    }
)


@lru_cache(maxsize=1)
def _llm() -> LLMClient:
    app_settings = get_app_settings()
    if app_settings.fake_llm:
        return FakeLLMClient.from_env()
    planner_settings = get_planner_settings()
    return OpenAIClient(
        model=planner_settings.llm_model,
        api_key=app_settings.require_openai_api_key(),
        timeout=planner_settings.llm_timeout_s,
    )


@lru_cache(maxsize=1)
def _search_client() -> SearchProtocol:
    return NoopSearch()


def _field_sources(schema_dict: dict[str, Any]) -> dict[str, str]:
    return {path: field_source(path) for path, _ in iter_schema_leaves(schema_dict)}


_BLOCKED_PATH_RE = re.compile(r"(?P<path>[a-zA-Z_]\w*(?:\[\d+\])?(?:\.[a-zA-Z_]\w*(?:\[\d+\])?)+)")


def _first_blocked_field_without_recipe(
    errors: list[str],
    recipes: Mapping[str, FieldAcquisition],
) -> str | None:
    for error in errors:
        if "requires components" not in error:
            continue
        match = _BLOCKED_PATH_RE.search(error)
        if match:
            path = match.group("path")
            if path not in recipes:
                return path
    return None


def _attempts_for(
    state: State,
    field: str | None,
    component: str | None = None,
) -> list[Attempt]:
    if not field:
        return []
    return state["attempts"].get(attempt_key(field, component), [])


def _record(state_attempts: dict[str, list[Attempt]], field: str | None, attempt: Attempt) -> None:
    key = attempt_key(field, attempt.target_component) if field else "_global"
    state_attempts.setdefault(key, []).append(attempt)


def _decision_from_acquisition_task(task: Any) -> PlannerDecision:
    if task.action == "search":
        return PlannerDecision(
            action="search",
            target_field=task.target_field,
            target_component=task.target_component,
            search_query=task.query_or_question,
            reasoning=task.reasoning,
        )
    return PlannerDecision(
        action="ask_user",
        target_field=task.target_field,
        target_component=task.target_component,
        user_question=task.query_or_question,
        reasoning=task.reasoning,
    )


_CURRENCY_SYMBOLS = {
    "RUB": ["₽", "руб", "rub"],
    "USD": ["$", "usd"],
    "EUR": ["€", "eur"],
    "GBP": ["£", "gbp"],
    "KZT": ["₸", "kzt", "тенге"],
    "UAH": ["₴", "uah", "грн"],
    "PLN": ["zł", "pln"],
}


def _currency_mismatch(currency: str, field: str, evidence: FieldEvidence) -> bool:
    if field not in _MONETARY_LEAF_PATHS:
        return False
    haystack = " ".join(
        filter(None, [evidence.unit or "", evidence.note or "", evidence.source_url or ""])
    ).lower()
    if not haystack:
        return False
    expected_markers = _CURRENCY_SYMBOLS.get(currency.upper(), [currency.lower()])
    has_expected = any(m.lower() in haystack for m in expected_markers)
    foreign_markers: list[str] = []
    for code, markers in _CURRENCY_SYMBOLS.items():
        if code == currency.upper():
            continue
        foreign_markers.extend(m.lower() for m in markers)
    has_foreign = any(re.search(rf"(?<![a-z]){re.escape(m)}", haystack) for m in foreign_markers)
    if has_expected:
        return False
    return has_foreign


def _capex_value(schema_dict: dict[str, Any]) -> float | None:
    core = schema_dict.get("core") if isinstance(schema_dict, dict) else None
    if not isinstance(core, dict):
        return None
    capex = core.get("capex_initial")
    if isinstance(capex, dict):
        value = capex.get("value")
        if isinstance(value, int | float):
            return float(value)
    return None


def _capex_sanity(
    idea: BusinessIdea, schema_dict: dict[str, Any], field: str, evidence: FieldEvidence
) -> bool:
    if field != "core.opex_rent_utilities_monthly":
        return False
    if not isinstance(evidence.value, int | float):
        return False
    if evidence.value <= 0:
        return False
    capex = _capex_value(schema_dict)
    if capex is None:
        capex = idea.capex_budget_cap
    if capex is None or capex <= 0:
        return False
    return evidence.value > 10 * capex


def _profile_has_calculator(profile_name: str | None) -> bool:
    return profile_name == "subscription_recurring"


def _requires_components_paths(profile_name: str | None) -> tuple[str, ...]:
    if profile_name == "subscription_recurring":
        return REQUIRES_COMPONENTS_PATHS
    return ()


def _proactive_decompositions(
    profile_name: str | None,
    schema_dict: dict[str, Any],
    dynamic_decomps: dict[str, list[dict[str, Any]]],
    idea: BusinessIdea,
) -> dict[str, list[dict[str, Any]]]:
    """Generate decompositions for requires-components fields that are still missing
    and have no decomposition yet — before the LLM gets to decide on them."""
    needs_decomp: list[str] = []
    for path in _requires_components_paths(profile_name):
        if path in dynamic_decomps:
            continue
        leaf = navigate_schema_path(schema_dict, path, create_missing=False)
        if leaf is None or leaf.get("value") is None:
            needs_decomp.append(path)
    if not needs_decomp:
        return dynamic_decomps
    updated = dict(dynamic_decomps)
    for path in needs_decomp:
        specs = generate_decomposition(path, idea, _llm())
        if specs:
            updated[path] = specs
    return updated


def _subscription_calculation_status(schema_dict: dict[str, Any]) -> tuple[str | None, bool]:
    computed = schema_dict.get("computed") if isinstance(schema_dict, dict) else None
    if not isinstance(computed, Mapping):
        return None, False
    subscription = computed.get("subscription_recurring")
    if not isinstance(subscription, Mapping):
        return None, False
    status = subscription.get("status")
    status_text = str(status) if status is not None else None
    context = subscription.get("calculation_context")
    current = isinstance(context, Mapping) and context.get("input_revision") == schema_dict.get(
        "input_revision"
    )
    return status_text, current


def _successful_calculation_current(state: State) -> bool:
    status, current = _subscription_calculation_status(state["schema"])
    return status == CalculatorRunStatus.SUCCESS.value and current


def _calculation_attempt_limit_reached(state: State) -> bool:
    settings = get_planner_settings()
    return state.get("calculation_attempts", 0) >= settings.max_calculation_attempts


def _blocked_calculation_question(question: str) -> str:
    lowered = question.lower()
    if "tried to run" in lowered or "already attempted" in lowered:
        return question
    return (
        "I tried to run the subscription financial model, but it still needs more "
        f"information. {question}"
    )


def _adjust_calculation_decision(state: State, decision: PlannerDecision) -> PlannerDecision:
    profile_name = state.get("profile_name")
    if not _profile_has_calculator(profile_name):
        return decision

    if (
        state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value
        and decision.action == "ask_user"
        and decision.user_question is not None
    ):
        return decision.model_copy(
            update={"user_question": _blocked_calculation_question(decision.user_question)}
        )

    if (
        state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value
        and decision.action == "finish"
    ):
        return PlannerDecision(
            action="reflect",
            reasoning="Calculator was blocked; inspect missing inputs before finishing.",
        )

    if decision.action == "finish" and not _successful_calculation_current(state):
        if _calculation_attempt_limit_reached(state):
            return decision
        return PlannerDecision(
            action="calculate",
            reasoning="Run the deterministic calculator before finishing this profile.",
        )

    return decision


def _redirect_derived_direct_decision(
    state: State,
    recipes: Mapping[str, FieldAcquisition],
    decision: PlannerDecision,
) -> PlannerDecision:
    if (
        decision.action not in {"search", "ask_user"}
        or not decision.target_field
        or decision.target_component is not None
        or not is_derived_field(decision.target_field, recipes)
    ):
        return decision

    settings = get_planner_settings()
    task = next_acquisition_task(
        recipes=recipes,
        schema_dict=state["schema"],
        attempts=state["attempts"],
        idea=state["idea"],
        last_calculation_errors=state.get("last_calculation_errors", []),
        max_attempts_per_field=settings.max_attempts_per_field,
        only_field=decision.target_field,
    )
    if task is None:
        return PlannerDecision(
            action="reflect",
            reasoning=(
                f"{decision.target_field} is component-derived; inspect component state before "
                "asking for the aggregate."
            ),
        )
    return _decision_from_acquisition_task(task)


def plan_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    iters = state["iterations"] + 1

    if state.get("status") == "aborted":
        decision = PlannerDecision(action="finish", reasoning="Planner already aborted.")
        return {"decision": decision, "iterations": iters, "status": "aborted"}

    if iters > settings.max_iters:
        log.info("max_iters reached → finishing")
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Iteration cap {settings.max_iters} reached.",
        )
        return {"decision": decision, "iterations": iters, "status": "running"}

    dynamic_decomps: dict[str, list[dict[str, Any]]] = dict(
        state.get("dynamic_decompositions") or {}
    )
    all_recipes = build_dynamic_recipes(dynamic_decomps)
    try:
        schema_dict = compose_ready_fields(
            state["schema"],
            all_recipes,
            expected_currency=state["idea"].currency,
        )
    except ValueError as exc:
        log.bind(**{"error_class": type(exc).__name__}).warning(
            "component composition failed: %s" % exc  # noqa: UP031
        )
        schema_dict = state["schema"]
    schema_changed = schema_dict != state["schema"]
    planning_state = cast(State, {**state, "schema": schema_dict})

    if (
        _profile_has_calculator(state.get("profile_name"))
        and state.get("calculation_attempts", 0) >= settings.max_calculation_attempts
        and state.get("last_calculation_status") in {CalculatorRunStatus.BLOCKED.value, "ERROR"}
    ):
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Calculation cap {settings.max_calculation_attempts} reached.",
        )
        out = {"decision": decision, "iterations": iters, "status": "aborted"}
        if schema_changed:
            out["schema"] = schema_dict
        return out

    if _profile_has_calculator(state.get("profile_name")) and _successful_calculation_current(
        planning_state
    ):
        decision = PlannerDecision(
            action="finish",
            reasoning="Deterministic calculator completed successfully.",
        )
        out = {"decision": decision, "iterations": iters, "status": "running"}
        if schema_changed:
            out["schema"] = schema_dict
        return out

    acquisition_task = None
    if state.get("last_calculation_status") == CalculatorRunStatus.BLOCKED.value:
        acquisition_task = next_acquisition_task(
            recipes=all_recipes,
            schema_dict=schema_dict,
            attempts=state["attempts"],
            idea=state["idea"],
            last_calculation_errors=state.get("last_calculation_errors", []),
            max_attempts_per_field=settings.max_attempts_per_field,
        )
        if acquisition_task is None:
            # No static recipe covers the blocked field — try dynamic decomposition.
            blocked_path = _first_blocked_field_without_recipe(
                state.get("last_calculation_errors", []), all_recipes
            )
            if blocked_path and blocked_path not in dynamic_decomps:
                specs = generate_decomposition(blocked_path, state["idea"], _llm())
                # Store even empty specs as sentinel to prevent retrying on next iteration.
                dynamic_decomps = {**dynamic_decomps, blocked_path: specs or []}
                if specs:
                    all_recipes = build_dynamic_recipes(dynamic_decomps)
            if blocked_path and blocked_path in dynamic_decomps:
                acquisition_task = next_acquisition_task(
                    recipes=all_recipes,
                    schema_dict=schema_dict,
                    attempts=state["attempts"],
                    idea=state["idea"],
                    last_calculation_errors=state.get("last_calculation_errors", []),
                    max_attempts_per_field=settings.max_attempts_per_field,
                    only_field=blocked_path,
                )

    if acquisition_task is not None:
        decision = _decision_from_acquisition_task(acquisition_task)
        decision = _adjust_calculation_decision(planning_state, decision)
        out = {"decision": decision, "iterations": iters, "status": "running"}
        if schema_changed:
            out["schema"] = schema_dict
        if dynamic_decomps != (state.get("dynamic_decompositions") or {}):
            out["dynamic_decompositions"] = dynamic_decomps
        return out

    # Use a local alias so the rest of plan_node stays readable.
    recipes = all_recipes

    auto_finish_ok = True
    for path, leaf in iter_schema_leaves(schema_dict):
        if is_derived_field(path, recipes):
            continue
        src = field_source(path)
        leaf_value = leaf.get("value") if isinstance(leaf, dict) else None
        if src in ("web", "either") and leaf_value is None:
            auto_finish_ok = False
            break
        if src == "user" and leaf_value is None and not state["attempts"].get(path):
            auto_finish_ok = False
            break

    missing = missing_leaves(schema_dict)
    actionable_missing = actionable_missing_fields(missing, recipes)
    open_acquisition_tasks = acquisition_task_summary(recipes, schema_dict)
    if not actionable_missing and open_acquisition_tasks:
        acquisition_task = next_acquisition_task(
            recipes=recipes,
            schema_dict=schema_dict,
            attempts=state["attempts"],
            idea=state["idea"],
            last_calculation_errors=state.get("last_calculation_errors", []),
            max_attempts_per_field=settings.max_attempts_per_field,
        )
        if acquisition_task is not None:
            decision = _decision_from_acquisition_task(acquisition_task)
            decision = _adjust_calculation_decision(planning_state, decision)
            out = {"decision": decision, "iterations": iters, "status": "running"}
            if schema_changed:
                out["schema"] = schema_dict
            return out

    if auto_finish_ok and not actionable_missing and not open_acquisition_tasks:
        decision = PlannerDecision(
            action="finish",
            reasoning="All raw inputs collected.",
        )
        decision = _adjust_calculation_decision(planning_state, decision)
        out = {"decision": decision, "iterations": iters, "status": "running"}
        if schema_changed:
            out["schema"] = schema_dict
        return out

    system, user = planner_prompt(
        idea=state["idea"],
        schema_dict=schema_dict,
        attempts=state["attempts"],
        notes=state["notes"],
        iterations=iters,
        max_iters=settings.max_iters,
        field_sources=_field_sources(schema_dict),
        missing=actionable_missing,
        acquisition_tasks=open_acquisition_tasks,
        profile_name=state.get("profile_name", ""),
        terminology=state.get("terminology", {}),
        critical_parameters=state.get("critical_parameters", []),
        last_calculation_status=state.get("last_calculation_status"),
        last_calculation_errors=state.get("last_calculation_errors", []),
    )

    llm_failed = False
    try:
        decision = _llm().structured(system, user, schema=PlannerDecision, temperature=0.0)
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"error_class": type(e).__name__}).warning(
            "planner structured-output failure: %s — finishing" % e  # noqa: UP031
        )
        decision = PlannerDecision(
            action="finish",
            reasoning=f"Planner output invalid: {e}",
        )
        llm_failed = True

    # If LLM targeted a requires-components field without an existing decomposition,
    # generate one now so _redirect_derived_direct_decision can route to components.
    if (
        decision.action in {"search", "ask_user"}
        and decision.target_field
        and decision.target_component is None
        and decision.target_field in _requires_components_paths(state.get("profile_name"))
        and decision.target_field not in dynamic_decomps
    ):
        specs = generate_decomposition(decision.target_field, state["idea"], _llm())
        # Store even empty specs as sentinel to prevent retrying on next iteration.
        dynamic_decomps = {**dynamic_decomps, decision.target_field: specs or []}
        if specs:
            all_recipes = build_dynamic_recipes(dynamic_decomps)
            recipes = all_recipes

    decision = _redirect_derived_direct_decision(planning_state, recipes, decision)

    if decision.action == "search" and decision.target_field:
        same = [
            a
            for a in _attempts_for(state, decision.target_field, decision.target_component)
            if a.action == "search"
        ]
        prior_queries = {a.query_or_question for a in same if a.query_or_question}
        duplicate = decision.search_query in prior_queries
        if len(same) >= settings.max_attempts_per_field or duplicate:
            reason = "duplicate query" if duplicate else f"cap {settings.max_attempts_per_field}"
            log.bind(
                **{
                    "target_field": decision.target_field,
                    "reason": reason,
                    "attempts": len(same),
                }
            ).info(
                "field %s search loop (%s, attempts=%d) → forcing ask_user"  # noqa: UP031
                % (decision.target_field, reason, len(same))
            )
            if decision.target_component:
                task = next_acquisition_task(
                    recipes=recipes,
                    schema_dict=schema_dict,
                    attempts=state["attempts"],
                    idea=state["idea"],
                    last_calculation_errors=state.get("last_calculation_errors", []),
                    max_attempts_per_field=settings.max_attempts_per_field,
                    only_field=decision.target_field,
                )
                decision = (
                    _decision_from_acquisition_task(task)
                    if task is not None
                    else PlannerDecision(action="reflect", reasoning="Search cap reached.")
                )
            else:
                decision = PlannerDecision(
                    action="ask_user",
                    target_field=decision.target_field,
                    user_question=(
                        f"I couldn't find reliable data for {decision.target_field}. "
                        "Could you provide a value (with units) based on your own assumptions?"
                    ),
                    reasoning="Per-field search cap reached.",
                )

    if decision.action == "ask_user" and decision.target_field:
        same = [
            a
            for a in _attempts_for(state, decision.target_field, decision.target_component)
            if a.action == "ask_user"
        ]
        if len(same) >= settings.max_attempts_per_field:
            log.bind(
                **{
                    "target_field": decision.target_field,
                    "attempts": len(same),
                }
            ).info(
                "field %s ask_user cap reached (attempts=%d) → finishing"  # noqa: UP031
                % (decision.target_field, len(same))
            )
            decision = PlannerDecision(
                action="finish",
                reasoning=(
                    f"Ask-user cap {settings.max_attempts_per_field} reached for "
                    f"{decision.target_field}."
                ),
            )
            decision = _adjust_calculation_decision(planning_state, decision)
            log.bind(
                **{
                    "iteration": iters,
                    "action": decision.action,
                    "reasoning": decision.reasoning,
                }
            ).info(f"[{iters}] plan → {decision.action} | {decision.reasoning}")
            out = {"decision": decision, "iterations": iters, "status": "aborted"}
            if schema_changed:
                out["schema"] = schema_dict
            return out

    # When the LLM call itself failed, do not redirect "finish" to "reflect" — reflect
    # also requires LLM and would produce an identical failure, creating an infinite loop.
    if not llm_failed:
        decision = _adjust_calculation_decision(planning_state, decision)
    log.bind(
        **{
            "iteration": iters,
            "action": decision.action,
            "reasoning": decision.reasoning,
        }
    ).info("[%d] plan → %s | %s" % (iters, decision.action, decision.reasoning))  # noqa: UP031
    out = {"decision": decision, "iterations": iters, "status": "running"}
    if schema_changed:
        out["schema"] = schema_dict
    if dynamic_decomps != (state.get("dynamic_decompositions") or {}):
        out["dynamic_decompositions"] = dynamic_decomps
    return out


def search_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    assert decision and decision.target_field and decision.search_query
    attempts = dict(state["attempts"])
    try:
        result = _search_client().search(decision.search_query, location=state["idea"].location)
    except NotImplementedError as exc:
        _record(
            attempts,
            decision.target_field,
            Attempt(
                iteration=state["iterations"],
                action="search",
                target_field=decision.target_field,
                target_component=decision.target_component,
                query_or_question=decision.search_query,
                outcome="no_data",
                note=f"search unavailable: {exc}",
            ),
        )
        return {"attempts": attempts, "last_observation": None}

    if not result.hits:
        _record(
            attempts,
            decision.target_field,
            Attempt(
                iteration=state["iterations"],
                action="search",
                target_field=decision.target_field,
                target_component=decision.target_component,
                query_or_question=decision.search_query,
                outcome="no_data",
                note="search returned no hits",
            ),
        )
        return {"attempts": attempts, "last_observation": None}

    return {"last_observation": result}


def calculate_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    attempts = state.get("calculation_attempts", 0) + 1
    if attempts > settings.max_calculation_attempts:
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": ["calculator failed: attempt limit reached"],
            "status": "aborted",
        }

    if state.get("profile_name") != "subscription_recurring":
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": [
                f"calculator failed: no calculator for profile {state.get('profile_name')!r}"
            ],
            "status": "aborted",
        }

    app_settings = get_app_settings()
    try:
        calculated = calculate_subscription_recurring(
            BusinessDocument.model_validate(state["schema"]),
            projection_months=app_settings.calculator_projection_months,
            monte_carlo_runs=app_settings.calculator_monte_carlo_runs,
            random_seed=app_settings.calculator_random_seed,
        )
    except Exception as exc:
        error_class = type(exc).__name__
        log.exception("subscription calculator failed: %s", error_class)
        return {
            "calculation_attempts": attempts,
            "last_calculation_status": "ERROR",
            "last_calculation_errors": [f"calculator failed: {error_class}"],
            "status": "aborted",
        }

    computed = calculated.computed.subscription_recurring if calculated.computed else None
    status = computed.status.value if computed is not None else "ERROR"
    errors = list(computed.errors) if computed is not None else ["calculator produced no result"]
    return {
        "schema": calculated.model_dump(mode="json"),
        "calculation_attempts": attempts,
        "last_calculation_status": status,
        "last_calculation_errors": errors,
        "status": "running",
    }


def observe_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    obs = state["last_observation"]
    assert decision and decision.target_field and obs is not None
    target = decision.target_field
    field_doc = field_doc_for(target, state.get("terminology"))
    recipes = build_dynamic_recipes(dict(state.get("dynamic_decompositions") or {}))
    component_context = component_prompt_context(recipes, target, decision.target_component)
    if component_context is not None:
        field_doc = f"{component_context} for {field_doc}"

    system, user = observer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        search_result=obs,
    )

    try:
        evidence: FieldEvidence = _llm().structured(
            system, user, schema=FieldEvidence, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "observer parse failure: %s" % e  # noqa: UP031
        )
        attempts = dict(state["attempts"])
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action="search",
                target_field=target,
                target_component=decision.target_component,
                query_or_question=decision.search_query,
                outcome="no_data",
                note=f"observer parse error: {e}",
            ),
        )
        return {"attempts": attempts, "last_observation": None}

    return _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="search",
        query_or_question=decision.search_query,
        target_component=decision.target_component,
    )


def observe_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    answer = state["last_user_answer"]
    assert decision and decision.target_field and answer is not None
    target = decision.target_field
    field_doc = field_doc_for(target, state.get("terminology"))
    recipes = build_dynamic_recipes(dict(state.get("dynamic_decompositions") or {}))
    component_context = component_prompt_context(recipes, target, decision.target_component)
    if component_context is not None:
        field_doc = f"{component_context} for {field_doc}"

    system, user = observer_user_answer_prompt(
        idea=state["idea"],
        target_field=target,
        field_doc=field_doc,
        user_answer=answer,
    )

    try:
        evidence: FieldEvidence = _llm().structured(
            system, user, schema=FieldEvidence, temperature=0.0
        )
    except (LLMInvalidOutputError, LLMTimeoutError, LLMError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "user-answer parser failure: %s" % e  # noqa: UP031
        )
        attempts = dict(state["attempts"])
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action="ask_user",
                target_field=target,
                target_component=decision.target_component,
                query_or_question=decision.user_question,
                outcome="no_data",
                note=f"parse error: {e}",
            ),
        )
        return {"attempts": attempts, "last_user_answer": None}

    return _merge_evidence_into_state(
        state,
        target,
        evidence,
        source_action="ask_user",
        query_or_question=decision.user_question,
        clear_user_answer=True,
        target_component=decision.target_component,
    )


def _merge_evidence_into_state(
    state: State,
    target: str,
    evidence: FieldEvidence,
    *,
    source_action: Literal["search", "ask_user"],
    query_or_question: str | None,
    clear_user_answer: bool = False,
    target_component: str | None = None,
) -> dict[str, Any]:
    idea = state["idea"]
    attempts = dict(state["attempts"])
    schema_dict = state["schema"]
    out: dict[str, Any] = {"attempts": attempts}

    if clear_user_answer:
        out["last_user_answer"] = None
    else:
        out["last_observation"] = None

    rejected_reason: str | None = None
    if evidence.confidence == "low":
        rejected_reason = "low confidence"
    elif _currency_mismatch(idea.currency, target, evidence):
        rejected_reason = f"currency mismatch (expected {idea.currency})"
    elif _capex_sanity(idea, schema_dict, target, evidence):
        rejected_reason = "opex_rent_utilities_monthly implausibly large vs capex_initial"

    if rejected_reason:
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action=source_action,
                target_field=target,
                target_component=target_component,
                query_or_question=query_or_question,
                outcome="low_confidence" if evidence.confidence == "low" else "no_data",
                note=rejected_reason,
            ),
        )
        log.bind(**{"target_field": target, "rejected_reason": rejected_reason}).info(
            "validate ✗ %s rejected: %s" % (target, rejected_reason)  # noqa: UP031
        )
        return out

    try:
        if target_component is not None:
            all_recipes = build_dynamic_recipes(dict(state.get("dynamic_decompositions") or {}))
            recipe = all_recipes.get(target)
            if recipe is None:
                raise KeyError(f"field acquisition recipe not found: {target}")
            new_schema = merge_component_evidence(
                schema_dict,
                target,
                target_component,
                recipe,
                evidence,
                expected_currency=idea.currency,
            )
        else:
            new_schema = merge_evidence(
                schema_dict,
                target,
                evidence,
                expected_currency=idea.currency,
            )
    except (KeyError, ValidationError, ValueError) as e:
        log.bind(**{"target_field": target, "error_class": type(e).__name__}).warning(
            "merge_evidence failed for %s: %s" % (target, e)  # noqa: UP031
        )
        _record(
            attempts,
            target,
            Attempt(
                iteration=state["iterations"],
                action=source_action,
                target_field=target,
                target_component=target_component,
                query_or_question=query_or_question,
                outcome="no_data",
                note=f"merge error: {e}",
            ),
        )
        return out

    _record(
        attempts,
        target,
        Attempt(
            iteration=state["iterations"],
            action=source_action,
            target_field=target,
            target_component=target_component,
            query_or_question=query_or_question,
            outcome="filled",
            note=f"value={evidence.value} {evidence.unit or ''}".strip(),
        ),
    )
    log.bind(
        **{
            "target_field": target,
            "value": evidence.value,
            "unit": evidence.unit or "",
            "confidence": evidence.confidence,
            "source_url": evidence.source_url or "user",
        }
    ).info(
        "validate ✓ %s = %s %s (conf=%s, src=%s)"  # noqa: UP031
        % (
            target,
            evidence.value,
            evidence.unit or "",
            evidence.confidence,
            evidence.source_url or "user",
        )
    )
    out["schema"] = new_schema
    return out


def reflect_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    schema_dict = state["schema"]
    recipes = build_dynamic_recipes(dict(state.get("dynamic_decompositions") or {}))
    system, user = reflector_prompt(
        idea=state["idea"],
        schema_dict=schema_dict,
        attempts=state["attempts"],
        iterations=state["iterations"],
        max_iters=settings.max_iters,
        missing=actionable_missing_fields(missing_leaves(schema_dict), recipes),
    )
    try:
        text = _llm().complete(system, user, temperature=0.2).strip()
    except LLMError as e:
        log.bind(**{"error_class": type(e).__name__}).warning(
            "reflector failure: %s" % e  # noqa: UP031
        )
        text = "(reflection skipped due to LLM error)"
    notes = [*state["notes"], text]
    attempts = dict(state["attempts"])
    _record(
        attempts,
        None,
        Attempt(
            iteration=state["iterations"],
            action="reflect",
            target_field=None,
            query_or_question=None,
            outcome="noted",
            note=text[:120],
        ),
    )
    log.bind(**{"reflection": text[:120]}).info("reflect → %s" % text[:120])  # noqa: UP031
    return {"notes": notes, "attempts": attempts}


def ask_user_node(state: State) -> dict[str, Any]:
    decision = state["decision"]
    assert decision and decision.user_question and decision.target_field
    payload = {
        "field": decision.target_field,
        "component": decision.target_component,
        "question": decision.user_question,
        "reasoning": decision.reasoning,
        "suggested_answers": list(decision.suggested_answers),
    }
    answer = interrupt(payload)
    return {"last_user_answer": str(answer)}


def finish_node(state: State) -> dict[str, Any]:
    settings = get_planner_settings()
    if state.get("status") == "aborted":
        return {"status": "aborted"}
    recipes = build_dynamic_recipes(dict(state.get("dynamic_decompositions") or {}))
    missing = actionable_missing_fields(missing_leaves(state["schema"]), recipes)
    open_tasks = acquisition_task_summary(recipes, state["schema"])
    if state["iterations"] >= settings.max_iters and (missing or open_tasks):
        return {"status": "aborted"}
    return {"status": "done"}


def route_after_plan(state: State) -> str:
    decision = state["decision"]
    assert decision is not None
    return decision.action


def route_after_search(state: State) -> str:
    if state.get("last_observation") is None:
        return "plan"
    return "observe"


def _build_state_graph() -> Any:
    builder = StateGraph(State)
    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("observe", observe_node)
    builder.add_node("calculate", calculate_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("observe_user", observe_user_node)
    builder.add_node("reflect", reflect_node)
    builder.add_node("finish", finish_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges(
        "plan",
        route_after_plan,
        {
            "search": "search",
            "reflect": "reflect",
            "ask_user": "ask_user",
            "calculate": "calculate",
            "finish": "finish",
        },
    )
    builder.add_conditional_edges(
        "search",
        route_after_search,
        {
            "observe": "observe",
            "plan": "plan",
        },
    )
    builder.add_edge("observe", "plan")
    builder.add_edge("calculate", "plan")
    builder.add_edge("ask_user", "observe_user")
    builder.add_edge("observe_user", "plan")
    builder.add_edge("reflect", "plan")
    builder.add_edge("finish", END)
    return builder


def build_planner_graph(checkpointer: Any) -> Any:
    return _build_state_graph().compile(checkpointer=checkpointer)


def compile_graph() -> Any:
    return build_planner_graph(MemorySaver())


def initial_state(
    idea: BusinessIdea,
    profile: Mapping[str, Any] | None = None,
    prior_schema: Mapping[str, Any] | None = None,
) -> State:
    profile_dict = dict(profile) if profile else {}
    if prior_schema is not None:
        schema_dict = BusinessDocument.model_validate(prior_schema).model_dump(mode="json")
    else:
        schema_dict = empty_schema_for_profile(profile_dict, currency=idea.currency)
    profile_name = str(profile_dict.get("name", "")) if profile_dict else ""
    terminology_raw = profile_dict.get("terminology") if profile_dict else None
    terminology = (
        {str(k): str(v) for k, v in terminology_raw.items()}
        if isinstance(terminology_raw, dict)
        else {}
    )
    critical_raw = profile_dict.get("critical_parameters") if profile_dict else None
    critical_parameters = [str(p) for p in critical_raw] if isinstance(critical_raw, list) else []
    return State(
        idea=idea,
        schema=schema_dict,
        profile_name=profile_name,
        terminology=terminology,
        critical_parameters=critical_parameters,
        dynamic_decompositions={},
        decision=None,
        last_observation=None,
        last_user_answer=None,
        notes=[],
        attempts={},
        calculation_attempts=0,
        last_calculation_status=None,
        last_calculation_errors=[],
        iterations=0,
        status="running",
    )


__all__ = [
    "build_planner_graph",
    "compile_graph",
    "initial_state",
    "Command",
    "SearchResult",
]
