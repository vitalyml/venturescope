"""LangGraph conversation workflow built around the planner subgraph."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from venturescope.config import get_settings
from venturescope.contracts import (
    BusinessDocument,
    BusinessSchemaPatch,
    FieldPatch,
    SchemaActor,
    apply_schema_patch,
)
from venturescope.extraction.prompts import PromptBuilder
from venturescope.llm.client import LLMClient
from venturescope.llm.factory import build_llm
from venturescope.observability.logging import get_logger
from venturescope.planner import SearchFinding, build_planner_graph, run_planner_step
from venturescope.planner.agent import planner_event_emitter, planner_structured_event_emitter
from venturescope.planner.schema import BusinessIdea
from venturescope.schema.profiles import load_profile
from venturescope.search.events import ResearchEvent

from .intake import is_off_topic_message, off_topic_redirect_reply, pending_open_router_question
from .router_adapter import ConversationRouter
from .state import ConversationState, Msg

SOFT_NOTICE_PREFIX = "I couldn't fully parse that — let's try again. "

SUPPORTED_PROFILES: frozenset[str] = frozenset({"subscription_recurring"})

logger = get_logger(__name__)

type CompiledConversationGraph = CompiledStateGraph[
    ConversationState,
    None,
    ConversationState,
    ConversationState,
]

TURN_INPUT_KEYS = {"conversation_id", "messages", "last_user_message"}

_PATH_SEGMENT_RE = re.compile(r"^(?P<name>[a-zA-Z_]\w*)(?:\[(?P<index>\d+)\])?$")


def build_graph(
    router: ConversationRouter,
    checkpointer: Any,
    llm: LLMClient | None = None,
) -> CompiledConversationGraph:
    planner_graph = build_planner_graph(checkpointer)
    llm_client = llm or build_llm(get_settings())

    def route_if_needed(state: ConversationState) -> dict[str, Any]:
        updates: dict[str, Any] = {
            "assistant_reply": None,
            "suggested_answers": [],
            "new_schema": copy.deepcopy(state.prior_schema),
        }

        if state.detected_profile is not None:
            return updates

        if not state.last_user_message:
            return updates

        pending_question = pending_open_router_question(
            state.router_session.model_dump(mode="python")
            if state.router_session is not None
            else None
        )
        should_guard_intake = state.router_session is None or pending_question is not None
        if should_guard_intake and is_off_topic_message(
            state.last_user_message, llm_client, question_text=pending_question
        ):
            updates.update(
                {
                    "assistant_reply": off_topic_redirect_reply(pending_question),
                    "status": "active",
                }
            )
            return updates

        turn = router.advance(state.last_user_message, state.router_session)
        if turn.question_text is not None:
            updates.update(
                {
                    "assistant_reply": turn.question_text,
                    "suggested_answers": list(turn.question_options),
                    "router_session": turn.session_payload,
                }
            )
            return updates

        routing_result = turn.routing_result
        if routing_result is None:
            if turn.resolution is not None:
                updates.update(
                    {
                        "assistant_reply": _build_unresolved_router_reply(
                            resolution=str(getattr(turn.resolution, "value", turn.resolution)),
                            missing_fields=list(turn.missing_fields),
                            reasoning=turn.unresolved_reason,
                        ),
                        "router_session": None,
                        "status": "finalized",
                    }
                )
            return updates

        logger.info(
            "router rationale: profile={} confidence={}",
            routing_result.profile_name,
            routing_result.confidence,
        )

        if routing_result.profile_name not in SUPPORTED_PROFILES:
            display = _display_name(load_profile(routing_result.profile_name))
            updates.update(
                {
                    "assistant_reply": (
                        f'This looks like the "{display}" profile. '
                        "Financial analysis for this profile is still in development — "
                        "only the Subscription / Recurring Model is available right now."
                    ),
                    "router_session": None,
                    "router_rationale": routing_result.rationale,
                    "status": "finalized",
                }
            )
            return updates

        idea = _build_business_idea(state)
        updates.update(
            {
                "detected_profile": routing_result.profile_name,
                "detected_profile_confidence": routing_result.confidence,
                "router_session": None,
                "router_rationale": routing_result.rationale,
                "new_schema": _apply_router_profile_patch(
                    state.prior_schema,
                    routing_result.profile_name,
                ),
                "business_idea": idea,
                "planner_initialized": False,
            }
        )
        return updates

    def planner_step(state: ConversationState) -> dict[str, Any]:
        if state.detected_profile is None:
            return {}

        profile = load_profile(state.detected_profile)

        if not state.planner_initialized:
            idea = state.business_idea
            if idea is None:
                raise RuntimeError(
                    "planner bootstrap reached with no stored business_idea; "
                    "route_if_needed must construct it at profile detection"
                )
            result = run_planner_step(
                planner_graph,
                conversation_id=state.conversation_id,
                idea=idea,
                profile=profile,
                prior_schema=_active_schema(state),
                user_message=None,
                previous_target_field=state.planner_target_field,
                prior_dynamic_decompositions=state.planner_dynamic_decompositions or None,
            )
        else:
            result = run_planner_step(
                planner_graph,
                conversation_id=state.conversation_id,
                idea=None,
                profile=None,
                prior_schema=state.prior_schema,
                user_message=state.last_user_message,
                previous_target_field=state.planner_target_field,
            )

        updates: dict[str, Any] = {
            "new_schema": result.new_schema,
            "planner_initialized": True,
            "planner_target_field": result.target_field,
            "suggested_answers": list(result.suggested_answers),
            # Persist decompositions so they survive an abort+rebootstrap.
            "planner_dynamic_decompositions": dict(result.dynamic_decompositions),
            # Surfaced to the progress panel so the UI can show what the agent did.
            "planner_turn_searches": [
                {
                    "query": s.query,
                    "outcome": s.outcome,
                    "source_urls": list(s.source_urls),
                    "note": s.note,
                }
                for s in result.turn_searches
            ],
        }

        if result.finalized:
            updates["status"] = "finalized"
            updates["assistant_reply"] = _compose_finalized_reply(profile, result.new_schema)
        elif result.aborted:
            # Reset planner so the next user message triggers a fresh bootstrap
            # rather than leaving the conversation stuck. Decompositions are
            # preserved on conversation state and replayed on bootstrap.
            updates["status"] = "failed"
            updates["planner_initialized"] = False
            updates["planner_target_field"] = None
            updates["assistant_reply"] = (
                "I couldn't gather enough information to complete the analysis."
            )
        else:
            if state.status == "failed":
                updates["status"] = "active"
            short = _short_name(result.target_field) or result.target_field or ""
            reply = result.question_text or PromptBuilder().build_question_text(
                dict(profile),
                short,
            )
            if result.soft_extraction_retry:
                rephrased = PromptBuilder().build_retry_question_text(
                    llm=llm_client,
                    profile=dict(profile),
                    field_name=short,
                    original_question=reply,
                    last_user_answer=state.last_user_message,
                )
                reply = rephrased if rephrased is not None else f"{SOFT_NOTICE_PREFIX}{reply}"
            findings_block = _format_search_findings(result.recent_search_findings)
            if findings_block:
                reply = f"{findings_block}\n\n{reply}"
            low_conf_block, low_conf_suggestions = _low_confidence_prefill(
                result.recent_search_findings
            )
            if low_conf_block:
                reply = f"{low_conf_block}\n\n{reply}"
            if low_conf_suggestions:
                # Merge planner-emitted suggestions with low-conf observed values.
                merged = list(updates["suggested_answers"]) + [
                    s for s in low_conf_suggestions if s not in updates["suggested_answers"]
                ]
                updates["suggested_answers"] = merged
            updates["assistant_reply"] = reply

        return updates

    def persist(state: ConversationState) -> dict[str, Any]:
        active_schema = state.new_schema if state.new_schema is not None else state.prior_schema
        return {
            "prior_schema": copy.deepcopy(active_schema or {}),
            "last_user_message": None,
            "messages": [],
        }

    workflow = StateGraph(ConversationState)
    workflow.add_node("route_if_needed", route_if_needed)
    workflow.add_node("planner_step", planner_step)
    workflow.add_node("persist", persist)

    workflow.add_edge(START, "route_if_needed")
    workflow.add_edge("route_if_needed", "planner_step")
    workflow.add_edge("planner_step", "persist")
    workflow.add_edge("persist", END)

    return workflow.compile(checkpointer=checkpointer)


ProgressCallback = Callable[[str, dict[str, Any]], None]
PlannerEventCallback = Callable[[str], None]
PlannerStructuredEventCallback = Callable[[ResearchEvent], None]

# Public node names users can switch on in a ProgressCallback. Listed here so
# the UI layer doesn't have to inspect graph internals.
GRAPH_NODE_NAMES: tuple[str, ...] = ("route_if_needed", "planner_step", "persist")


def run_turn(
    graph: CompiledConversationGraph,
    state_in: Mapping[str, Any] | ConversationState | None,
    thread_id: str,
    on_progress: ProgressCallback | None = None,
    on_planner_event: PlannerEventCallback | None = None,
    on_planner_structured_event: PlannerStructuredEventCallback | None = None,
) -> dict[str, Any]:
    payload = _coerce_state_input(state_in, thread_id)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    typed_payload = cast(ConversationState, cast(object, payload))

    # Bind the live planner-event emitters for the whole turn so nested planner
    # nodes (search/observe/plan/calculate) can push real-time status messages
    # out to the UI while the synchronous outer-graph step is in flight. Two
    # channels: legacy text-only (used by the live status box and tests) and
    # structured ``ResearchEvent`` (consumed by the card renderer / sidebar).
    event_token = planner_event_emitter.set(on_planner_event)
    structured_token = planner_structured_event_emitter.set(on_planner_structured_event)
    try:
        if on_progress is None:
            return cast(dict[str, Any], graph.invoke(typed_payload, config=config))

        for chunk in graph.stream(typed_payload, config=config, stream_mode="updates"):
            if not isinstance(chunk, Mapping):
                continue
            for node_name, node_updates in chunk.items():
                if isinstance(node_updates, Mapping):
                    on_progress(str(node_name), dict(node_updates))

        snapshot = graph.get_state(config=config)
        return dict(snapshot.values)
    finally:
        planner_event_emitter.reset(event_token)
        planner_structured_event_emitter.reset(structured_token)


def _coerce_state_input(
    state_in: Mapping[str, Any] | ConversationState | None,
    thread_id: str,
) -> dict[str, Any]:
    if isinstance(state_in, ConversationState):
        payload = state_in.model_dump(mode="python", exclude_unset=True)
    elif state_in is None:
        payload = {}
    else:
        payload = dict(state_in)

    payload = {key: value for key, value in payload.items() if key in TURN_INPUT_KEYS}

    if "conversation_id" not in payload:
        payload["conversation_id"] = UUID(thread_id)

    return payload


def _active_schema(state: ConversationState) -> dict[str, Any]:
    if isinstance(state.new_schema, dict):
        return state.new_schema
    return state.prior_schema if isinstance(state.prior_schema, dict) else {}


def _apply_router_profile_patch(
    prior_schema: Mapping[str, Any] | None,
    profile_name: str,
) -> dict[str, Any]:
    base_schema = prior_schema or BusinessDocument.empty().model_dump(mode="json")
    result = apply_schema_patch(
        base_schema,
        BusinessSchemaPatch(
            actor=SchemaActor.ROUTER,
            changes=[FieldPatch(path="active_profile_name", payload=profile_name)],
            reason="router selected active business profile",
        ),
    )
    if not result.accepted:
        raise RuntimeError(f"router profile schema patch rejected: {result.rejected_reason}")
    return result.new_document.model_dump(mode="json")


def _build_business_idea(state: ConversationState) -> BusinessIdea:
    settings = get_settings()
    # The first user message is the original pitch / "idea brief". Later user
    # messages are responses to specific router / planner questions ("Yes use
    # this profile", "any office team", "EUR") and must NOT leak into the
    # idea description — when they do, the planner's search-query builder
    # echoes them verbatim into Google queries, polluting results.
    description = ""
    for msg in state.messages:
        if isinstance(msg, Msg) and msg.role == "user" and msg.content:
            description = msg.content.strip()
            break
    if not description and state.last_user_message:
        description = state.last_user_message.strip()
    description = description or "(no description provided)"
    return BusinessIdea(
        description=description,
        location=settings.default_location,
        currency=settings.default_currency,
        language=settings.default_language,
        today=date.today(),
    )


def _short_name(target_field: str | None) -> str | None:
    """Return the last dotted segment of ``target_field`` with array indices stripped.

    ``"revenue_streams[0].price_per_unit"`` → ``"price_per_unit"``.
    """
    if not target_field:
        return None
    last = target_field.split(".")[-1]
    match = _PATH_SEGMENT_RE.match(last)
    if match is None:
        return last
    return match.group("name")


def _resolve_path(schema: Mapping[str, Any] | None, path: str) -> Any | None:
    if not schema:
        return None
    current: Any = schema
    for raw_segment in path.split("."):
        match = _PATH_SEGMENT_RE.match(raw_segment)
        if match is None:
            return None
        name = match.group("name")
        index_text = match.group("index")
        if not isinstance(current, Mapping):
            return None
        current = current.get(name)
        if index_text is not None:
            if not isinstance(current, list):
                return None
            idx = int(index_text)
            if idx >= len(current):
                return None
            current = current[idx]
    return current


def _label_for_path(profile: Mapping[str, Any], path: str) -> str:
    short = _short_name(path) or path
    terminology = profile.get("terminology", {})
    if isinstance(terminology, Mapping):
        term = terminology.get(short)
        if isinstance(term, str) and term:
            return term
    return short.replace("_", " ")


def _render_value(value: Any) -> str:
    if isinstance(value, Mapping) and "value" in value:
        raw_value = value.get("value")
        unit = value.get("unit")
        if isinstance(unit, str) and unit:
            return f"{raw_value} {unit}"
        return str(raw_value)
    return str(value)


def _compose_finalized_reply(profile: Mapping[str, Any], schema: Mapping[str, Any] | None) -> str:
    display_name = _display_name(profile)
    critical_parameters = profile.get("critical_parameters", [])
    bullets: list[str] = []

    if isinstance(critical_parameters, list):
        for raw_path in critical_parameters:
            if not isinstance(raw_path, str):
                continue
            value = _resolve_path(schema, raw_path)
            if value is None:
                continue
            if isinstance(value, Mapping) and value.get("value") is None:
                continue
            bullets.append(f"- {_label_for_path(profile, raw_path)}: {_render_value(value)}")

    if not bullets:
        bullets.append("- No structured parameters were collected.")

    reply = f"Profile: {display_name}. Key parameters collected:\n" + "\n".join(bullets)
    if _has_current_successful_subscription_calculation(schema):
        reply += "\n\nFinancial model calculated. Report generation is not implemented yet."
    return reply


def _has_current_successful_subscription_calculation(schema: Mapping[str, Any] | None) -> bool:
    if not schema:
        return False
    computed = schema.get("computed")
    if not isinstance(computed, Mapping):
        return False
    subscription = computed.get("subscription_recurring")
    if not isinstance(subscription, Mapping):
        return False
    if subscription.get("status") != "SUCCESS":
        return False
    context = subscription.get("calculation_context")
    if not isinstance(context, Mapping):
        return False
    return context.get("input_revision") == schema.get("input_revision")


_SEARCH_OUTCOME_LABELS: dict[str, str] = {
    "filled": "filled",
    "low_confidence": "low confidence — needs your input",
    "no_data": "no usable answer found",
    "user_pending": "asked you",
    "noted": "noted",
}


def _format_search_findings(findings: list[SearchFinding]) -> str:
    """Render a compact 'I looked up' block to prepend to a planner question.

    Skips ``low_confidence`` findings — those are surfaced by
    :func:`_low_confidence_prefill` as a separate "tap to confirm" block so
    they don't duplicate here.
    """
    if not findings:
        return ""
    rendered: list[str] = []
    for finding in findings:
        if finding.outcome == "low_confidence":
            continue
        outcome_label = _SEARCH_OUTCOME_LABELS.get(finding.outcome, finding.outcome)
        bullet = f'- "{finding.query}" → {outcome_label}'
        cleaned_note = _clean_finding_note(finding.note)
        if cleaned_note:
            bullet += f" — {cleaned_note}"
        if finding.source_urls:
            short_links = [f"[{_short_url_label(u)}]({u})" for u in finding.source_urls[:3] if u]
            if short_links:
                bullet += f" ({', '.join(short_links)})"
        rendered.append(bullet)
    if not rendered:
        return ""
    return "**I looked up these sources before asking:**\n" + "\n".join(rendered)


def _observed_value_from_low_conf_note(note: str | None) -> str | None:
    """Extract the observed value string from a low-confidence Attempt note.

    Notes for rejected low-confidence evidence are formatted by
    ``_merge_evidence_into_state`` as ``"low confidence; observed value=<v> <u>"``.
    Returns the ``<v> <u>`` slice (e.g. ``"4.25 %"``) or ``None`` if the note
    is in any other shape or the value is empty.
    """
    if not note:
        return None
    lower = note.lower()
    if "low confidence" not in lower:
        return None
    for part in (p.strip() for p in note.split(";")):
        if part.lower().startswith("observed value="):
            value = part.split("=", 1)[1].strip()
            return value or None
    return None


def _low_confidence_prefill(
    findings: list[SearchFinding],
) -> tuple[str, list[str]]:
    """Build a 'tentative number found' preamble + button suggestions.

    For each ``low_confidence`` finding that carries an observed value, return
    one line of prose and one suggested-answer string. Empty result when no
    finding qualifies — caller falls back to the generic question without any
    pre-fill UI affordance.
    """
    lines: list[str] = []
    suggestions: list[str] = []
    seen: set[str] = set()
    for finding in findings:
        if finding.outcome != "low_confidence":
            continue
        observed = _observed_value_from_low_conf_note(finding.note)
        if not observed or observed in seen:
            continue
        seen.add(observed)
        source_hint = ""
        if finding.source_urls:
            domain = _short_url_label(finding.source_urls[0])
            source_hint = f" from {domain}"
        lines.append(f"- ≈ **{observed}**{source_hint}")
        suggestions.append(observed)
    if not lines:
        return "", []
    preamble = (
        "**I found a tentative number, but confidence is low.** "
        "Tap to confirm, or type your own estimate (include the unit):"
    )
    return preamble + "\n" + "\n".join(lines), suggestions


def _clean_finding_note(note: str | None) -> str:
    """Drop the `observed value=0 …` suffix — observer emits 0 as a 'no data'
    sentinel, so reporting it as an observation is misleading. Also drop
    `search subagent failed: …` segments, which carry raw upstream errors
    (e.g. OpenAI policy-flag JSON) that are useless and alarming when shown to
    the user — the failure is already signalled by the outcome label, and the
    raw cause is kept in logs and Agent actions for debugging. Other parts of
    the note (rejected_reason etc.) are kept intact."""
    if not note:
        return ""
    parts = [p.strip() for p in note.split(";") if p.strip()]
    keep: list[str] = []
    for part in parts:
        lowered = part.lower()
        if lowered.startswith("observed value="):
            rhs = part.split("=", 1)[1].strip().split()
            try:
                num = float(rhs[0].replace(",", ".")) if rhs else 0.0
            except ValueError:
                num = None  # unknown format — keep as-is
            if num == 0.0:
                continue
        if lowered.startswith("search subagent failed"):
            continue
        keep.append(part)
    return "; ".join(keep)


def _short_url_label(url: str) -> str:
    """Make a long grounding/redirect URL readable as a markdown link label.

    Google ADK/genai surfaces sources as ``vertexaisearch.cloud.google.com/
    grounding-api-redirect/<long-token>`` — the full string overflows the chat
    bubble and reveals nothing about the underlying publisher. Show a short
    human label; the real URL stays in the link target.
    """
    if not url:
        return url
    try:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        host = parsed.hostname or url
    except Exception:
        return url
    if host == "vertexaisearch.cloud.google.com":
        return "Google grounding"
    return host


def _build_unresolved_router_reply(
    *,
    resolution: str,
    missing_fields: list[str],
    reasoning: str | None,
) -> str:
    label = resolution.replace("_", " ")
    reply = f"Revenue model not resolved: {label}."
    if missing_fields:
        reply += f" Missing fields: {', '.join(missing_fields)}."
    if reasoning:
        reply += f" {reasoning}"
    return reply


def _display_name(profile: Mapping[str, Any]) -> str:
    display_name = profile.get("display_name")
    if isinstance(display_name, str) and display_name:
        return display_name

    name = profile.get("name")
    if isinstance(name, str) and name:
        return name

    return "Unknown"


__all__ = [
    "GRAPH_NODE_NAMES",
    "CompiledConversationGraph",
    "ProgressCallback",
    "SOFT_NOTICE_PREFIX",
    "TURN_INPUT_KEYS",
    "build_graph",
    "run_turn",
]
